"""Mirror plugin runtime events to stderr for live diagnosis.

Opt-in with ``CILIASCOPE_DEBUG_INSTRUMENTATION=1``. Captures the activity
that is otherwise visible only inside napari itself: layer add / remove,
napari-active-layer changes, and the small set of selection fields whose
silent mutation usually causes the routing surprises (active target,
selection identity). napari notifications are already written to the
session log and are not repeated here. Installed once per widget
construction from ``CiliaScopeWidget.__init__``; idempotent across
re-binds. The dock close path calls ``uninstall_debug_instrumentation`` to
reverse the layers-list connections and the selection-registry wrappers;
without the teardown, each plugin-reopen in the same napari process would
stack new handlers that pin the previous viewer.
"""

from __future__ import annotations

import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ciliascope_napari.shared.viewer.viewer_registry import (
    is_debug_instrumented,
    mark_debug_instrumented,
    unmark_debug_instrumented,
)

_TRACKED_STATE_KEYS = (
    "active_annotate_target",
    "selected_ids",
    "active_nucleus_object_id",
    "active_cilium_id",
)


def _log(msg: str) -> None:
    print(f"[CIL] {msg}", file=sys.stderr, flush=True)


@dataclass
class _SignalConnection:
    emitter: Any
    callback: Callable[..., None]


@dataclass
class _DebugInstallation:
    signal_connections: list[_SignalConnection] = field(default_factory=list)
    selection_method_patches: list[tuple[Any, str, Callable[..., Any]]] = field(
        default_factory=list
    )


# Per-viewer install record. The viewer is the WeakKeyDictionary key so
# a closing viewer drops its entry automatically; the entry holds the
# concrete emitter/callback pairs the install actually wired so the
# uninstall path mirrors the install path exactly.
_VIEWER_INSTALLATIONS: weakref.WeakKeyDictionary[Any, _DebugInstallation] = (
    weakref.WeakKeyDictionary()
)


def _connect(
    install: _DebugInstallation,
    emitter: Any,
    callback: Callable[..., None],
) -> None:
    """Connect ``callback`` to ``emitter`` and record the pair for teardown."""
    emitter.connect(callback)
    install.signal_connections.append(_SignalConnection(emitter, callback))


def install_debug_instrumentation(viewer: Any, state: Any) -> None:
    if is_debug_instrumented(viewer):
        return
    mark_debug_instrumented(viewer)
    install = _DebugInstallation()
    _VIEWER_INSTALLATIONS[viewer] = install
    _log("debug instrumentation installed")

    try:
        layers = viewer.layers

        def _layer_count() -> int:
            try:
                return len(layers)
            except Exception:
                return -1

        def on_inserted(event: Any) -> None:
            layer = getattr(event, "value", None)
            name = getattr(layer, "name", "?")
            cls = type(layer).__name__ if layer is not None else "?"
            _log(f"layer+ {cls} '{name}' (total={_layer_count()})")

        def on_removed(event: Any) -> None:
            layer = getattr(event, "value", None)
            name = getattr(layer, "name", "?")
            cls = type(layer).__name__ if layer is not None else "?"
            _log(f"layer- {cls} '{name}' (total={_layer_count()})")

        _connect(install, layers.events.inserted, on_inserted)
        _connect(install, layers.events.removed, on_removed)

        def on_active_changed(event: Any) -> None:
            active = getattr(event, "value", None)
            name = getattr(active, "name", None) if active is not None else None
            cls = type(active).__name__ if active is not None else "None"
            _log(f"napari-active: {cls} '{name}'")

        try:
            _connect(install, layers.selection.events.active, on_active_changed)
        except Exception as exc:
            _log(f"active-layer hook FAILED: {exc!r}")
    except Exception as exc:
        _log(f"layer hook FAILED: {exc!r}")

    # The tracked selection fields are read-only on the annotation state and
    # change only through the selection registry's methods, so wrapping those
    # methods sees every change.
    _patch_selection_registry(install, state)


def uninstall_debug_instrumentation(viewer: Any, state: Any) -> None:
    """Reverse the connections and selection wrappers that ``install`` made.

    A no-op when no install record exists for *viewer*: calling it twice,
    or on a viewer that never had instrumentation installed, is safe.
    ``state`` is accepted for symmetry with ``install_debug_instrumentation``;
    the install record keyed by the viewer holds everything to undo.
    """
    del state  # accepted for symmetry with install
    install = _VIEWER_INSTALLATIONS.pop(viewer, None)
    if install is None:
        return
    unmark_debug_instrumented(viewer)
    for connection in install.signal_connections:
        try:
            connection.emitter.disconnect(connection.callback)
        except (TypeError, ValueError, RuntimeError):
            pass
    install.signal_connections.clear()
    for registry, name, original in install.selection_method_patches:
        try:
            setattr(registry, name, original)
        except (AttributeError, TypeError):
            pass
    install.selection_method_patches.clear()


def _reset_for_testing() -> None:
    """Drop every install record and restore every wrapped selection method.

    A test-isolation seam. The instrumentation is opt-in at runtime via
    ``CILIASCOPE_DEBUG_INSTRUMENTATION=1`` and is installed at most once
    per dock construction, so the live plugin never runs against
    accumulated state. Tests that exercise install/uninstall in series
    do, hence this reset.
    """
    for install in list(_VIEWER_INSTALLATIONS.values()):
        for registry, name, original in install.selection_method_patches:
            try:
                setattr(registry, name, original)
            except (AttributeError, TypeError):
                pass
        install.selection_method_patches.clear()
    _VIEWER_INSTALLATIONS.clear()


def _selection_snapshot(registry: Any) -> dict[str, Any]:
    return {
        "active_annotate_target": getattr(
            registry, "active_annotate_target", None
        ),
        "selected_ids": tuple(getattr(registry, "selected_ids", ()) or ()),
        "active_nucleus_object_id": getattr(
            registry, "active_nucleus_object_id", None
        ),
        "active_cilium_id": getattr(registry, "active_cilium_id", None),
    }


def _log_selection_changes(before: dict[str, Any], registry: Any) -> None:
    after = _selection_snapshot(registry)
    for key in _TRACKED_STATE_KEYS:
        old = before[key]
        new = after[key]
        if old != new:
            _log(f"state.{key}: {old!r} -> {new!r}")


def _patch_selection_registry(install: _DebugInstallation, state: Any) -> None:
    registry = getattr(state, "selection", None)
    if registry is None:
        return
    method_names = (
        "set_active_target",
        "arm_target",
        "clear_selection",
        "replace_selection",
        "select_one",
        "toggle_one",
        "remove_one",
        "set_active_cilium",
        "set_active_nucleus_object",
        "select_cilium_for_review",
        "select_nucleus_for_review",
        "restore_snapshot",
    )
    for name in method_names:
        original = getattr(registry, name, None)
        if not callable(original):
            continue

        def wrapper(
            *args: Any,
            _original: Callable[..., Any] = original,
            _registry: Any = registry,
            **kwargs: Any,
        ) -> Any:
            before = _selection_snapshot(_registry)
            result = _original(*args, **kwargs)
            _log_selection_changes(before, _registry)
            return result

        try:
            setattr(registry, name, wrapper)
        except (AttributeError, TypeError):
            continue
        install.selection_method_patches.append((registry, name, original))
