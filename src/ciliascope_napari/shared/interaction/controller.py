"""Canvas ownership controller.

Tracks which operation owns the napari canvas at any given moment.
Exactly one CanvasOwner is active; AnnotateSelection is the default.

When a non-default owner is current and declares a non-None active-layer
spec, the controller applies that spec at acquisition time, subscribes to
the layer-list selection's active-layer event, and re-pins the spec layer
if any other write swaps it away. The re-entrancy guard prevents the
re-pin write from feeding the same handler back into itself; the handler
ignores recursive emissions while it is already mid-flight, mirroring the
same pattern used by selection_overlay's refresh path. Re-pin recovery is
recorded as a structured session-log event by default, with local Python
warnings available only behind an explicit debug flag.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from qtpy.QtCore import QObject, Signal

from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.layers.layer_identity import (
    layer_in_layerlist as _layer_in_layerlist,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)

_DEBUG_INTERACTION_WARNINGS_ENV = "CILIASCOPE_DEBUG_INTERACTION_WARNINGS"


def _interaction_warning_debug_enabled() -> bool:
    return os.environ.get(_DEBUG_INTERACTION_WARNINGS_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@runtime_checkable
class CanvasOwner(Protocol):
    """Protocol for canvas-owning operations."""

    @property
    def owner_id(self) -> str: ...

    def begin(self, ctx: OwnershipContext) -> bool:
        """Arm the canvas for this operation. Return False if arming failed."""
        ...

    def cancel(self) -> None:
        """Abort: clean up callbacks, transient layers, keybindings."""
        ...

    def finalize(self) -> None:
        """Commit results, clean up, return to default owner."""
        ...

    def on_escape(self) -> bool:
        """Handle Escape. Return True if consumed, False to propagate."""
        ...

    def active_layer_spec(self) -> LayerSpec | None:
        """Expected layer/mode for invariant checks. None = no constraint."""
        ...


@dataclass(frozen=True)
class OwnershipContext:
    """Per-transition payload for a canvas-owner request.

    ``target`` is the active annotate target at request time
    ("cilium"|"nucleus"|None). ``selected_ids`` is a snapshot of
    ``state.selected_ids`` at request time, informational for the
    new owner's ``begin()`` to consult. The controller does not write
    selected_ids back post-begin; the cancel chain of the previous
    owner is responsible for preserving or clearing selection state
    according to its own semantics.
    """

    target: str | None = None
    selected_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class LayerSpec:
    """Expected canvas state for invariant verification."""

    layer: Any
    mode: str
    selected_label: int | None = None


class InteractionController(QObject):
    """Single-owner canvas state machine.

    Exactly one CanvasOwner is active at all times. The default owner
    (AnnotateSelection) is restored on failed ownership requests and
    lifecycle interrupts.
    """

    ownership_changed = Signal(str, str)  # (prev_owner_id, new_owner_id)

    def __init__(
        self,
        default_owner: CanvasOwner,
        parent: QObject | None = None,
        *,
        state: Any = None,
        viewer: Any = None,
    ):
        super().__init__(parent)
        self._default = default_owner
        self._current: CanvasOwner = default_owner
        self._state = state
        self._viewer = viewer
        self._enforcement_connected = False
        self._enforcing = False
        self._enforcement_warned = False

    @property
    def current_owner(self) -> CanvasOwner:
        return self._current

    @property
    def current_owner_id(self) -> str:
        return self._current.owner_id

    def request_ownership(self, new_owner: CanvasOwner, ctx: OwnershipContext) -> bool:
        """Cancel current owner and begin new one. Returns True on success.

        ``self._current`` is reassigned to ``new_owner`` BEFORE
        ``new_owner.begin(ctx)`` runs, so begin-time preconditions
        that consult ``controller.current_owner_id`` see the new
        owner as current. On begin failure, ``_restore_default``
        resets ``_current`` to the default owner.
        """
        if new_owner is self._current:
            return True
        prev_owner = self._current
        prev_id = prev_owner.owner_id
        try:
            if prev_owner is not self._default:
                self._disconnect_enforcement()
            try:
                prev_owner.cancel(  # type: ignore[call-arg]
                    reason=f"tool switch:{new_owner.owner_id}"
                )
            except TypeError:
                prev_owner.cancel()
            self._current = new_owner
            if new_owner.begin(ctx):
                if new_owner is not self._default:
                    self._connect_enforcement()
                    if not self._apply_active_layer_spec(warn_on_repin=False):
                        return False
                else:
                    self._disconnect_enforcement()
                self.ownership_changed.emit(prev_id, new_owner.owner_id)
                return True
        except Exception:
            # Any failure while handing over the canvas, whether in the
            # outgoing tool's cancel or the incoming tool's begin, must not
            # leave the canvas half-owned; the default owner is restored.
            pass
        self._restore_default(prev_id)
        return False

    def request_role(
        self,
        owner: CanvasOwner,
        *,
        role: str | None,
        ctx: OwnershipContext,
    ) -> bool:
        """Begin (or re-begin) a role on a role-bearing owner.

        Returns True on a real transition (or role-change re-begin),
        False on no-op or failed transition. Used by both the tool-
        palette Merge/Split branch and the multi-instance Split panel
        button so the canvas-owner contract holds at both entry
        points.
        """

        role_changed = False
        if role is not None and hasattr(owner, "set_pending_role"):
            role_changed = getattr(owner, "_pending_role", None) != role
            owner.set_pending_role(role)
        is_current = owner is self._current
        if is_current and not role_changed:
            return False
        if is_current and role_changed:
            try:
                owner.cancel(reason="role change")  # type: ignore[call-arg]
            except TypeError:
                owner.cancel()
            if role is not None and hasattr(owner, "set_pending_role"):
                owner.set_pending_role(role)
            return owner.begin(ctx)
        return self.request_ownership(owner, ctx)

    def force_cancel(self, reason: str = "") -> None:
        """Lifecycle interrupt: cancel current owner, return to default."""
        prev_id = self._current.owner_id
        if self._current is not self._default:
            try:
                try:
                    self._current.cancel(reason=reason)  # type: ignore[call-arg]
                except TypeError:
                    self._current.cancel()
            except Exception:
                # A lifecycle interrupt (sample change, dock close) always
                # returns the canvas to the default owner, even when the
                # current tool fails to cancel cleanly.
                pass
        self._restore_default(prev_id)

    def handle_escape(self) -> bool:
        """Route Escape to the current owner.

        If the owner consumes the escape and is not the default owner,
        force-cancel back to the default.
        """
        consumed = self._current.on_escape()
        if consumed and self._current is not self._default:
            self.force_cancel("escape")
        return consumed

    def is_owner(self, owner_id: str) -> bool:
        """Check if a specific owner currently holds the canvas."""
        return self._current.owner_id == owner_id

    def check_invariants(self) -> list[str]:
        """Verify active layer/mode match the owner's declared spec.

        Returns a list of violation descriptions. Empty = all good.
        """
        violations: list[str] = []
        spec = self._current.active_layer_spec()
        if spec is None:
            return violations
        if spec.layer is not None:
            if self._viewer is not None and self._current is not self._default:
                try:
                    active = self._viewer.layers.selection.active
                except (AttributeError, RuntimeError, ReferenceError, TypeError):
                    active = spec.layer
                if not same_layer(active, spec.layer):
                    expected_name = getattr(spec.layer, "name", repr(spec.layer))
                    active_name = getattr(active, "name", repr(active))
                    violations.append(
                        f"Owner {self._current.owner_id} expects active layer "
                        f"'{expected_name}' but active is '{active_name}'"
                    )
            actual_mode = getattr(spec.layer, "mode", None)
            if actual_mode is not None and actual_mode != spec.mode:
                violations.append(
                    f"Owner {self._current.owner_id} expects mode "
                    f"'{spec.mode}' but layer has '{actual_mode}'"
                )
            if spec.selected_label is not None:
                actual_label = getattr(spec.layer, "selected_label", None)
                if (
                    actual_label is not None
                    and int(actual_label) != int(spec.selected_label)
                ):
                    violations.append(
                        f"Owner {self._current.owner_id} expects "
                        f"selected_label={spec.selected_label} but layer has "
                        f"{actual_label}"
                    )
        return violations

    def _restore_default(self, prev_id: str) -> None:
        self._disconnect_enforcement()
        self._current = self._default
        if not self._default.begin(OwnershipContext()):
            message = f"Default owner {self._default.owner_id!r} failed to begin"
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            session_log.get_session_logger().warning(
                f"interaction-controller {message}"
            )
        self.ownership_changed.emit(prev_id, self._default.owner_id)

    def _connect_enforcement(self) -> None:
        if self._enforcement_connected or self._viewer is None:
            return
        try:
            events = self._viewer.layers.selection.events
            events.active.connect(self._on_active_layer_changed)
        except (AttributeError, RuntimeError):
            return
        self._enforcement_connected = True
        self._enforcement_warned = False

    def _disconnect_enforcement(self) -> None:
        if not self._enforcement_connected or self._viewer is None:
            self._enforcement_connected = False
            return
        try:
            events = self._viewer.layers.selection.events
            events.active.disconnect(self._on_active_layer_changed)
        except (AttributeError, RuntimeError, ReferenceError, TypeError):
            # ReferenceError: napari weakref-deleted; TypeError: Qt teardown.
            pass
        self._enforcement_connected = False

    def _on_active_layer_changed(self, _event: Any) -> None:
        self._apply_active_layer_spec(warn_on_repin=True)

    def _apply_active_layer_spec(self, *, warn_on_repin: bool) -> bool:
        if self._enforcing:
            return True
        spec = self._current.active_layer_spec()
        if spec is None or spec.layer is None or self._viewer is None:
            return True
        if not _layer_in_layerlist(spec.layer, self._viewer.layers):
            self._enforcing = True
            try:
                self.force_cancel("owner layer removed")
            finally:
                self._enforcing = False
            return False
        try:
            active = self._viewer.layers.selection.active
        except (AttributeError, RuntimeError):
            return True
        layer_changed = not same_layer(active, spec.layer)
        self._enforcing = True
        try:
            if layer_changed and not set_active_layer(self._viewer, spec.layer):
                return True
            if spec.mode is not None:
                set_layer_mode(spec.layer, spec.mode)
            if spec.selected_label is not None:
                set_selected_label(spec.layer, spec.selected_label)
            if layer_changed and warn_on_repin and not self._enforcement_warned:
                active_layer_name = getattr(spec.layer, "name", "?")
                previous_active_name = getattr(active, "name", None)
                message = (
                    "InteractionController re-pinned active layer to "
                    f"{active_layer_name!r} for owner "
                    f"{self._current.owner_id!r}; previous active was "
                    f"{previous_active_name!r}."
                )
                if _interaction_warning_debug_enabled():
                    warnings.warn(message, RuntimeWarning, stacklevel=2)
                session_log.get_session_logger().info(
                    "interaction-controller "
                    "event=repin "
                    f"active_layer={active_layer_name!r} "
                    f"owner={self._current.owner_id!r} "
                    f"previous_active={previous_active_name!r}"
                )
                self._enforcement_warned = True
        finally:
            self._enforcing = False
        return True
