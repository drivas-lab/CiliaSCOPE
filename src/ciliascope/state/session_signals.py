"""Notifications for preferences and registered sample packages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class _Focusable(Protocol):
    def hasFocus(self) -> bool:
        ...


class _Signal:
    """Deliver changes to a snapshot of the current subscribers."""

    def __init__(self) -> None:
        self._callbacks: list[Callable[..., object]] = []

    def connect(self, callback: Callable[..., object]) -> None:
        self._callbacks.append(callback)

    def disconnect(self, callback: Callable[..., object] | None = None) -> None:
        if callback is None:
            self._callbacks.clear()
            return
        self._callbacks.remove(callback)

    def emit(self, *args: object) -> None:
        for callback in tuple(self._callbacks):
            callback(*args)


class SessionSignals:
    """Workspace-wide signals for preference and corpus-registration changes. Most
    preference signals emit ``(old, new)``. ``cilium_filter_defaults_changed`` emits
    ``(model_id, name, old, new)``, ``brush_size_um_changed`` emits ``(target,
    old_um, new_um)``, ``channel_marker_defaults_changed`` emits ``(marker_id, field,
    old, new)``, and ``sample_package_dirs_changed`` emits no arguments.
    """

    def __init__(self) -> None:
        self.channel_marker_defaults_changed = _Signal()
        # Emitted (model_id, threshold name, old, new) when a cilium-filter
        # threshold saved for one cilium model changes.
        self.cilium_filter_defaults_changed = _Signal()
        self.nucleus_diameter_changed = _Signal()
        self.nucleus_inference_auto_diameter_changed = _Signal()
        self.workspace_root_changed = _Signal()
        self.sample_package_dirs_changed = _Signal()
        self.annotator_identity_changed = _Signal()
        self.package_export_root_changed = _Signal()
        # Measurement output changes carry (old, new).
        self.measurement_output_dir_changed = _Signal()
        self.channel_conventions_changed = _Signal()
        self.builtin_conventions_disabled_changed = _Signal()
        self.convention_active_changed = _Signal()
        self.cilium_mask_fill_mode_changed = _Signal()
        self.nucleus_profile_id_changed = _Signal()
        self.cilium_profile_id_changed = _Signal()
        # (target, old_um, new_um) lets the active target adopt a saved
        # brush width in micrometres while retaining a local override.
        self.brush_size_um_changed = _Signal()


def should_reseed_default(
    *,
    override_active: bool,
    current_value: object | None = None,
    old_default: object | None = None,
    editor: _Focusable | None = None,
) -> bool:
    """Return ``True`` only when no override is active, any supplied ``editor`` does not
    have focus, and ``current_value == old_default``.
    """

    if override_active:
        return False
    if editor is not None and editor.hasFocus():
        return False
    if current_value != old_default:
        return False
    return True
