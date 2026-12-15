"""Edit-session brush, erase, fill, and adjust-selected activation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class SubtoolActivator:
    """Owns edit-session subtool activation and fill click routing."""

    def __init__(
        self,
        *,
        session: Any,
        viewer: Any,
        nucleus_object_editor: Any | None,
        object_edit_is_active: Callable[[], bool],
        pin_session_layer: Callable[..., None],
        set_status: Callable[[str], None],
        do_fill_at_cursor: Callable[[int, int], None],
    ) -> None:
        self._session = session
        self._viewer = viewer
        self._nucleus_object_editor = nucleus_object_editor
        self._object_edit_is_active = object_edit_is_active
        self._pin_session_layer = pin_session_layer
        self._set_status = set_status
        self._do_fill_at_cursor = do_fill_at_cursor
        self._fill_click_adapter: tuple[Any, Any] | None = None
        self._active_tool_name: str | None = None
        self._expected_layer_mode: str = "pan_zoom"

    @property
    def active_tool_name(self) -> str | None:
        return self._active_tool_name

    @property
    def expected_layer_mode(self) -> str:
        return self._expected_layer_mode

    def activate_brush(self) -> None:
        if not self._session.is_active and not self._object_edit_is_active():
            return
        self.remove_fill_click_handler()
        self._active_tool_name = "Brush"
        self._expected_layer_mode = "paint"
        if self._object_edit_is_active():
            self._nucleus_object_editor.set_temporary_layer_mode("paint")
        else:
            self._pin_session_layer(
                mode="paint", selected_label=self._session.instance_id
            )

    def activate_erase(self) -> None:
        if not self._session.is_active and not self._object_edit_is_active():
            return
        self.remove_fill_click_handler()
        self._active_tool_name = "Erase"
        self._expected_layer_mode = "erase"
        if self._object_edit_is_active():
            self._nucleus_object_editor.set_temporary_layer_mode("erase")
        else:
            self._pin_session_layer(mode="erase")

    def activate_fill(self) -> None:
        if not self._session.is_active:
            return
        self._active_tool_name = "Fill"
        self._expected_layer_mode = "pan_zoom"
        self._pin_session_layer(mode="pan_zoom")
        self.install_fill_click_handler()
        self._set_status("Click inside a hole to fill it with the active label.")

    def activate_adjust_selected(self) -> None:
        """Default Edit-selected entry: handle-adjustment mode."""
        if not self._session.is_active and not self._object_edit_is_active():
            return
        self.remove_fill_click_handler()
        self._active_tool_name = "Adjust selected"
        self._expected_layer_mode = "pan_zoom"
        if self._object_edit_is_active():
            self._nucleus_object_editor.set_temporary_layer_mode("pan_zoom")
        else:
            self._pin_session_layer(
                mode="pan_zoom", selected_label=self._session.instance_id
            )

    def install_fill_click_handler(self) -> None:
        self.remove_fill_click_handler()
        layer = self._session.layer
        if layer is None:
            return

        def _fill_adapter(layer: Any, event: Any) -> None:
            if getattr(event, "type", None) != "mouse_press":
                return
            if not self._session.is_active:
                return
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            row = int(round(float(position[-2])))
            col = int(round(float(position[-1])))
            self._do_fill_at_cursor(row, col)

        from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only

        wrapped_fill_adapter = left_click_only(_fill_adapter)
        cbs = getattr(layer, "mouse_drag_callbacks", None)
        if cbs is not None:
            cbs.append(wrapped_fill_adapter)
        self._fill_click_adapter = (layer, wrapped_fill_adapter)

    def remove_fill_click_handler(self) -> None:
        if self._fill_click_adapter is None:
            return
        layer, adapter = self._fill_click_adapter
        cbs = getattr(layer, "mouse_drag_callbacks", None)
        if cbs is not None:
            try:
                cbs.remove(adapter)
            except ValueError:
                pass
        self._fill_click_adapter = None

    def reset_state(self) -> None:
        self._active_tool_name = None
        self._expected_layer_mode = "pan_zoom"
