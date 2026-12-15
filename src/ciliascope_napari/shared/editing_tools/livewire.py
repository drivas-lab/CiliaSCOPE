"""Livewire nucleus outline coordination."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from ciliascope.knowledge.channels.input_bindings import NUCLEUS_RUNNER_BINDING
from ciliascope.instance_edit.fill import fill_all_interior_holes_in_array
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope_napari.shared.editing_tools.history_ids import LIVEWIRE_HISTORY_ID
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
)
from ciliascope_napari.shared.layers.points import (
    add_points_layer,
    set_sliced_layer_data,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.object_mask_snapshot import (
    restore_object_state,
    snapshot_object_state,
)
from ciliascope.state.edit_history import EditHistory, LabelDelta

_LIVEWIRE_HISTORY_ID = LIVEWIRE_HISTORY_ID
_LIVEWIRE_RUNTIME_UNAVAILABLE_MESSAGE = (
    "Livewire outline needs OpenCV's segmentation module, which is not installed."
)


class _LivewireRuntimeUnavailableError(RuntimeError):
    """Raised when the optional OpenCV livewire runtime is unavailable."""


def _livewire_runtime():
    from ciliascope.instance_edit import livewire_outline

    try:
        cv2 = livewire_outline.load_cv2()
    except ImportError as exc:
        # OpenCV is either absent or its native imaging stack failed to
        # load; either way the livewire tool has no runtime.
        if exc.name == "cv2" or "cv2" in str(exc):
            raise _LivewireRuntimeUnavailableError(
                _LIVEWIRE_RUNTIME_UNAVAILABLE_MESSAGE
            ) from exc
        raise
    segmentation = getattr(cv2, "segmentation", None)
    if getattr(segmentation, "IntelligentScissorsMB", None) is None:
        raise _LivewireRuntimeUnavailableError(_LIVEWIRE_RUNTIME_UNAVAILABLE_MESSAGE)
    return livewire_outline


def _runtime_unavailable_text(error: _LivewireRuntimeUnavailableError) -> str:
    return refusal_or_failure(
        "Livewire outline", error, authored=(_LivewireRuntimeUnavailableError,)
    )


class LivewireToolCoordinator:
    """Coordinates the livewire nucleus outline tool."""

    def __init__(
        self,
        *,
        state: AnnotationState,
        viewer: Any,
        livewire_section: Any,
        tool_palette: Any,
        target_layer_for: Callable[[str], Any | None],
        find_image_layer_for_marker: Callable[[str], Any | None],
        mask_coordinator: Any,
        record_workspace_edit: Callable[[str], None],
        set_status: Callable[[str], None],
        refresh_palette_action_state: Callable[[], None],
        get_editable_nucleus_layer: Callable[[], Any | None] | None = None,
        get_editable_nucleus_instance_id: Callable[[], int | None] | None = None,
    ) -> None:
        self._state = state
        self._viewer = viewer
        self._livewire_section = livewire_section
        self._tool_palette = tool_palette
        self._target_layer_for = target_layer_for
        self._find_image_layer_for_marker = find_image_layer_for_marker
        self._mask_coordinator = mask_coordinator
        self._record_workspace_edit = record_workspace_edit
        self._set_status = set_status
        self._refresh_palette_action_state = refresh_palette_action_state
        self._get_editable_nucleus_layer = get_editable_nucleus_layer
        self._get_editable_nucleus_instance_id = get_editable_nucleus_instance_id

        self._livewire_bindings: dict[int, tuple[Any, Any]] = {}
        self._livewire_move_bindings: dict[int, tuple[Any, Any]] = {}
        self._livewire_key_bindings: list[Any] = []
        self._livewire_history: EditHistory = EditHistory(max_ops=16)
        self._livewire_history_layer: Any | None = None
        self._livewire_object_state_history: deque[
            tuple[dict[int, Any], dict[int, Any]]
        ] = deque()
        self._livewire_points_layer: Any | None = None
        self._livewire_shapes_layer: Any | None = None
        self._livewire_tentative_layer: Any | None = None
        self._livewire_halo_layer: Any | None = None
        self._livewire_session: Any | None = None
        self._livewire_last_move_time: float = 0.0

    def activate_livewire_outline(self, pane: Any) -> None:
        pane.host(self._livewire_section)
        try:
            _livewire_runtime()
        except _LivewireRuntimeUnavailableError as exc:
            self._livewire_section.status_label.setText(_runtime_unavailable_text(exc))
            return
        layer = self._livewire_mask_layer()
        if layer is None:
            self._livewire_section.status_label.setText(
                "Create the nucleus mask before outlining."
            )
            return
        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if dapi_layer is None:
            self._livewire_section.status_label.setText(
                "Load a DAPI channel before outlining."
            )
            return
        if set_layer_mode(layer, "pan_zoom"):
            set_active_layer(self._viewer, layer)
        self.install_livewire_callbacks()

    def install_livewire_callbacks(self) -> None:
        self.uninstall_livewire_callbacks()
        layer = self._livewire_mask_layer()
        if layer is None:
            return
        from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only

        drag_cbs = getattr(layer, "mouse_drag_callbacks", None)
        if drag_cbs is not None:
            adapter = left_click_only(self._make_livewire_adapter())
            drag_cbs.append(adapter)
            self._livewire_bindings[id(layer)] = (layer, adapter)
        move_cbs = getattr(layer, "mouse_move_callbacks", None)
        if move_cbs is not None:
            move_adapter = left_click_only(self._make_livewire_move_adapter())
            move_cbs.append(move_adapter)
            self._livewire_move_bindings[id(layer)] = (layer, move_adapter)
        try:
            layer.bind_key("Backspace", self._livewire_backspace_handler, overwrite=True)
            self._livewire_key_bindings.append(layer)
        except (AttributeError, RuntimeError, ValueError):
            pass
        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if dapi_layer is not None:
            try:
                runtime = _livewire_runtime()
            except _LivewireRuntimeUnavailableError as exc:
                self._livewire_section.status_label.setText(_runtime_unavailable_text(exc))
                return
            self._livewire_session = runtime.LivewireSession(
                np.asarray(dapi_layer.data)
            )

    def uninstall_livewire_callbacks(self) -> None:
        for layer, adapter in tuple(self._livewire_bindings.values()):
            cbs = getattr(layer, "mouse_drag_callbacks", None)
            if cbs is None:
                continue
            try:
                cbs.remove(adapter)
            except ValueError:
                pass
        self._livewire_bindings.clear()
        for layer, adapter in tuple(self._livewire_move_bindings.values()):
            cbs = getattr(layer, "mouse_move_callbacks", None)
            if cbs is None:
                continue
            try:
                cbs.remove(adapter)
            except ValueError:
                pass
        self._livewire_move_bindings.clear()
        for layer in self._livewire_key_bindings:
            try:
                layer.bind_key("Backspace", None, overwrite=True)
            except (AttributeError, RuntimeError, ValueError):
                pass
        self._livewire_key_bindings.clear()
        self._livewire_session = None

    def _make_livewire_adapter(self) -> Callable:
        def adapter(layer: Any, event: Any) -> None:
            if getattr(event, "type", None) != "mouse_press":
                return
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            row = int(round(float(position[-2])))
            col = int(round(float(position[-1])))
            self.handle_livewire_click(layer, row=row, col=col)

        return adapter

    def _make_livewire_move_adapter(self) -> Callable:
        def adapter(layer: Any, event: Any) -> None:
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            row = int(round(float(position[-2])))
            col = int(round(float(position[-1])))
            self.handle_livewire_move(layer, row=row, col=col)

        return adapter

    def _livewire_backspace_handler(self, _layer: Any) -> None:
        section = self._livewire_section
        if section.anchor_count > 0:
            section.remove_last_anchor()

    def on_livewire_anchor_removed(self) -> None:
        self.update_livewire_preview()
        self._clear_livewire_tentative()

    def handle_livewire_move(self, layer: Any, *, row: int, col: int) -> None:
        import time

        section = self._livewire_section
        if section.anchor_count < 1 or self._livewire_session is None:
            return

        now = time.monotonic()
        if now - self._livewire_last_move_time < 0.07:
            return
        self._livewire_last_move_time = now

        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if dapi_layer is None:
            return
        h, w = np.asarray(dapi_layer.data).shape[:2]
        row = max(0, min(row, h - 1))
        col = max(0, min(col, w - 1))

        last_anchor = section.anchors[-1]
        try:
            path = self._livewire_session.path_to(last_anchor, (row, col))
        except (AttributeError, RuntimeError, ValueError):
            return
        if not path:
            return

        path_arr = np.array(path)
        if self._livewire_tentative_layer is None:
            try:
                self._livewire_tentative_layer = self._viewer.add_shapes(
                    [path_arr],
                    shape_type="path",
                    name="CiliaSCOPE livewire tentative (not saved)",
                    edge_color=tokens.as_napari_color(tokens.translucent_white),
                    edge_width=2,
                )
            except (AttributeError, RuntimeError, ValueError):
                pass
        else:
            try:
                self._livewire_tentative_layer.data = [path_arr]
            except (AttributeError, RuntimeError, ValueError):
                pass

    def handle_livewire_click(self, layer: Any, *, row: int, col: int) -> None:
        section = self._livewire_section
        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if dapi_layer is None:
            return
        dapi = np.asarray(dapi_layer.data)
        h, w = dapi.shape[:2]
        row = max(0, min(row, h - 1))
        col = max(0, min(col, w - 1))

        if section.anchor_count == 0:
            correct_id = self._editable_nucleus_instance_id()
            existing_id = int(layer.data[row, col])
            if correct_id is not None:
                section.set_correct_mode(correct_id)
            elif existing_id > 0:
                section.set_correct_mode(existing_id)

        try:
            runtime = _livewire_runtime()
        except _LivewireRuntimeUnavailableError as exc:
            section.status_label.setText(_runtime_unavailable_text(exc))
            return
        snapped = runtime.snap_anchor_to_gradient(dapi, (row, col), radius=5)

        if section.anchor_count >= 3:
            first = section.anchors[0]
            dist = np.sqrt(
                (snapped[0] - first[0]) ** 2 + (snapped[1] - first[1]) ** 2
            )
            if dist < 10:
                section.close_and_save()
                return

        section.add_anchor(snapped)
        self._clear_livewire_tentative()
        self.update_livewire_preview()

    def update_livewire_preview(self) -> None:
        section = self._livewire_section
        anchors = section.anchors
        n = len(anchors)
        anchor_arr = np.array(anchors) if anchors else np.empty((0, 2))

        if self._livewire_points_layer is None:
            try:
                self._livewire_points_layer = add_points_layer(
                    self._viewer,
                    anchor_arr,
                    name="CiliaSCOPE livewire anchors (not saved)",
                    face_color=tokens.bootstrap_yellow,
                    border_color=tokens.bootstrap_outline_black,
                    size=8,
                )
            except (AttributeError, RuntimeError, ValueError):
                pass
        else:
            set_sliced_layer_data(self._livewire_points_layer, anchor_arr)

        if self._livewire_points_layer is not None and n > 0:
            colors = [
                tokens.as_napari_color(
                    tokens.fitting_preview_lime
                    if i == 0
                    else tokens.bootstrap_yellow
                )
                for i in range(n)
            ]
            sizes = [12 if i == 0 else 8 for i in range(n)]
            try:
                self._livewire_points_layer.face_color = colors
                self._livewire_points_layer.size = sizes
            except (AttributeError, RuntimeError, ValueError):
                pass

        self._update_close_zone_halo(anchors)

        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if n < 2 or dapi_layer is None:
            if self._livewire_shapes_layer is not None:
                self._livewire_shapes_layer.data = []
            return

        dapi = np.asarray(dapi_layer.data)
        session = self._livewire_session
        path_points: list[tuple[int, int]] = []
        for i in range(n - 1):
            if session is not None:
                segment = session.path_to(anchors[i], anchors[i + 1])
            else:
                try:
                    runtime = _livewire_runtime()
                except _LivewireRuntimeUnavailableError as exc:
                    section.status_label.setText(_runtime_unavailable_text(exc))
                    return
                segment = runtime.compute_livewire_path(
                    dapi, anchors[i], anchors[i + 1]
                )
            path_points.extend(segment[:-1])

        if not path_points:
            return

        path_arr = np.array(path_points)
        if self._livewire_shapes_layer is None:
            try:
                self._livewire_shapes_layer = self._viewer.add_shapes(
                    [path_arr],
                    shape_type="path",
                    name="CiliaSCOPE livewire path (not saved)",
                    edge_color=tokens.as_napari_color(tokens.reviewed_link),
                    edge_width=2,
                )
            except (AttributeError, RuntimeError, ValueError):
                pass
        else:
            self._livewire_shapes_layer.data = [path_arr]

    def _update_close_zone_halo(self, anchors: list[tuple[int, int]]) -> None:
        if len(anchors) >= 3:
            first = anchors[0]
            halo_center = np.array([[first[0], first[1]]])
            if self._livewire_halo_layer is None:
                try:
                    self._livewire_halo_layer = add_points_layer(
                        self._viewer,
                        halo_center,
                        name="CiliaSCOPE livewire close zone (not saved)",
                        face_color=tokens.livewire_close_halo_face,
                        border_color=tokens.translucent_green,
                        border_width=1.5,
                        size=20,
                    )
                except (AttributeError, RuntimeError, ValueError):
                    pass
            else:
                set_sliced_layer_data(self._livewire_halo_layer, halo_center)
        elif self._livewire_halo_layer is not None:
            try:
                self._viewer.layers.remove(self._livewire_halo_layer)
            except (ValueError, KeyError):
                pass
            self._livewire_halo_layer = None

    def _clear_livewire_tentative(self) -> None:
        if self._livewire_tentative_layer is not None:
            try:
                self._viewer.layers.remove(self._livewire_tentative_layer)
            except (ValueError, KeyError):
                pass
            self._livewire_tentative_layer = None

    def clear_livewire_preview(self) -> None:
        for layer in (
            self._livewire_points_layer,
            self._livewire_shapes_layer,
            self._livewire_tentative_layer,
            self._livewire_halo_layer,
        ):
            if layer is None:
                continue
            try:
                self._viewer.layers.remove(layer)
            except (ValueError, KeyError):
                pass
        self._livewire_points_layer = None
        self._livewire_shapes_layer = None
        self._livewire_tentative_layer = None
        self._livewire_halo_layer = None

    def cancel_livewire_outline(self) -> None:
        self._livewire_section.cancel()

    def on_livewire_cancelled(self) -> None:
        self.uninstall_livewire_callbacks()
        self.clear_livewire_preview()
        idx = getattr(self._tool_palette, "active_tool_index", lambda: None)()
        if (
            idx is not None
            and idx < len(self._tool_palette.handlers)
            and self._tool_palette.handlers[idx].label == "Outline"
        ):
            self.install_livewire_callbacks()

    def on_livewire_trace_saved(
        self, anchors: list[tuple[int, int]]
    ) -> None:
        layer = self._livewire_mask_layer()
        dapi_layer = self.find_image_layer_for_marker(NUCLEUS_RUNNER_BINDING.required_marker_id)
        if layer is None or dapi_layer is None:
            return
        dapi = np.asarray(dapi_layer.data)
        mask = np.asarray(layer.data)
        correct_id = self._livewire_section.correct_instance_id

        try:
            runtime = _livewire_runtime()
        except _LivewireRuntimeUnavailableError as exc:
            self._livewire_section.status_label.setText(_runtime_unavailable_text(exc))
            return

        result = runtime.trace_nucleus_outline(
            dapi=dapi,
            nucleus_mask=mask,
            anchors=anchors,
            correct_instance_id=correct_id,
        )

        updated_mask, _filled_count = fill_all_interior_holes_in_array(
            result.updated_mask,
            fill_label=result.instance_id,
        )
        target_layer = self._target_layer_for("nucleus")
        provisional_object_edit = not same_layer(layer, target_layer)
        # An outline traced across a neighbor pinches it in the lossy integer
        # layer, but that is same-target overlap, not a split: the neighbor
        # keeps its id and whole object mask, and the re-derived projection
        # rebuilds it. So the layer is not split here.
        changed = updated_mask != mask
        if not np.any(changed):
            return

        coords = np.nonzero(changed)
        delta = LabelDelta.from_pixel_change(mask, coords)
        if not same_layer(self._livewire_history_layer, layer):
            self._livewire_history.clear()
            # The object-state undo deque is aligned to the integer history for
            # one layer at a time; clearing the history on a layer switch must
            # clear it too, or an undo on the new layer pops a snapshot taken
            # for the old layer and overwrites the live per-object masks.
            self._livewire_object_state_history.clear()
            self._livewire_history_layer = layer
        if self._livewire_history.push(delta):
            if not provisional_object_edit:
                self._record_workspace_edit(_LIVEWIRE_HISTORY_ID)
                self._livewire_object_state_history.append(
                    snapshot_object_state(self._state, "nucleus")
                )
                while (
                    len(self._livewire_object_state_history)
                    > self._livewire_history.depth()
                ):
                    self._livewire_object_state_history.popleft()

        layer.data = updated_mask

        if not provisional_object_edit:
            # Fold any same-target collision the outline produced into the
            # per-object masks and re-derive the lowest-id-wins projection, so
            # an outline that overlaps a neighbor shares the pixels instead of
            # overwriting them.
            capture_overlap = getattr(
                self._mask_coordinator,
                "capture_object_overlap_from_mask_delta",
                None,
            )
            if callable(capture_overlap):
                capture_overlap(
                    target="nucleus",
                    pre_edit=mask,
                    post_edit=updated_mask,
                    active_id=int(result.instance_id),
                    save_records=True,
                )

        self._livewire_section.record_success(
            instance_id=result.instance_id,
            pixel_count=result.changed_pixels,
        )
        self.clear_livewire_preview()
        if not provisional_object_edit:
            self._mask_coordinator.notify_annotation_mutated()
            self._mask_coordinator.reset_prediction_cache()
        self._mask_coordinator.refresh_tool_palette_enablement()
        self._refresh_palette_action_state()

    def undo_livewire_edit(self) -> bool:
        layer = self._livewire_mask_layer()
        if (
            layer is None
            or not same_layer(self._livewire_history_layer, layer)
            or self._livewire_history.depth() == 0
        ):
            return False
        mask = np.asarray(layer.data)
        object_state = (
            self._livewire_object_state_history.pop()
            if self._livewire_object_state_history
            else None
        )
        self._livewire_history.undo(mask)
        layer.data = mask
        if object_state is not None:
            restore_object_state(
                self._state, "nucleus", object_state[0], object_state[1]
            )
        self._set_status("Livewire outline undone.")
        self._mask_coordinator.notify_annotation_mutated()
        self._mask_coordinator.refresh_tool_palette_enablement()
        self._refresh_palette_action_state()
        return True

    def can_undo_livewire_edit(self) -> bool:
        return (
            same_layer(
                self._livewire_history_layer, self._livewire_mask_layer()
            )
            and self._livewire_history.depth() > 0
        )

    def clear_history_for_layer(self, layer: Any) -> None:
        if same_layer(self._livewire_history_layer, layer):
            self._livewire_history.clear()
            self._livewire_history_layer = None
            self._livewire_object_state_history.clear()

    def clear_history(self) -> None:
        self._livewire_history.clear()
        self._livewire_history_layer = None
        self._livewire_object_state_history.clear()

    def _livewire_mask_layer(self) -> Any | None:
        get_editable_nucleus_layer = getattr(
            self,
            "_get_editable_nucleus_layer",
            None,
        )
        if get_editable_nucleus_layer is not None:
            layer = get_editable_nucleus_layer()
            if layer is not None:
                return layer
        return self._target_layer_for("nucleus")

    def livewire_outline_active_layer_spec(self):
        from ciliascope_napari.shared.interaction.controller import LayerSpec

        layer = self._livewire_mask_layer()
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="pan_zoom")

    def find_image_layer_for_marker(self, role_id: str):
        return self._find_image_layer_for_marker(role_id)

    def _editable_nucleus_instance_id(self) -> int | None:
        if self._get_editable_nucleus_instance_id is None:
            return None
        instance_id = self._get_editable_nucleus_instance_id()
        return None if instance_id is None else int(instance_id)
