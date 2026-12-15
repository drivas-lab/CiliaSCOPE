"""Masks target routing, click-to-select, and tool activation.

Owns the state machine that responds to target-radio changes, routes mask
clicks to selection or hint updates, and dispatches tool activation hooks,
so the dock widget itself holds none of that logic.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from app_model.types import KeyCode, KeyMod

from ciliascope.data.object_projection import (
    owner_nearest_point,
    unique_nearest_label_seed,
)
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE
from ciliascope_napari.shared.interaction.constants import (
    CILIUM_CLICK_HIT_RADIUS_PX,
    CLICK_HIT_RADIUS_PX,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.overlays.object_projection_ui import (
    NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON,
    active_nucleus_projection_is_read_only,
    nucleus_projection_is_read_only,
)
from ciliascope.state.annotation_state import AnnotationState

if TYPE_CHECKING:
    from ciliascope_napari.surfaces.annotate.instance_ops.instance_edit import PaneRole

_LABELS_KEY_BINDING_SHADOWS = (
    "2",
    "3",
    "4",
    "5",
    KeyMod.CtrlCmd | KeyCode.KeyZ,
    KeyMod.CtrlCmd | KeyMod.Shift | KeyCode.KeyZ,
)


class AnnotateTargetRouter:
    """Routes Masks target changes, click-to-select, and tool hooks.

    A plain Python class: no QWidget, no QObject. Dependencies arrive
    as keyword-only constructor arguments: shared state, the napari
    viewer, section widgets (typed as ``Any`` to avoid Qt imports), and
    callables for operations that remain on the widget.
    """

    def __init__(
        self,
        *,
        state: AnnotationState,
        viewer: Any,
        # Section / widget references (typed Any, no Qt import).
        mask_schema_section: Any,
        instance_edit_section: Any,
        closed_contour_section: Any | None = None,
        selection_overlay: Any,
        smart_add_section: Any,
        livewire_section: Any,
        tool_palette: Any,
        target_radio: Any,
        nucleus_object_editor: Any | None = None,
        # Mutable containers owned by the widget.
        click_to_select_bindings: dict[int, tuple[Any, Any]],
        # Callable adapters for widget-level actions.
        set_status: Callable[[str], None],
        get_hint_label: Callable[[], Any | None],
        get_workflow_tabs: Callable[[], Any],
        get_workflow_tab_indices: Callable[[], dict[str, int]],
        get_active_sub_section: Callable[[], str] | None = None,
        get_target_tool_handlers: Callable[[], dict[str, tuple[Any, ...]]],
        get_tool_hooks_by_name: Callable[[], dict[str, Callable[[], None]]],
        cancel_smart_add_run: Callable[[], None],
        uninstall_smart_add_callbacks: Callable[[], None],
        clear_smart_add_preview: Callable[[], None],
        set_smart_add_overlap_context: Callable[[Any], None],
        cancel_livewire_outline: Callable[[], None],
        capture_brush_snapshot: Callable[[str], None],
        mask_coordinator_refresh_tool_palette_enablement: Callable[[], None],
        can_reject_latest_smart_add: Callable[[], bool],
        set_filtered_nucleus_context: Callable[[Any], None],
    ) -> None:
        self._state = state
        self._viewer = viewer
        # Section references.
        self._mask_schema_section = mask_schema_section
        self._instance_edit_section = instance_edit_section
        self._closed_contour_section = closed_contour_section
        self._selection_overlay = selection_overlay
        self._smart_add_section = smart_add_section
        self._livewire_section = livewire_section
        self._tool_palette = tool_palette
        self._target_radio = target_radio
        self._nucleus_object_editor = nucleus_object_editor
        # Mutable container.
        self._click_to_select_bindings = click_to_select_bindings
        # Callable adapters.
        self._set_status = set_status
        self._get_hint_label = get_hint_label
        self._get_workflow_tabs = get_workflow_tabs
        self._get_workflow_tab_indices = get_workflow_tab_indices
        self._get_active_sub_section = get_active_sub_section
        self._get_target_tool_handlers = get_target_tool_handlers
        self._get_tool_hooks_by_name = get_tool_hooks_by_name
        self._cancel_smart_add_run = cancel_smart_add_run
        self._uninstall_smart_add_callbacks = uninstall_smart_add_callbacks
        self._clear_smart_add_preview = clear_smart_add_preview
        self._set_smart_add_overlap_context = set_smart_add_overlap_context
        self._cancel_livewire_outline = cancel_livewire_outline
        self._capture_brush_snapshot = capture_brush_snapshot
        self._mask_coordinator_refresh = mask_coordinator_refresh_tool_palette_enablement
        self._can_reject_latest_smart_add = can_reject_latest_smart_add
        self._set_filtered_nucleus_context = set_filtered_nucleus_context
        self._selection_refresh_callback: Callable[[], None] | None = None
        # The widget composition root assigns this to a callable returning
        # whether an edit session is in flight, once the
        # EditSessionCoordinator exists. With a session active,
        # ``clear_annotate_selection`` is a no-op so the user cannot
        # strand the session by zero-ing the selection out from under it.
        self._is_edit_session_active: Callable[[], bool] | None = None

    # ------------------------------------------------------------------
    # Target resolution
    # ------------------------------------------------------------------

    def target_layer_for(self, target_id: str) -> Any | None:
        """Return the napari layer for the named target, as chosen in Masks.

        Cilium / nucleus targets resolve to the corresponding mask
        Labels layer. Returns ``None`` if the target's layer does not
        exist yet.
        """
        if target_id == "cilium":
            layer = self._state.layers.active_layer_for("cilium")
            if layer is None:
                return None
            schema_id = self.primary_schema_id()
            if schema_id in (None, CILIUM_INSTANCE.schema_id):
                return layer
            return None
        if target_id == "nucleus":
            if self._state.layers.nucleus_mask_layer is not None:
                return self._state.layers.active_layer_for("nucleus")
            if self.primary_schema_id() == NUCLEUS_INSTANCE.schema_id:
                return self._state.layers.active_layer_for("nucleus")
            return None
        return None

    def primary_schema_id(self) -> str | None:
        return self._state.schema.schema_id if self._state.schema is not None else None

    def target_id_for_mask_layer(self, layer: Any) -> str | None:
        if (
            same_layer(layer, self._state.layers.mask_layer)
            and self._state.layers.nucleus_mask_layer is None
            and self.primary_schema_id() == NUCLEUS_INSTANCE.schema_id
        ):
            return self._state.layers.target_for_layer(
                layer,
                equality_fn=same_layer,
            )
        if same_layer(layer, self._state.layers.nucleus_mask_layer):
            return self._state.layers.target_for_layer(
                layer,
                equality_fn=same_layer,
            )
        if same_layer(layer, self._state.layers.mask_layer):
            target_layer = self.target_layer_for("cilium")
            if target_layer is not None and same_layer(layer, target_layer):
                return "cilium"
        return None

    def target_for_click_position(
        self,
        row: int,
        col: int,
        *,
        world_position: Any | None = None,
        source_tab: str = "annotate",
    ) -> tuple[str | None, Any | None, int, int]:
        """Probe both mask layers at ``(row, col)`` and return the
        selected target for a direct or uniquely nearby labelled hit,
        that mask layer, and the coordinates in that layer's data space.

        Used to route clicks by *position* rather than by the napari
        layer that happened to receive the event. The napari-active
        layer absorbs canvas clicks even when the cursor is over the
        other target's instance, so a layer-based routing decision
        flips the annotator's intent. Returns ``(None, None, row, col)``
        when the click is on background in both masks.
        """
        nucleus_mask = self.target_layer_for("nucleus")
        cilium_mask = self.target_layer_for("cilium")
        candidates: dict[str, tuple[Any, np.ndarray, int, int, bool, bool]] = {}
        for target_id, candidate in (
            ("cilium", cilium_mask),
            ("nucleus", nucleus_mask),
        ):
            if candidate is None:
                continue
            if not bool(getattr(candidate, "visible", True)):
                continue
            candidate_row_col = self._row_col_for_layer(
                candidate,
                row=row,
                col=col,
                world_position=world_position,
            )
            if candidate_row_col is None:
                continue
            candidate_row, candidate_col = candidate_row_col
            data = getattr(candidate, "data", None)
            if data is None:
                continue
            array = np.asarray(data)
            if array.ndim != 2:
                continue
            rows, cols = array.shape
            if not (0 <= candidate_row < rows and 0 <= candidate_col < cols):
                continue
            direct_hit = int(array[candidate_row, candidate_col]) > 0
            nearby_hit = (
                unique_nearest_label_seed(
                    array,
                    row=candidate_row,
                    col=candidate_col,
                    radius=self._click_hit_radius_for_target(target_id),
                )
                is not None
            )
            candidates[target_id] = (
                candidate,
                array,
                candidate_row,
                candidate_col,
                direct_hit,
                nearby_hit,
            )
        # Masks gives ownership of ambiguous canvas clicks to the
        # explicit active target. Basal bodies, Parent links and no-target
        # flows may still infer a target from the hit-test result.
        cilium_candidate = candidates.get("cilium")
        nucleus_candidate = candidates.get("nucleus")
        active = getattr(self._state, "active_annotate_target", None)
        if source_tab == "annotate" and active in {"cilium", "nucleus"}:
            active_candidate = candidates.get(active)
            if active_candidate is not None:
                layer, _array, candidate_row, candidate_col, direct_hit, nearby_hit = (
                    active_candidate
                )
                if direct_hit:
                    return active, layer, candidate_row, candidate_col
                other = "nucleus" if active == "cilium" else "cilium"
                other_candidate = candidates.get(other)
                other_direct = bool(other_candidate is not None and other_candidate[4])
                if nearby_hit and not other_direct:
                    return active, layer, candidate_row, candidate_col
        cilium_nearby_has_priority = source_tab == "basal"
        if cilium_candidate is not None:
            layer, _array, candidate_row, candidate_col, direct_hit, nearby_hit = cilium_candidate
            if direct_hit or (nearby_hit and cilium_nearby_has_priority):
                return "cilium", layer, candidate_row, candidate_col
        if nucleus_candidate is not None:
            layer, _array, candidate_row, candidate_col, direct_hit, nearby_hit = nucleus_candidate
            if direct_hit:
                return "nucleus", layer, candidate_row, candidate_col
        if nucleus_candidate is not None:
            layer, _array, candidate_row, candidate_col, _direct_hit, nearby_hit = nucleus_candidate
            if nearby_hit:
                return "nucleus", layer, candidate_row, candidate_col
        if cilium_candidate is not None:
            layer, _array, candidate_row, candidate_col, _direct_hit, nearby_hit = cilium_candidate
            if nearby_hit and active != "nucleus":
                return "cilium", layer, candidate_row, candidate_col
        return None, None, row, col

    def _row_col_for_layer(
        self,
        layer: Any,
        *,
        row: int,
        col: int,
        world_position: Any | None = None,
    ) -> tuple[int, int] | None:
        if world_position is None:
            return int(row), int(col)
        converter = getattr(layer, "world_to_data", None)
        try:
            coord = converter(world_position) if callable(converter) else world_position
        except Exception:
            coord = world_position
        if coord is None or len(coord) < 2:
            return None
        return int(round(float(coord[-2]))), int(round(float(coord[-1])))

    def _click_hit_radius_for_target(self, target_id: str | None) -> int:
        if target_id == "cilium":
            return int(CILIUM_CLICK_HIT_RADIUS_PX)
        return int(CLICK_HIT_RADIUS_PX)

    def target_display_name(self, target: str | None) -> str:
        if target == "nucleus":
            return "Nucleus"
        return "Cilium"

    def selection_target_for_display(self, target: str | None) -> str | None:
        if target in {"cilium", "nucleus"}:
            return target
        selected_ids = tuple(getattr(self._state, "selected_ids", ()) or ())
        if not selected_ids:
            return target
        if self.layer_selected_label_matches(self._state.layers.nucleus_mask_layer, selected_ids):
            return "nucleus"
        if self.layer_selected_label_matches(self._state.layers.mask_layer, selected_ids):
            return self.target_id_for_mask_layer(self._state.layers.mask_layer)
        active_layer = getattr(getattr(self._viewer, "layers", None), "selection", None)
        active_layer = getattr(active_layer, "active", None)
        if same_layer(active_layer, self._state.layers.nucleus_mask_layer):
            return "nucleus"
        if same_layer(active_layer, self._state.layers.mask_layer):
            return self.target_id_for_mask_layer(active_layer)
        return target

    # ------------------------------------------------------------------
    # Target state machine
    # ------------------------------------------------------------------

    def on_target_changed(self, target_id: str) -> None:
        """Run the Masks target-radio transaction.

        Picking a target makes its mask the active napari layer,
        rebuilds the tool palette's handler list to the target's
        tools, clears any selection on every Labels mask so the old
        halo retires (and a stale ``selected_label`` does not seed
        the next overlay refresh), refreshes the selection overlay
        against the new active target, drops transient tool-input
        layers (closed-contour and split previews), resets every
        Labels mask back to ``pan_zoom`` so a paint / erase mode armed
        on the old target does not carry over, and tells
        InstanceEditSection to follow the radio-picked mask for Merge
        / Split / Delete.

        When the target has not changed, the same path repairs the
        canvas selection state: the target Labels layer becomes active,
        transient tools are cancelled, and the layer returns to
        click-to-select mode without erasing the selected instance ids.
        If a new sample cleared the layer while leaving the target
        active, the same click still creates the missing target mask.
        """
        if target_id not in {"cilium", "nucleus"}:
            return
        target_unchanged = self._state.active_annotate_target == target_id
        target_layer_existed = self.target_layer_for(target_id) is not None
        if target_unchanged and target_layer_existed:
            self.cancel_active_tool_state()
            self.prepare_target_layer_for_selection(target_id)
            self._instance_edit_section.sync_target_from_state()
            self._selection_overlay.refresh()
            self.refresh_tool_palette_enablement()
            self.refresh_palette_action_state()
            self.refresh_annotate_target_hint()
            return
        self._cancel_livewire_outline()
        self._cancel_smart_add_run()
        self._uninstall_smart_add_callbacks()
        self._clear_smart_add_preview()
        self._set_smart_add_overlap_context(None)
        self._smart_add_section.clear_overlap_choice()
        self.ensure_mask_for_target(target_id)
        target_layer = self.target_layer_for(target_id)
        if target_layer is not None:
            set_active_layer(self._viewer, target_layer)
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            if same_layer(layer, target_layer) and target_id in {"cilium", "nucleus"}:
                set_selected_label(layer, self.next_positive_label(layer))
            else:
                set_selected_label(layer, 0)
            if getattr(layer, "mode", "pan_zoom") not in {"pan_zoom", "transform"}:
                set_layer_mode(layer, "pan_zoom")
        if target_id in {"cilium", "nucleus"}:
            self._state.selection.arm_target(target_id)
        else:
            self._state.selection.clear_selection(clear_target=True)
        if self._nucleus_object_editor is not None:
            self._nucleus_object_editor.refresh_panel()
        new_handlers = self._get_target_tool_handlers().get(target_id, ())
        self._tool_palette.set_handlers(new_handlers)
        self.refresh_tool_palette_enablement()
        if self._closed_contour_section is not None:
            self._closed_contour_section.clear_transient_input()
        self._instance_edit_section.on_active_target_changed()
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    def ensure_mask_for_target(self, target_id: str) -> None:
        if self._state.image_layer is None:
            return
        if target_id == "cilium":
            if self.target_layer_for("cilium") is not None:
                return
            if self._state.layers.mask_layer is not None:
                return
            self._mask_schema_section.schema_combo.setCurrentText(CILIUM_INSTANCE.schema_id)
            self._mask_schema_section._create_mask()
            self._set_status("Created cilium mask for annotation.")
            return
        if target_id == "nucleus":
            if self.target_layer_for("nucleus") is not None:
                return
            if active_nucleus_projection_is_read_only(self._state):
                self._set_status(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
                return
            self._mask_schema_section._create_nucleus_companion()
            self._set_status("Created nucleus mask for annotation.")

    def sync_target_radio_checked_to_state(self) -> None:
        target = self._state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            return
        for (
            button,
            button_target,
        ) in self._target_radio._target_by_button.items():
            if button_target == target and button.isEnabled():
                was_blocked = button.blockSignals(True)
                button.setChecked(True)
                button.blockSignals(was_blocked)
                break
        self._target_radio.refresh_active_styling()
        new_handlers = self._get_target_tool_handlers().get(target, ())
        current_labels = tuple(handler.label for handler in self._tool_palette.handlers)
        new_labels = tuple(handler.label for handler in new_handlers)
        if current_labels != new_labels:
            self._tool_palette.set_handlers(new_handlers)
            self.refresh_tool_palette_enablement()
        if target in ("cilium", "nucleus"):
            self._instance_edit_section.sync_target_from_state()
        self.refresh_palette_action_state()

    def next_positive_label(self, layer: Any) -> int:
        if getattr(layer.data, "size", None) == 0:
            return 1
        current_max = int(np.max(layer.data))
        return max(current_max + 1, 1)

    # ------------------------------------------------------------------
    # Click-to-select
    # ------------------------------------------------------------------

    def install_click_to_select_callbacks(self) -> None:
        """Install the click-to-select adapter on both mask layers
        and on the image layers.

        The image-layer bindings are the fallback path: napari delivers
        mouse events only to the napari-active layer, so a click while
        any image channel is active would never reach the mask layers'
        callbacks. The image adapter probes both mask layers at the
        click position and routes the event to the labeled one, so a
        user can click on the canvas and select an instance regardless
        of which loaded image channel is napari-active.

        Idempotent. Removes any previously-installed adapter before
        appending a fresh one so a re-bind after a sample reload does
        not stack duplicate callbacks. Tests call this directly when
        wiring a mask layer onto a freshly constructed widget.
        """
        self.uninstall_click_to_select_callbacks()
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            cbs = getattr(layer, "mouse_drag_callbacks", None)
            if cbs is None:
                continue
            from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only

            adapter = left_click_only(self.make_click_to_select_adapter())
            cbs.append(adapter)
            self._click_to_select_bindings[id(layer)] = (layer, adapter)
        image_layers = []
        for image_layer in tuple(getattr(self._state, "image_layers", ()) or ()):
            if image_layer is not None and all(
                not same_layer(image_layer, existing) for existing in image_layers
            ):
                image_layers.append(image_layer)
        image_layer = getattr(self._state, "image_layer", None)
        if image_layer is not None and all(
            not same_layer(image_layer, existing) for existing in image_layers
        ):
            image_layers.append(image_layer)
        for image_layer in image_layers:
            cbs = getattr(image_layer, "mouse_drag_callbacks", None)
            if cbs is not None:
                from ciliascope_napari.shared.interaction.mouse_callback_guards import (
                    left_click_only,
                )

                adapter = left_click_only(self.make_image_click_to_select_adapter())
                cbs.append(adapter)
                self._click_to_select_bindings[id(image_layer)] = (
                    image_layer,
                    adapter,
                )

    def uninstall_click_to_select_callbacks(self) -> None:
        for layer, adapter in tuple(self._click_to_select_bindings.values()):
            cbs = getattr(layer, "mouse_drag_callbacks", None)
            if cbs is None:
                continue
            try:
                cbs.remove(adapter)
            except ValueError:
                pass
        self._click_to_select_bindings.clear()

    def suppress_labels_key_bindings(self) -> None:
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            for key in _LABELS_KEY_BINDING_SHADOWS:
                try:
                    layer.bind_key(key, lambda *_: None, overwrite=True)
                except Exception:
                    pass

    def make_click_to_select_adapter(self) -> Callable:
        def adapter(layer: Any, event: Any) -> None:
            if getattr(event, "type", None) != "mouse_press":
                return
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            row_col = self._row_col_for_layer(layer, row=0, col=0, world_position=position)
            if row_col is None:
                return
            row, col = row_col
            modifiers = tuple(getattr(event, "modifiers", ()) or ())
            self.handle_mask_click(
                layer,
                row=row,
                col=col,
                modifiers=modifiers,
                world_position=position,
            )

        return adapter

    def make_image_click_to_select_adapter(self) -> Callable:
        """Adapter for the image layer that routes the click to the
        mask layer underneath the cursor.

        Probes nucleus_mask_layer and mask_layer at the click position.
        If a labeled pixel or unique nearby label is found, calls
        ``handle_mask_click`` with that layer so the regular routing
        path runs. If neither layer resolves a label, the active
        target's mask may still receive the click, but empty clicks are
        selection-preserving no-ops.
        """

        def adapter(_layer: Any, event: Any) -> None:
            if getattr(event, "type", None) != "mouse_press":
                return
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            modifiers = tuple(getattr(event, "modifiers", ()) or ())
            active_target = getattr(self._state, "active_annotate_target", None)
            fallback = (
                self.target_layer_for(active_target)
                if active_target in {"cilium", "nucleus"}
                else None
            )
            if fallback is None:
                fallback = self.target_layer_for("nucleus")
            if fallback is None:
                fallback = self.target_layer_for("cilium")
            if fallback is None:
                return
            row_col = self._row_col_for_layer(fallback, row=0, col=0, world_position=position)
            if row_col is None:
                return
            row, col = row_col
            self.handle_mask_click(
                fallback,
                row=row,
                col=col,
                modifiers=modifiers,
                world_position=position,
            )

        return adapter

    def _route_click_to_nucleus_object_editor(
        self, row: int, col: int, modifiers: Any
    ) -> None:
        """Hand a nucleus click to the object editor and refresh what it affects."""
        self._nucleus_object_editor.handle_click(
            row=row,
            col=col,
            modifiers=modifiers,
        )
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        if self._selection_refresh_callback is not None:
            self._selection_refresh_callback()
        self.refresh_tool_palette_enablement()
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    def handle_mask_click(
        self,
        layer: Any,
        *,
        row: int,
        col: int,
        modifiers: tuple,
        source_tab: str = "annotate",
        world_position: Any | None = None,
    ) -> None:
        """Resolve a click on the cilium or nucleus mask into a selection.

        Public entry point for the napari mouse-event adapter and for
        behavioural tests. The selection write only happens when the
        Masks is active, no plugin tool is armed, and the mask
        layer's mode is ``pan_zoom`` or ``transform``. Tool-active and
        paint-mode clicks leave selection unchanged and explain how to
        return to click-to-select.

        On a directly hit or uniquely nearby label the method writes
        ``state.selected_ids`` and the layer's ``selected_label``;
        ``Control`` extends rather than resets. Empty and
        out-of-bounds clicks preserve the current selection.
        """
        tab_indices = self._get_workflow_tab_indices()
        # The mask tools, parent links, and basal bodies all live on the
        # Masks tab; which of them owns the click is the open sub-section.
        source_name = {
            "annotate": "Annotate",
            "link": "Annotate",
            "basal": "Annotate",
        }.get(source_tab, source_tab.title())
        source_idx = tab_indices.get(source_name)
        if source_idx is None:
            return
        if self._get_workflow_tabs().currentIndex() != source_idx:
            return
        required_sub_section = {"annotate": "masks", "link": "links", "basal": "basal"}.get(
            source_tab
        )
        if (
            required_sub_section is not None
            and self._get_active_sub_section is not None
            and self._get_active_sub_section() != required_sub_section
        ):
            return
        selection_only = source_tab in {"basal", "link"}
        # Route by *where the click landed in the data*, not by which
        # napari layer happened to receive the event. The napari-active
        # layer absorbs every canvas click; using that as the target
        # signal makes the annotator's intent depend on the layer panel
        # rather than the cursor.
        probed_target, probed_layer, probed_row, probed_col = self.target_for_click_position(
            row,
            col,
            world_position=world_position,
            source_tab=source_tab,
        )
        if probed_target is not None:
            clicked_target = probed_target
            layer = probed_layer
            row = probed_row
            col = probed_col
        else:
            clicked_target = self.target_id_for_mask_layer(layer)
            if clicked_target is None:
                return
        if (
            not selection_only
            and clicked_target == "nucleus"
            and nucleus_projection_is_read_only(self._state)
            and self._nucleus_object_editor is not None
            and self._nucleus_object_editor.is_editing
        ):
            self._route_click_to_nucleus_object_editor(row, col, modifiers)
            return
        if not selection_only and self._tool_palette.active_tool_index() is not None:
            active_tool = self.active_tool_label()
            if active_tool == "Click-add":
                return
            if self._is_edit_session_active is not None and self._is_edit_session_active():
                self.show_annotate_hint("Save or Discard first to select another object.")
                self.refresh_palette_action_state()
                return
            self.show_annotate_hint(f"Stop {active_tool} first to select an object.")
            self.refresh_palette_action_state()
            return
        mode = getattr(layer, "mode", "pan_zoom")
        if not selection_only and mode not in {"pan_zoom", "transform"}:
            self.show_annotate_hint("Stop the active tool first to select an object.")
            self.refresh_palette_action_state()
            return
        active_target = getattr(self._state, "active_annotate_target", None)
        if active_target not in {"cilium", "nucleus"}:
            active_target = None
        armed_target = active_target
        if selection_only:
            active_target = None
            armed_target = None
        elif probed_target is not None and armed_target is None:
            # No target is chosen in Masks yet, so the first labelled
            # click establishes the target from the hit-test result.
            self.on_target_changed(probed_target)
            active_target = probed_target
            armed_target = probed_target
        elif probed_target is not None and armed_target != probed_target:
            target_name = self.target_display_name(armed_target)
            clicked_name = self.target_display_name(probed_target)
            self.show_annotate_hint(
                f"Target is {target_name}; choose {clicked_name} to select that mask."
            )
            self.refresh_palette_action_state()
            return
        if active_target in {"cilium", "nucleus"}:
            target_layer = self.target_layer_for(active_target)
            if target_layer is None or not same_layer(layer, target_layer):
                target_name = self.target_display_name(active_target)
                clicked_name = self.target_display_name(clicked_target)
                self.show_annotate_hint(
                    f"Target is {target_name}; choose {clicked_name} to select that mask."
                )
                return
        data = getattr(layer, "data", None)
        if data is None:
            return
        array = np.asarray(data)
        if array.ndim != 2:
            return
        rows, cols = array.shape
        if not (0 <= row < rows and 0 <= col < cols):
            return
        if (
            clicked_target == "nucleus"
            and nucleus_projection_is_read_only(self._state)
            and self._nucleus_object_editor is not None
        ):
            self._route_click_to_nucleus_object_editor(row, col, modifiers)
            return
        # A click on a pixel shared by two or more object-backed instances has no
        # canonical owner under lowest-id-wins; select the instance whose centroid
        # is nearest the click instead of whichever id the projection happens to
        # show. A non-shared pixel resolves from the integer label image as usual.
        nearest_owner = None
        if clicked_target in {"nucleus", "cilium"}:
            target_masks = (
                self._state.nucleus_object_masks
                if clicked_target == "nucleus"
                else self._state.cilium_object_masks
            )
            if target_masks:
                nearest_owner = owner_nearest_point(target_masks, row, col)
        if nearest_owner is not None:
            label, seed_row, seed_col = int(nearest_owner), row, col
        else:
            resolved = unique_nearest_label_seed(
                array,
                row=row,
                col=col,
                radius=self._click_hit_radius_for_target(clicked_target),
            )
            if resolved is None:
                label = 0
                seed_row = row
                seed_col = col
            else:
                label, seed_row, seed_col = resolved
        if label == 0:
            return
        if selection_only:
            active_target = clicked_target
            self._state.selection.set_active_target(None)
        removed_selected_label = False
        if "Control" in modifiers:
            if label in self._state.selection.selected_ids:
                self._state.selection.remove_one(active_target, int(label))
                removed_selected_label = True
            else:
                self._state.selection.toggle_one(active_target, int(label))
        else:
            if active_target in {"cilium", "nucleus"}:
                self.clear_selection_seeds_for_target(active_target)
                self._state.selection.select_one(active_target, int(label))
        if active_target in {"cilium", "nucleus"} and not removed_selected_label:
            self.record_selection_seed(
                target=active_target,
                instance_id=label,
                row=seed_row,
                col=seed_col,
            )
        set_selected_label(
            layer,
            self._state.selected_ids[-1]
            if self._state.selected_ids
            else self.next_positive_label(layer),
        )
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        self.refresh_tool_palette_enablement()
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    # ------------------------------------------------------------------
    # Tool activation
    # ------------------------------------------------------------------

    def on_tool_activated(self, index: int) -> None:
        """Run the per-tool activation hook (re-parent + mode set)."""
        if not (0 <= index < len(self._tool_palette.handlers)):
            return
        handler = self._tool_palette.handlers[index]
        if handler.label != "Click-add":
            self._cancel_smart_add_run()
            self._uninstall_smart_add_callbacks()
            self._clear_smart_add_preview()
            self._set_smart_add_overlap_context(None)
            self._smart_add_section.clear_overlap_choice()
        if handler.label != "Outline":
            self._cancel_livewire_outline()
        hook = self._get_tool_hooks_by_name().get(handler.name)
        if hook is not None:
            hook()
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    def activate_instance_edit(self, pane: Any, role: PaneRole) -> None:
        """Re-parent InstanceEditSection into the active edit pane.

        ``role`` names the pane the user picked (``"merge"`` or
        ``"split"``). For split, the section auto-enters line-drawing
        mode so the user can immediately draw a split path on the canvas.
        """
        pane.host(self._instance_edit_section)
        self._instance_edit_section.set_pane_role(role)
        if role == "split":
            self._instance_edit_section.activate_for_split()

    def on_workflow_tab_switched(self, index: int) -> None:
        annotate_idx = self._get_workflow_tab_indices().get("Annotate")
        if annotate_idx is None:
            return
        if index != annotate_idx:
            self.cancel_active_tool_state()
            return
        # Entering the Masks: if the annotator already picked a
        # target on a previous visit, pin its mask as napari-active so
        # canvas clicks reach the mask layer's callbacks. When no target
        # is set, leave the state unchanged; the annotator's first radio
        # choice or labelled-mask click establishes the target.
        current = getattr(self._state, "active_annotate_target", None)
        if current in {"cilium", "nucleus"}:
            target_layer = self.target_layer_for(current)
            if target_layer is not None:
                set_active_layer(self._viewer, target_layer)

    # ------------------------------------------------------------------
    # Masks click-refusal line
    # ------------------------------------------------------------------

    def refresh_annotate_target_hint(self) -> None:
        """Take down the click-refusal line and re-arm selection on the target.

        The line under the Masks tools answers one canvas click that
        selected nothing; any later change of tool, target or selection
        clears it. The tile, target button and selection chip already show
        which tool is armed and what is selected, so nothing stands there
        between clicks.
        """

        label = self._get_hint_label()
        if label is None:
            return
        label.setText("")
        label.setVisible(False)
        if self.active_tool_label() == "Click-add":
            return
        if self._tool_palette.active_tool_index() is not None:
            return
        selected_ids = tuple(
            int(value)
            for value in (getattr(self._state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        active_target = getattr(self._state, "active_annotate_target", None)
        selection_target = self.selection_target_for_display(active_target)
        if selected_ids and selection_target in {"cilium", "nucleus"}:
            return
        if active_target in {"cilium", "nucleus"}:
            target_layer = self.target_layer_for(active_target)
            if target_layer is None:
                return
            controller = getattr(self, "_interaction_controller", None)
            if controller is None or controller.is_owner("annotate_selection"):
                self.arm_selection_target(active_target)

    def show_annotate_hint(self, text: str) -> None:
        label = self._get_hint_label()
        if label is None:
            return
        label.setText(text)
        label.setVisible(True)

    def layer_selected_label_matches(self, layer: Any, selected_ids: tuple[int, ...]) -> bool:
        if layer is None:
            return False
        try:
            selected_label = int(getattr(layer, "selected_label", 0) or 0)
        except (TypeError, ValueError):
            return False
        return selected_label > 0 and selected_label in {int(value) for value in selected_ids}

    def active_tool_label(self) -> str:
        index = self._tool_palette.active_tool_index()
        if index is None or index >= len(self._tool_palette.handlers):
            return "Tool"
        return self._tool_palette.handlers[index].label

    def active_tool_is(self, label: str) -> bool:
        return self.active_tool_label() == label

    # ------------------------------------------------------------------
    # Selection management
    # ------------------------------------------------------------------

    def clear_annotate_selection(self) -> None:
        if self._is_edit_session_active is not None and self._is_edit_session_active():
            # The user pressed Clear while an Edit-session is in flight.
            # Wiping selected_ids and the layer's selected_label would
            # leave the session pointing at an instance the rest of the
            # widget no longer believes is selected: the panel header
            # still reads "Editing C3" but the canvas state and the
            # palette no longer agree. The button is disabled in this
            # state at the palette level; this guard is the matching
            # safety check at the action site.
            return
        if self._tool_palette.active_tool_index() is not None:
            self.cancel_active_tool_state()
        self._state.selection.clear_selection(clear_target=False)
        active_target = getattr(self._state, "active_annotate_target", None)
        active_layer = self.target_layer_for(active_target)
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            if same_layer(layer, active_layer) and active_target in {"cilium", "nucleus"}:
                set_selected_label(layer, self.next_positive_label(layer))
            else:
                set_selected_label(layer, 0)
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    def cancel_active_tool_state(self) -> None:
        self._tool_palette.clear_active_tool()
        self._cancel_livewire_outline()
        self._cancel_smart_add_run()
        self._uninstall_smart_add_callbacks()
        self._clear_smart_add_preview()
        self._set_filtered_nucleus_context(None)
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            set_layer_mode(layer, "pan_zoom")
        if self._closed_contour_section is not None:
            self._closed_contour_section.cancel()
        self._instance_edit_section.cancel_split()
        self._smart_add_section.set_rejectable(self._can_reject_latest_smart_add())
        active_layer = self.target_layer_for(getattr(self._state, "active_annotate_target", None))
        if active_layer is not None:
            set_active_layer(self._viewer, active_layer)
        self.refresh_palette_action_state()
        self.refresh_annotate_target_hint()

    def can_cancel_annotate_tool_state(self) -> bool:
        if self._tool_palette is not None and self._tool_palette.active_tool_index() is not None:
            return True
        for layer in (
            self._state.layers.mask_layer,
            self._state.layers.nucleus_mask_layer,
        ):
            if layer is None:
                continue
            if getattr(layer, "mode", "pan_zoom") not in {
                "pan_zoom",
                "transform",
            }:
                return True
        return False

    def refresh_tool_palette_enablement(self) -> None:
        self._mask_coordinator_refresh()
        if self._selection_refresh_callback is not None:
            self._selection_refresh_callback()

    def refresh_palette_action_state(self) -> None:
        """Push selection / active-tool state into the palette footer.

        Called from the same Masks hooks that keep the selected-state
        surface in sync. The palette footer reads Stop-tool enablement
        and the dynamic Stop-tool label from this push.
        """
        if self._tool_palette is None:
            return
        active_tool = None
        index = self._tool_palette.active_tool_index()
        if index is not None and index < len(self._tool_palette.handlers):
            active_tool = self._tool_palette.handlers[index].label
        self._tool_palette.set_action_state(
            can_cancel_tool=self.can_cancel_annotate_tool_state(),
            active_tool_label=active_tool,
        )
        if self._selection_refresh_callback is not None:
            self._selection_refresh_callback()

    def arm_selection_target(self, target: str) -> None:
        """Activate the target mask layer and set click-to-select mode.

        This is the single arming contract for selection. Target radio
        changes, Link review, Basal review, hint repair, and stale-state
        recovery all converge here.
        """
        layer = self.target_layer_for(target)
        if layer is None:
            return
        set_active_layer(self._viewer, layer)
        if getattr(layer, "mode", "pan_zoom") != "pan_zoom":
            set_layer_mode(layer, "pan_zoom")

    def prepare_target_layer_for_selection(self, target: str) -> None:
        self.arm_selection_target(target)

    # ------------------------------------------------------------------
    # Selection seed tracking
    # ------------------------------------------------------------------

    def record_selection_seed(
        self,
        *,
        target: str,
        instance_id: int,
        row: int,
        col: int,
    ) -> None:
        if target not in {"cilium", "nucleus"} or int(instance_id) <= 0:
            return
        self._state.selection.record_seed(target, int(instance_id), int(row), int(col))

    def clear_selection_seeds_for_target(self, target: str) -> None:
        if target not in {"cilium", "nucleus"}:
            return
        self._state.selection.clear_seeds_for_target(target)

    def record_selection_seed_for_result(
        self,
        *,
        target: str,
        instance_id: int,
        mask: np.ndarray,
        seed_yx: tuple[int, int] | None,
    ) -> None:
        array = np.asarray(mask)
        if seed_yx is not None:
            row, col = int(seed_yx[0]), int(seed_yx[1])
            if (
                0 <= row < array.shape[0]
                and 0 <= col < array.shape[1]
                and int(array[row, col]) == int(instance_id)
            ):
                self.record_selection_seed(
                    target=target,
                    instance_id=int(instance_id),
                    row=row,
                    col=col,
                )
                return
        rows, cols = np.nonzero(array == int(instance_id))
        if rows.size == 0:
            return
        self.record_selection_seed(
            target=target,
            instance_id=int(instance_id),
            row=int(rows[0]),
            col=int(cols[0]),
        )

    def restore_selection_seeds_from_layer(
        self,
        *,
        target: str,
        layer: Any,
        selected_ids: tuple[int, ...],
    ) -> None:
        self.clear_selection_seeds_for_target(target)
        if layer is None:
            return
        array = np.asarray(getattr(layer, "data", None))
        if array.ndim != 2:
            return
        for instance_id in selected_ids:
            rows, cols = np.nonzero(array == int(instance_id))
            if rows.size:
                self.record_selection_seed(
                    target=target,
                    instance_id=int(instance_id),
                    row=int(rows[0]),
                    col=int(cols[0]),
                )

    def infer_selection_target(self) -> str | None:
        """Resolve the current selection target from state and seeds."""
        target = self._state.active_annotate_target
        if target in {"cilium", "nucleus"}:
            return target
        for sel_id in self._state.selected_ids or ():
            if (
                "cilium",
                int(sel_id),
            ) in self._state.selected_instance_seeds_yx:
                return "cilium"
            if (
                "nucleus",
                int(sel_id),
            ) in self._state.selected_instance_seeds_yx:
                return "nucleus"
        return None

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def can_reject_latest_smart_add(self) -> bool:
        return self._can_reject_latest_smart_add()
