"""Object-mask editor for overlap-capable nucleus annotations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import Any

import numpy as np
from qtpy.QtWidgets import QVBoxLayout, QWidget

from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    NUCLEUS_OBJECT_PROJECTION_POLICY,
    NucleusObject,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.nucleus_object_projection import derive_nucleus_instance_projection
from ciliascope.data.object_projection import object_ids_covering_point
from ciliascope.hashing import hash_sample_array
from ciliascope.instance_edit.normalize import count_connected_components
from ciliascope_napari.surfaces.annotate.object_names import objects_phrase
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.layers.layer_identity import (
    layer_still_present,
    same_layer,
)
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.overlays.object_projection_ui import (
    mark_nucleus_projection_layer_read_only,
)

NUCLEUS_OBJECT_EDIT_LAYER_NAME = "Nucleus being edited (temporary)"
SELECT_NUCLEUS_OBJECT_REASON = "Click a nucleus to edit it."
NEW_NUCLEUS_OBJECT_DISABLED_REASON = (
    "New nuclei cannot be drawn where this image's nuclei overlap."
)
_DIRECTLY_EDITABLE_NUCLEUS_OBJECT_STATUSES = frozenset({ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS})


class NucleusObjectEditor(QWidget):
    """Visible chooser plus one temporary Labels layer for object-mask edits."""

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any,
        overlay: Any,
        set_status: Callable[[str], None],
        on_saved: Callable[[int, bool], None] | None = None,
        on_selection_changed: Callable[[], None] | None = None,
        on_edit_ended: Callable[[int], None] | None = None,
        suppress_mask_events: Callable[[], AbstractContextManager[None]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._viewer = viewer
        self._state = state
        self._overlay = overlay
        # Re-deriving the projection writes the shared nucleus mask layer;
        # that write is a redraw, not an annotator edit, so it is wrapped
        # in this suppression to keep the mask-event handlers from treating
        # it as a mutation (which would invalidate relationships and
        # re-fire the parent-link bootstrap over reviewed links).
        self._suppress_mask_events = suppress_mask_events
        self._set_status = set_status
        self._on_saved = on_saved
        self._on_selection_changed = on_selection_changed
        self._on_edit_ended = on_edit_ended
        self._temporary_layer: Any | None = None
        self._editing_nucleus_object_id: int | None = None
        self._suppress_choice_signal = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        # Shown after a click on pixels two or more stored nuclei share,
        # to pick which of them the click meant. Which nucleus is selected
        # or being edited is named by the selection chip and the edit
        # header above, so the chooser carries no caption of its own.
        self._choice_combo = DockComboBox(self)
        self._choice_combo.setToolTip("Two nuclei overlap here; choose one.")
        self._choice_combo.hide()
        self._choice_combo.currentIndexChanged.connect(self._on_choice_changed)
        layout.addWidget(self._choice_combo)
        self.hide()

    @property
    def temporary_layer(self) -> Any | None:
        return self._temporary_layer

    @property
    def is_editing(self) -> bool:
        return (
            self._temporary_layer is not None
            and self._layer_still_present(self._temporary_layer)
        )

    def can_edit_active_object(self) -> bool:
        nucleus_id = getattr(self._state, "active_nucleus_object_id", None)
        if nucleus_id is None:
            return False
        nucleus_id = int(nucleus_id)
        objects = getattr(self._state, "nucleus_objects", {}) or {}
        record = objects.get(nucleus_id)
        if record is not None:
            return (
                record.review_status in _DIRECTLY_EDITABLE_NUCLEUS_OBJECT_STATUSES
                and nucleus_id in getattr(self._state, "nucleus_object_masks", {})
            )
        return self._implicit_nucleus_mask(nucleus_id) is not None

    def is_choice_visible(self) -> bool:
        return not bool(self._choice_combo.isHidden())

    def _select_nucleus_for_review(self, nucleus_id: int) -> None:
        self._state.selection.replace_selection(
            "nucleus",
            (int(nucleus_id),),
            active_instance_id=int(nucleus_id),
            active_annotate_target="nucleus",
        )

    def _replace_nucleus_review_selection(self, selected_ids: tuple[int, ...]) -> None:
        active_id = selected_ids[-1] if selected_ids else None
        self._state.selection.replace_selection(
            "nucleus",
            selected_ids,
            active_instance_id=active_id,
            active_annotate_target="nucleus",
        )

    def _clear_nucleus_review_selection(self) -> None:
        self._state.selection.clear_selection(clear_target=True)

    def choose_object_id(self, nucleus_id: int) -> None:
        nucleus_id = int(nucleus_id)
        if self.is_editing:
            self._refuse_selection_change_while_editing()
            return
        if nucleus_id not in getattr(self._state, "nucleus_objects", {}):
            self._set_status(f"Nucleus {nucleus_id} is not loaded.")
            return
        if not self._object_is_directly_selectable(nucleus_id):
            self._refuse_nonselectable_object(nucleus_id, action="selectable")
            return
        self._select_nucleus_for_review(nucleus_id)
        self._sync_projection_selected_label()
        self._choice_combo.hide()
        self.refresh_panel()
        self._overlay.refresh()
        if self._on_selection_changed is not None:
            self._on_selection_changed()
        self._set_status(f"Selected nucleus {nucleus_id}.")

    def handle_click(
        self,
        *,
        row: int,
        col: int,
        modifiers: tuple[Any, ...] = (),
    ) -> bool:
        if self.is_editing:
            self._refuse_selection_change_while_editing()
            return True
        extend_selection = _has_control_modifier(modifiers)
        hits = self.object_ids_at(row=row, col=col)
        if not hits:
            implicit_id = self._implicit_nucleus_id_at(row=row, col=col)
            if implicit_id is None:
                self._clear_nucleus_review_selection()
                self._sync_projection_selected_label()
                self._choice_combo.hide()
                self.refresh_panel()
                self._overlay.refresh()
                self._set_status("No nucleus here.")
                return True
            self._select_nucleus_id(
                implicit_id,
                extend_selection=extend_selection,
                object_backed=False,
            )
            return True
        if len(hits) == 1:
            if extend_selection:
                self._select_nucleus_id(
                    hits[0],
                    extend_selection=True,
                    object_backed=True,
                )
            else:
                self.choose_object_id(hits[0])
            return True
        self._clear_nucleus_review_selection()
        self._sync_projection_selected_label()
        self.show_object_choices(hits)
        self._overlay.refresh()
        self._set_status("Two nuclei overlap here; choose one.")
        return True

    def _select_nucleus_id(
        self,
        nucleus_id: int,
        *,
        extend_selection: bool,
        object_backed: bool,
    ) -> None:
        nucleus_id = int(nucleus_id)
        selected_ids = tuple(
            int(value)
            for value in (getattr(self._state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        if extend_selection:
            if nucleus_id in selected_ids:
                selected_ids = tuple(value for value in selected_ids if value != nucleus_id)
            else:
                selected_ids = selected_ids + (nucleus_id,)
        else:
            selected_ids = (nucleus_id,)
        self._replace_nucleus_review_selection(selected_ids)
        self._sync_projection_selected_label()
        self._choice_combo.hide()
        self.refresh_panel()
        self._overlay.refresh()
        if self._on_selection_changed is not None:
            self._on_selection_changed()
        if not selected_ids:
            self._set_status(f"Deselected nucleus {nucleus_id}.")
            return
        del object_backed
        if extend_selection and len(selected_ids) > 1:
            self._set_status(
                f"Selected {objects_phrase('nucleus', (int(v) for v in selected_ids))}."
            )
        else:
            self._set_status(f"Selected nucleus {nucleus_id}.")

    def object_ids_at(self, *, row: int, col: int) -> tuple[int, ...]:
        objects = getattr(self._state, "nucleus_objects", {}) or {}
        masks = getattr(self._state, "nucleus_object_masks", {}) or {}
        accepted_masks = {}
        for nucleus_id, mask in masks.items():
            nucleus_id = int(nucleus_id)
            record = objects.get(nucleus_id)
            if record is None or record.review_status != ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS:
                continue
            accepted_masks[nucleus_id] = mask
        return object_ids_covering_point(accepted_masks, row, col)

    def show_object_choices(self, object_ids: Iterable[int]) -> None:
        if self.is_editing:
            self._refuse_selection_change_while_editing()
            return
        ids = tuple(int(value) for value in object_ids)
        self._suppress_choice_signal = True
        try:
            self._choice_combo.clear()
            for nucleus_id in ids:
                self._choice_combo.addItem(f"Nucleus {nucleus_id}", nucleus_id)
            self._choice_combo.setCurrentIndex(-1)
        finally:
            self._suppress_choice_signal = False
        self._choice_combo.setVisible(bool(ids))
        self.show()

    def refresh_panel(self) -> None:
        if not getattr(self._state, "nucleus_objects", None):
            self._choice_combo.hide()
            self.hide()
            return
        if getattr(self._state, "active_annotate_target", None) != "nucleus":
            self.hide()
            return
        if self.is_editing:
            self._choice_combo.hide()
            self.show()
            return
        self.show()

    def begin_edit_active_object(self) -> bool:
        if self.is_editing:
            return True
        if not self.can_edit_active_object():
            nucleus_id = getattr(self._state, "active_nucleus_object_id", None)
            if nucleus_id is not None:
                try:
                    nucleus_id = int(nucleus_id)
                except (TypeError, ValueError):
                    pass
                else:
                    if not self._object_is_directly_selectable(nucleus_id):
                        self._refuse_nonselectable_object(nucleus_id, action="editable")
                        return False
            self.refresh_panel()
            self._set_status(SELECT_NUCLEUS_OBJECT_REASON)
            return False
        nucleus_id = int(self._state.active_nucleus_object_id)
        masks = getattr(self._state, "nucleus_object_masks", {}) or {}
        if nucleus_id in masks:
            mask = masks[nucleus_id].to_full_canvas()
        else:
            implicit_mask = self._implicit_nucleus_mask(nucleus_id)
            if implicit_mask is None:
                self.refresh_panel()
                self._set_status(SELECT_NUCLEUS_OBJECT_REASON)
                return False
            mask = implicit_mask
        layer = self._viewer.add_labels(
            mask.astype(np.uint8),
            name=NUCLEUS_OBJECT_EDIT_LAYER_NAME,
        )
        self._editing_nucleus_object_id = nucleus_id
        self._select_nucleus_for_review(nucleus_id)
        metadata = dict(getattr(layer, "metadata", {}) or {})
        metadata["ciliascope_layer_role"] = "nucleus-object-edit"
        metadata["ciliascope_export"] = False
        metadata["ciliascope_nucleus_object_id"] = nucleus_id
        layer.metadata = metadata
        set_selected_label(layer, 1)
        set_layer_mode(layer, "pan_zoom")
        try:
            layer.editable = True
        except Exception:
            pass
        self._temporary_layer = layer
        self._choice_combo.hide()
        self.refresh_panel()
        set_active_layer(self._viewer, layer)
        self._set_status(f"Editing nucleus {nucleus_id}.")
        return True

    def set_temporary_layer_mode(self, mode: str) -> None:
        if not self.is_editing:
            return
        layer = self._temporary_layer
        set_active_layer(self._viewer, layer)
        set_layer_mode(layer, mode)
        set_selected_label(layer, 1)

    def save(self) -> bool:
        if not self.is_editing:
            return False
        if self._editing_nucleus_object_id is None:
            self._set_status("Cannot save: the nucleus being edited is gone.")
            return False
        nucleus_id = int(self._editing_nucleus_object_id)
        layer = self._temporary_layer
        metadata_id = (getattr(layer, "metadata", {}) or {}).get("ciliascope_nucleus_object_id")
        if metadata_id is None or int(metadata_id) != nucleus_id:
            self._set_status(
                "Cannot save nucleus object edits: edit layer target does not "
                "match the active edit target."
            )
            return False
        existing_objects = getattr(self._state, "nucleus_objects", {}) or {}
        existing_masks = getattr(self._state, "nucleus_object_masks", {}) or {}
        existing_record = existing_objects.get(nucleus_id)
        existing_mask = existing_masks.get(nucleus_id)
        if existing_record is None:
            existing_mask = self._implicit_nucleus_mask(nucleus_id)
        if existing_mask is None:
            self._set_status(f"Cannot save nucleus {nucleus_id}: its outline is missing.")
            return False
        layer_data = np.asarray(layer.data)
        original = (
            existing_mask.to_full_canvas()
            if isinstance(existing_mask, BBoxMask)
            else np.asarray(existing_mask)
        )
        if layer_data.shape != original.shape:
            self._set_status(
                f"Cannot save nucleus {nucleus_id}: edit mask shape changed from "
                f"{tuple(original.shape)} to {tuple(layer_data.shape)}."
            )
            return False
        if not (np.issubdtype(layer_data.dtype, np.integer) or layer_data.dtype == np.dtype(bool)):
            self._set_status(
                f"Cannot save nucleus {nucleus_id}: edit mask layer must use an integer "
                "or bool label dtype."
            )
            return False
        if not bool(np.all((layer_data == 0) | (layer_data == 1))):
            self._set_status(
                f"Cannot save nucleus {nucleus_id}: paint it with Brush and Erase only."
            )
            return False
        mask = layer_data.astype(bool, copy=False)
        if not np.any(mask):
            self._set_status(f"Cannot save nucleus {nucleus_id}: nothing is painted.")
            return False
        component_count = count_connected_components(mask, connectivity=8)
        if component_count > 1:
            self._set_status(
                f"Cannot save nucleus {nucleus_id}: object mask has "
                f"{component_count} disconnected regions."
            )
            return False
        saved_mask = mask.astype(bool, copy=True)
        saved_hash = hash_sample_array(saved_mask)
        geometry_changed = (
            existing_record is None or saved_hash != existing_record.mask_sha256
        )
        self._state.nucleus_object_masks[nucleus_id] = BBoxMask.from_full_canvas(
            saved_mask,
            canvas_shape=tuple(int(d) for d in saved_mask.shape),
        )
        if existing_record is None:
            self._state.nucleus_objects[nucleus_id] = NucleusObject(
                nucleus_id=nucleus_id,
                mask_sha256=saved_hash,
                review_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
            )
        else:
            self._state.nucleus_objects[nucleus_id] = replace(
                existing_record,
                mask_sha256=saved_hash,
                review_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
            )
        self._select_nucleus_for_review(nucleus_id)
        self._refresh_projection()
        self._remove_temporary_layer()
        self.refresh_panel()
        self._overlay.refresh()
        self._set_status(f"Saved nucleus {nucleus_id}.")
        if self._on_saved is not None:
            self._on_saved(nucleus_id, geometry_changed)
        return True

    def cancel(self) -> None:
        if not self.is_editing:
            return
        nucleus_id = self._editing_nucleus_object_id
        self._remove_temporary_layer()
        self.refresh_panel()
        self._overlay.refresh()
        if nucleus_id is not None:
            self._set_status(f"Discarded edits to nucleus {int(nucleus_id)}.")

    def clear(self) -> None:
        self._remove_temporary_layer()
        self._editing_nucleus_object_id = None
        self._choice_combo.hide()
        self.hide()

    def clear_for_removed_layer(self, layer: Any) -> None:
        if same_layer(layer, self._temporary_layer):
            nucleus_id = self._editing_nucleus_object_id
            if self._on_edit_ended is not None and nucleus_id is not None:
                self._on_edit_ended(int(nucleus_id))
            self._temporary_layer = None
            self._editing_nucleus_object_id = None
            self.refresh_panel()

    def _refresh_projection(self) -> None:
        projection_layer = self._state.layers.nucleus_mask_layer
        if projection_layer is None:
            return
        current = np.asarray(projection_layer.data)
        # derive_nucleus_instance_projection paints each accepted object into
        # its own bbox window, so the BBoxMask is passed straight through. An
        # explicit to_full_canvas() here would allocate a full HxW array per
        # object only for the projection to crop it back to the bbox.
        accepted_masks: dict[int, BBoxMask | np.ndarray] = {
            int(nucleus_id): self._state.nucleus_object_masks[int(nucleus_id)]
            for nucleus_id, nucleus_object in self._state.nucleus_objects.items()
            if nucleus_object.review_status == ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
            and int(nucleus_id) in self._state.nucleus_object_masks
        }
        object_ids = {int(nucleus_id) for nucleus_id in self._state.nucleus_objects}
        for raw_id in np.unique(current):
            nucleus_id = int(raw_id)
            if nucleus_id <= 0 or nucleus_id in object_ids:
                continue
            accepted_masks[nucleus_id] = current == nucleus_id
        projection = derive_nucleus_instance_projection(
            accepted_masks,
            shape=tuple(current.shape[-2:]),
        )
        suppress = (
            self._suppress_mask_events()
            if self._suppress_mask_events is not None
            else nullcontext()
        )
        with suppress:
            projection_layer.data = projection.astype(current.dtype, copy=False)
        mark_nucleus_projection_layer_read_only(
            projection_layer,
            policy=NUCLEUS_OBJECT_PROJECTION_POLICY,
        )
        set_layer_mode(projection_layer, "pan_zoom")
        self._sync_projection_selected_label()

    def _sync_projection_selected_label(self) -> None:
        projection_layer = self._state.layers.nucleus_mask_layer
        if projection_layer is None:
            return
        selected_ids = tuple(
            int(value)
            for value in (getattr(self._state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        set_selected_label(projection_layer, selected_ids[-1] if selected_ids else 0)

    def _remove_temporary_layer(self) -> None:
        layer = self._temporary_layer
        nucleus_id = self._editing_nucleus_object_id
        if self._on_edit_ended is not None and nucleus_id is not None:
            self._on_edit_ended(int(nucleus_id))
        self._temporary_layer = None
        self._editing_nucleus_object_id = None
        if layer is None:
            return
        try:
            self._viewer.layers.remove(layer)
            return
        except (KeyError, ValueError):
            pass
        name = getattr(layer, "name", None)
        if name is None:
            return
        try:
            self._viewer.layers.remove(name)
        except (KeyError, ValueError):
            pass

    def _on_choice_changed(self, index: int) -> None:
        if self._suppress_choice_signal or index < 0:
            return
        nucleus_id = self._choice_combo.itemData(index)
        if nucleus_id is None:
            return
        self.choose_object_id(int(nucleus_id))

    def _object_is_directly_selectable(self, nucleus_id: int) -> bool:
        record = (getattr(self._state, "nucleus_objects", {}) or {}).get(int(nucleus_id))
        return (
            record is not None
            and record.review_status in _DIRECTLY_EDITABLE_NUCLEUS_OBJECT_STATUSES
        )

    def _implicit_nucleus_id_at(self, *, row: int, col: int) -> int | None:
        projection_layer = self._state.layers.nucleus_mask_layer
        if projection_layer is None:
            return None
        projection = np.asarray(projection_layer.data)
        if projection.ndim != 2:
            return None
        if not (0 <= row < projection.shape[0] and 0 <= col < projection.shape[1]):
            return None
        nucleus_id = int(projection[row, col])
        if nucleus_id <= 0:
            return None
        if nucleus_id in (getattr(self._state, "nucleus_objects", {}) or {}):
            return None
        return nucleus_id

    def _implicit_nucleus_mask(self, nucleus_id: int) -> np.ndarray | None:
        projection_layer = self._state.layers.nucleus_mask_layer
        if projection_layer is None:
            return None
        projection = np.asarray(projection_layer.data)
        if projection.ndim != 2:
            return None
        mask = projection == int(nucleus_id)
        if not np.any(mask):
            return None
        return mask.astype(bool, copy=True)

    def _refuse_nonselectable_object(self, nucleus_id: int, *, action: str) -> None:
        record = (getattr(self._state, "nucleus_objects", {}) or {}).get(int(nucleus_id))
        status = getattr(record, "review_status", "missing")
        self._clear_nucleus_review_selection()
        self._choice_combo.hide()
        self.refresh_panel()
        self._overlay.refresh()
        self._set_status(f"Nucleus {int(nucleus_id)} is {status} and is not {action}.")

    def _layer_still_present(self, layer: Any) -> bool:
        return layer_still_present(self._viewer, layer)

    def _refuse_selection_change_while_editing(self) -> None:
        nucleus_id = self._editing_nucleus_object_id
        if nucleus_id is None:
            self._set_status("Finish or discard the active nucleus object edit before selecting.")
            return
        self._select_nucleus_for_review(int(nucleus_id))
        self._choice_combo.hide()
        self.refresh_panel()
        self._overlay.refresh()
        self._set_status(
            f"Finish or discard edits to nucleus {int(nucleus_id)} before selecting "
            "another nucleus object."
        )


def _has_control_modifier(modifiers: tuple[Any, ...]) -> bool:
    return any(str(modifier) == "Control" for modifier in modifiers)
