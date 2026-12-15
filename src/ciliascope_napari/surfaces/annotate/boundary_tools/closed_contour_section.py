"""Closed-contour nucleus creation controls."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from qtpy.QtCore import QSignalBlocker, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope.instance_edit.closed_contour import ClosedContourStrategy
from ciliascope_napari.shared.editing_tools.boundary_fit import BoundaryFitSession
from ciliascope_napari.shared.layers.layer_helpers import connect_viewer_layer_removed
from ciliascope_napari.shared.layers.layer_writes import (
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.surfaces.annotate.boundary_tools.fit_tooltips import (
    NO_STORED_FIT_POINTS_TOOLTIP,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.instance_edit import order_boundary_handles_convex
from ciliascope.instance_edit.fill import fill_all_interior_holes_in_array
from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE

_VERTICES_LAYER_NAME = "Fit points (temporary)"
_CURVE_LAYER_NAME = "Fitted outline (not saved)"
_PREVIEW_LAYER_NAME = "Fitted outline fill (not saved)"
_MIN_VERTICES = 4


class ClosedContourSection(QWidget):
    """Qt controls for adding a fitted closed nucleus contour."""

    contour_applied = Signal()
    edit_recorded = Signal()

    def __init__(
        self,
        *,
        viewer: Any,
        state: AnnotationState,
        selection_overlay: Any | None = None,
        capture_overlap: Callable[[Any, Any, int, str], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self.session = BoundaryFitSession(
            viewer=viewer,
            state=state,
            strategy=ClosedContourStrategy(),
            mask_layer_getter=self._nucleus_layer,
            selection_overlay=selection_overlay,
            handles_layer_name=_VERTICES_LAYER_NAME,
            curve_layer_name=_CURVE_LAYER_NAME,
            interior_layer_name=_PREVIEW_LAYER_NAME,
            curve_shape_type="path",
            close_curve_preview=True,
            fill_holes_on_confirm=True,
            cache_target_name="nucleus",
            capture_overlap=capture_overlap,
        )
        self.history = self.session.history
        self._preview_stale = False
        self._requested_vertices_mode = "add"
        self._replacement_instance_id: int | None = None
        self._replacement_selected_ids_after: tuple[int, ...] | None = None
        self._replacement_selected_label_after: int | None = None
        self._replacement_layer_getter: Callable[[], Any | None] | None = None
        self.session.status_changed.connect(self._set_status)
        self.session.edit_recorded.connect(self.edit_recorded.emit)
        self.session.boundary_applied.connect(self.contour_applied.emit)
        self.session.handles_changed.connect(self._on_handles_changed)
        self._build_ui()
        connect_viewer_layer_removed(self.viewer, self._on_layer_removed)
        self.refresh_controls()

    @property
    def vertices_layer(self):
        return self.session.handles_layer

    @property
    def preview_layer(self):
        return self.session.interior_layer

    @property
    def active_layer_mode(self) -> str:
        return self._requested_vertices_mode

    def _build_ui(self) -> None:
        group = QGroupBox("Fit points", self)
        layout = QVBoxLayout(group)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(2)
        self.place_vertices_button = set_button_role(QPushButton("Place points", self), "primary")
        self.place_vertices_button.setCheckable(True)
        self.place_vertices_button.setToolTip(
            "Clicks place new points around the nucleus boundary."
        )
        self.place_vertices_button.clicked.connect(
            lambda _checked=False: self._set_requested_mode("add")
        )
        self.drag_vertices_button = set_button_role(QPushButton("Drag points", self), "secondary")
        self.drag_vertices_button.setCheckable(True)
        self.drag_vertices_button.setToolTip(
            "Clicks and drags reposition existing boundary points."
        )
        self.drag_vertices_button.clicked.connect(
            lambda _checked=False: self._set_requested_mode("select")
        )
        for button in (self.place_vertices_button, self.drag_vertices_button):
            allow_narrow_width(button)
            mode_row.addWidget(button)

        self.show_fill_preview_checkbox = QCheckBox("Show fill preview", self)
        self.show_fill_preview_checkbox.setToolTip(
            "Show the filled outline."
        )
        self.show_fill_preview_checkbox.toggled.connect(self._on_fill_preview_toggled)
        self.preview_button = self.show_fill_preview_checkbox

        # Preview and confirm sort the handles themselves, so this button has
        # nothing to add and stays hidden. It remains constructed because
        # refresh_controls and the layout tests address it by name.
        self.sort_handles_button = set_button_role(QPushButton("Sort points", self), "secondary")
        self.sort_handles_button.clicked.connect(self.sort_handles)
        self.sort_handles_button.setVisible(False)

        self.confirm_button = set_button_role(QPushButton("Confirm", self), "primary")
        self.confirm_button.clicked.connect(self.confirm_contour)
        self.confirm_button.hide()

        for widget in (
            self.show_fill_preview_checkbox,
            self.sort_handles_button,
            self.confirm_button,
        ):
            allow_narrow_width(widget)
        layout.addLayout(mode_row)
        for widget in (
            self.show_fill_preview_checkbox,
            self.sort_handles_button,
            self.confirm_button,
        ):
            layout.addWidget(widget)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        allow_narrow_width(self.status_label)
        layout.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(group)
        self._set_mode_ui("add")

    def refresh_controls(self, *, preserve_status: bool = False) -> None:
        has_mask = self._has_nucleus_mask()
        handle_count = int(self._vertices().shape[0])
        enough_handles = handle_count >= _MIN_VERTICES
        validation_error = self._confirm_validation_error() if has_mask and enough_handles else None
        self.place_vertices_button.setEnabled(has_mask)
        can_drag_current_points = self.vertices_layer is not None and handle_count >= _MIN_VERTICES
        has_stored_fit_points = self._stored_vertices_for_replacement() is not None
        can_drag_points = has_mask and (
            self._replacement_instance_id is None
            or can_drag_current_points
            or has_stored_fit_points
        )
        self.drag_vertices_button.setEnabled(can_drag_points)
        if (
            has_mask
            and self._replacement_instance_id is not None
            and not can_drag_current_points
            and not has_stored_fit_points
        ):
            self.drag_vertices_button.setToolTip(NO_STORED_FIT_POINTS_TOOLTIP)
        else:
            self.drag_vertices_button.setToolTip(
                "Clicks and drags reposition existing boundary points."
            )
        self.show_fill_preview_checkbox.setEnabled(
            has_mask and enough_handles and validation_error is None
        )
        self.sort_handles_button.setEnabled(has_mask and handle_count >= 3)
        self.confirm_button.setEnabled(has_mask and enough_handles and validation_error is None)
        if preserve_status:
            return
        if not has_mask:
            self.status_label.setText("Pick Nucleus to fit points.")
        elif self.vertices_layer is None:
            # Nothing placed yet; the Fit points tile's tooltip says what to do.
            self.status_label.setText("")
        elif not enough_handles:
            remaining = _MIN_VERTICES - handle_count
            placed = "1 point" if handle_count == 1 else f"{handle_count} points"
            self.status_label.setText(f"{placed}. Place {remaining} more.")
        elif validation_error is not None:
            self.status_label.setText(validation_error)
        elif self._preview_stale:
            self.status_label.setText("The outline is out of date.")
        else:
            self.status_label.setText("Outline ready.")

    def activate_vertices_layer(self) -> None:
        self.session.activate(mode=self.active_layer_mode)
        self.refresh_controls()

    def add_vertex(self, point_yx: tuple[float, float]) -> None:
        self.session.add_handle(point_yx)
        self.refresh_controls()

    def set_handles(self, handles: np.ndarray) -> None:
        self.session.set_handles(handles)
        self.refresh_controls()

    def set_replacement_instance(
        self,
        instance_id: int | None,
        *,
        selected_ids_after: tuple[int, ...] | None = None,
        selected_label_after: int | None = None,
        layer_getter: Callable[[], Any | None] | None = None,
    ) -> None:
        self._replacement_instance_id = None if instance_id is None else int(instance_id)
        self._replacement_selected_ids_after = (
            None
            if selected_ids_after is None
            else tuple(int(value) for value in selected_ids_after)
        )
        self._replacement_selected_label_after = (
            None if selected_label_after is None else int(selected_label_after)
        )
        self._replacement_layer_getter = layer_getter
        self.refresh_controls()

    def update_preview(self) -> bool:
        if self._replacement_instance_id is None:
            rendered = self.session.render_interior_preview()
        else:
            rendered = self.session.render_replacement_preview(
                instance_id=self._replacement_instance_id
            )
        if rendered:
            self._preview_stale = False
            self.status_label.setText("Outline updated.")
            self.refresh_controls(preserve_status=True)
            return True
        self._set_fill_preview_checked(False)
        self.refresh_controls(preserve_status=True)
        return False

    def confirm_contour(self) -> None:
        vertices = self._vertices()
        if self._replacement_instance_id is None:
            confirmed = self.session.confirm()
        else:
            confirmed = self.session.confirm_replacement(
                instance_id=self._replacement_instance_id,
                selected_ids_after=self._replacement_selected_ids_after,
                selected_label_after=self._replacement_selected_label_after,
            )
        if confirmed:
            selected_ids = tuple(getattr(self.state, "selected_ids", ()) or ())
            if len(selected_ids) == 1:
                self._store_fit_points(int(selected_ids[0]), vertices)
            self._preview_stale = False
            self._set_mode_ui("add")
            self._set_fill_preview_checked(False)
            self.refresh_controls(preserve_status=True)
            return
        self.refresh_controls(preserve_status=True)

    def apply_to_session_mask(self, *, session_instance_id: int | None = None) -> bool:
        """Render the current points into the active edit-session mask.

        The outer edit session owns history and relationship refresh.
        This method only writes the candidate pixels into the active
        mask so the footer Save can commit them as one bounded edit.
        """
        vertices = self._vertices()
        if self._replacement_instance_id is None:
            try:
                layer, old, rendered, new_id = self.session._render_confirm_candidate(
                    instance_id=session_instance_id
                )
            except ValueError as err:
                self.status_label.setText(refusal_or_failure("Drawing the outline", err))
                self.refresh_controls(preserve_status=True)
                return False
            footprint = np.asarray(rendered) != 0
            new = old.copy()
            new[new == int(new_id)] = 0
            new[footprint] = new_id
            if self.session.fill_holes_on_confirm:
                new, _filled_count = fill_all_interior_holes_in_array(
                    new,
                    fill_label=new_id,
                )
            # A contour drawn across a neighbor pinches it in the lossy integer
            # layer, but that is same-target overlap, not a split: the parent
            # edit-session save folds the collision into the object masks and
            # the re-derived projection rebuilds the neighbor whole, so the
            # layer is not split here.
            selected_ids = (int(new_id),)
            selected_label = int(new_id)
        else:
            replacement_id = int(self._replacement_instance_id)
            try:
                layer, _old, new, _changed, _filled_count = (
                    self.session._render_replacement_candidate(instance_id=replacement_id)
                )
            except ValueError as err:
                self.status_label.setText(refusal_or_failure("Drawing the outline", err))
                self.refresh_controls(preserve_status=True)
                return False
            selected_ids = (
                tuple(int(value) for value in self._replacement_selected_ids_after)
                if self._replacement_selected_ids_after is not None
                else (replacement_id,)
            )
            selected_label = (
                replacement_id
                if self._replacement_selected_label_after is None
                else int(self._replacement_selected_label_after)
            )
        layer.data = new.astype(np.asarray(layer.data).dtype, copy=False)
        if self.state is not None:
            target = self.state.selection.active_annotate_target
            if target in {"cilium", "nucleus"}:
                self.state.selection.replace_selection(
                    target,
                    selected_ids,
                    active_instance_id=selected_ids[-1] if selected_ids else None,
                )
            if selected_ids:
                self.session._record_selected_instance_seed(new, int(selected_ids[0]))
                if len(selected_ids) == 1:
                    self._store_fit_points(int(selected_ids[0]), vertices)
            self.state.invalidate_label_cache("nucleus")
        set_selected_label(layer, selected_label)
        self.session.clear_interior_preview()
        self.session.clear_curve_preview()
        self.session.clear_transient_input()
        self._clear_replacement_mode()
        self._preview_stale = False
        self._set_fill_preview_checked(False)
        self._set_mode_ui("add")
        self.status_label.setText("Outline ready to save.")
        self.refresh_controls(preserve_status=True)
        return True

    def cancel(self) -> None:
        self.session.clear_interior_preview()
        self.session.clear_curve_preview()
        self._set_fill_preview_checked(False)
        if self.vertices_layer is not None:
            self.session.reset_handles_for_next_boundary()
        self.session.thaw_selection_overlay()
        self._preview_stale = False
        self._set_mode_ui("add")
        self.status_label.setText("Fit points cancelled.")
        self.refresh_controls(preserve_status=True)

    def clear_transient_input(self) -> None:
        self.session.clear_transient_input()
        self._clear_replacement_mode()
        self._set_fill_preview_checked(False)
        self._preview_stale = False
        self._set_mode_ui("add")
        self.refresh_controls()

    def clear_history(self) -> None:
        self.session.clear_history()

    def clear_history_for_layer(self, layer: object) -> None:
        self.session.clear_history_for_layer(layer)

    def undo(self) -> bool:
        if not self.session.undo():
            self.refresh_controls()
            return False
        self.refresh_controls(preserve_status=True)
        return True

    def can_undo(self) -> bool:
        return self.session.can_undo()

    def sort_handles(self) -> None:
        handles = self._vertices()
        if handles.shape[0] < 3:
            self.refresh_controls()
            return
        preview_requested = self.show_fill_preview_checkbox.isChecked()
        self.session.set_handles(order_boundary_handles_convex(handles))
        if preview_requested:
            if not self.update_preview():
                return
            if self.preview_layer is not None:
                self._set_fill_preview_checked(True)
        self.status_label.setText("Points sorted.")
        self.refresh_controls(preserve_status=True)

    def on_sample_loaded(self) -> None:
        self.clear_history()
        self.clear_transient_input()
        self.refresh_controls()

    def on_package_loaded(self) -> None:
        self.clear_history()
        self.clear_transient_input()
        self.refresh_controls()

    def on_schema_selected(self) -> None:
        self.clear_transient_input()
        self.refresh_controls()

    def on_run_applied(self) -> None:
        self.clear_transient_input()
        self.refresh_controls()

    def _vertices(self) -> np.ndarray:
        return self.session.handles()

    def _nucleus_layer(self):
        if self._replacement_instance_id is not None and self._replacement_layer_getter is not None:
            layer = self._replacement_layer_getter()
            if layer is not None:
                return layer
        if self.state.layers.nucleus_mask_layer is not None:
            return self.state.layers.nucleus_mask_layer
        schema_id = self.state.schema.schema_id if self.state.schema is not None else None
        if schema_id == NUCLEUS_INSTANCE.schema_id:
            return self.state.layers.mask_layer
        return None

    def _has_nucleus_mask(self) -> bool:
        return self._nucleus_layer() is not None

    def _confirm_validation_error(self) -> str | None:
        if self._replacement_instance_id is None:
            return self.session.confirm_validation_error()
        return self.session.replacement_validation_error(instance_id=self._replacement_instance_id)

    def _clear_replacement_mode(self) -> None:
        self._replacement_instance_id = None
        self._replacement_selected_ids_after = None
        self._replacement_selected_label_after = None
        self._replacement_layer_getter = None

    def request_drag_points_mode(self) -> None:
        """Switch the section into Drag-points (select) sub-mode.

        Used by the annotate-workflow coordinator when the Fit points tool
        is activated on a selected nucleus that already has stored boundary
        vertices, so the annotator refines the existing contour by dragging
        those points rather than starting a fresh one.
        """
        self._set_requested_mode("select")

    def _set_requested_mode(self, mode: str) -> None:
        if mode not in {"add", "select"}:
            mode = "add"
        if mode == "select":
            self._preload_stored_vertices_if_available()
        if self.vertices_layer is None:
            self._set_mode_ui("add")
            self.session.activate(mode="add")
            self.refresh_controls()
            return
        self._set_mode_ui(mode)
        set_layer_mode(self.vertices_layer, mode)
        self.viewer.layers.selection.active = self.vertices_layer
        self.refresh_controls()

    def _preload_stored_vertices_if_available(self) -> bool:
        stored_vertices = self._stored_vertices_for_replacement()
        if stored_vertices is None:
            return False
        if self.vertices_layer is not None and self._vertices().shape[0] > 0:
            return False
        self.session.set_handles(stored_vertices)
        return True

    def _stored_vertices_for_replacement(self) -> np.ndarray | None:
        if self._replacement_instance_id is None:
            return None
        raw_points = self.state.nucleus_fit_points_by_id.get(int(self._replacement_instance_id))
        if raw_points is None:
            return None
        points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] < _MIN_VERTICES:
            return None
        return points

    def _store_fit_points(self, instance_id: int, vertices: np.ndarray) -> None:
        points = tuple(
            (float(row), float(col))
            for row, col in np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
        )
        if len(points) >= _MIN_VERTICES:
            self.state.nucleus_fit_points_by_id[int(instance_id)] = points

    def _on_fill_preview_toggled(self, checked: bool) -> None:
        if checked:
            self.update_preview()
            return
        self.session.clear_interior_preview()
        self.refresh_controls()

    def _on_handles_changed(self) -> None:
        if self.preview_layer is not None:
            self.session.clear_interior_preview()
            self._set_fill_preview_checked(False)
            self._preview_stale = True
            self.status_label.setText("The outline is out of date.")
            self.refresh_controls(preserve_status=True)
            return
        self.refresh_controls()

    def _set_mode_ui(self, mode: str) -> None:
        self._requested_vertices_mode = mode
        checked = mode == "select"
        with QSignalBlocker(self.place_vertices_button):
            self.place_vertices_button.setChecked(not checked)
        with QSignalBlocker(self.drag_vertices_button):
            self.drag_vertices_button.setChecked(checked)

    def _set_fill_preview_checked(self, checked: bool) -> None:
        with QSignalBlocker(self.show_fill_preview_checkbox):
            self.show_fill_preview_checkbox.setChecked(checked)

    def _on_layer_removed(self, event) -> None:
        removed = getattr(event, "value", None)
        preview_was_removed = removed is self.preview_layer or self.preview_layer is None
        if preview_was_removed and self.show_fill_preview_checkbox.isChecked():
            self._set_fill_preview_checked(False)
        self.refresh_controls()

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)
