"""Transient cilium trace controls for mask-pixel authoring."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from qtpy.QtCore import QSignalBlocker
from qtpy.QtWidgets import QFormLayout, QGroupBox, QLabel, QVBoxLayout, QWidget

from ciliascope.instance_edit import stroke_size_px
from ciliascope.instance_edit.cilium_trace import rasterize_cilium_trace
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockDoubleSpinBox
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    configure_dock_form,
    configure_wrapping_label,
)
from ciliascope_napari.shared.layers.layer_writes import set_layer_mode
from ciliascope_napari.shared.layers.points import (
    add_points_layer,
    set_sliced_layer_data,
)

CILIUM_TRACE_POINTS_LAYER_NAME = "CiliaSCOPE cilium trace points"
CILIUM_TRACE_PREVIEW_LAYER_NAME = "CiliaSCOPE cilium trace preview (not saved)"
_POINTS_ROLE = "cilium-trace-points"
_PREVIEW_ROLE = "cilium-trace-preview"


class CiliumTraceSection(QWidget):
    """Trace ordered cilium points into a transient mask preview."""

    def __init__(
        self,
        *,
        viewer: Any,
        state: AnnotationState,
        brush_width_um_getter: Callable[[], float],
        pixel_size_getter: Callable[[], float | None],
        session_instance_id_getter: Callable[[], int | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self.brush_width_um_getter = brush_width_um_getter
        self.pixel_size_getter = pixel_size_getter
        self.session_instance_id_getter = session_instance_id_getter
        self._points_layer: Any | None = None
        self._preview_layer: Any | None = None
        self._points_data_event: Any | None = None
        self._points_data_callback: Callable[..., None] | None = None
        # Placing a trace dot is an undoable action. The section records
        # one workspace-history entry per dot through ``on_point_recorded``
        # so Ctrl+Z removes the most recently placed dot before falling
        # through to committed edits; ``on_points_discarded`` drops those
        # entries when the dots are cleared or committed. ``_suppress_*``
        # gates the programmatic data writes (undo, clear) so they do not
        # re-record. ``_recorded_point_count`` tracks how many dots have a
        # live history entry.
        self.on_point_recorded: Callable[[], None] | None = None
        self.on_points_discarded: Callable[[], None] | None = None
        self._suppress_point_history = False
        self._recorded_point_count = 0
        self._build_ui()
        self.sync_width_to_brush(refresh=False)
        self.refresh_preview()

    @property
    def points_layer(self) -> Any | None:
        if self._points_layer is not None and self._points_layer not in self.viewer.layers:
            self._points_layer = None
        return self._points_layer

    @property
    def preview_layer(self) -> Any | None:
        if self._preview_layer is not None and self._preview_layer not in self.viewer.layers:
            self._preview_layer = None
        return self._preview_layer

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(tokens.control_gap_px)

        group = QGroupBox("Trace", self)
        allow_narrow_width(group)
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(6, 14, 6, 6)
        group_layout.setSpacing(tokens.control_gap_px)

        form = configure_dock_form(QFormLayout())
        self.width_spinbox = DockDoubleSpinBox(self)
        self.width_spinbox.setDecimals(2)
        self.width_spinbox.setSingleStep(0.05)
        self.width_spinbox.setRange(0.05, 10.0)
        self.width_px_readout = QLabel("", self)
        form.addRow("Width µm", self.width_spinbox)
        form.addRow("", self.width_px_readout)
        group_layout.addLayout(form)

        self.status_label = configure_wrapping_label(QLabel("", self))
        group_layout.addWidget(self.status_label)

        # Build every widget before connecting any signal.
        self.width_spinbox.valueChanged.connect(self._on_width_changed)

        outer.addWidget(group)

    def on_pixel_size_changed(self) -> None:
        """Re-source the trace stroke after a pixel-size change.

        Enables or disables the micron field, re-renders the pixel
        readout, and re-rasterizes any live preview so the stroke tracks
        calibration without the annotator re-entering the tool.
        """
        self._refresh_width_readout()
        if self.has_transient_input():
            self.refresh_preview()

    def sync_width_to_brush(self, *, refresh: bool = True) -> None:
        value_um = max(0.05, min(10.0, float(self.brush_width_um_getter())))
        with QSignalBlocker(self.width_spinbox):
            self.width_spinbox.setValue(value_um)
        self._refresh_width_readout()
        if refresh:
            self.refresh_preview()

    def _is_calibrated(self) -> bool:
        pixel_size = self.pixel_size_getter()
        return pixel_size is not None and float(pixel_size) > 0

    def _width_px(self) -> int:
        """Return the trace stroke width in pixels.

        With a pixel size the authored micron width is converted; without
        one the stroke falls back to the cilium pixel default so tracing
        is never blocked on calibration. The core
        ``ciliascope.instance_edit.stroke_size_px`` owns both branches.
        """
        return stroke_size_px(
            target="cilium",
            brush_size_um=float(self.width_spinbox.value()),
            pixel_size_um=self.pixel_size_getter(),
        )

    def _refresh_width_readout(self) -> None:
        px = self._width_px()
        if self._is_calibrated():
            self.width_spinbox.setEnabled(True)
            self.width_spinbox.setToolTip("")
            self.width_px_readout.setText(f"= {px} px")
            return
        # Uncalibrated: the micron field cannot be converted to pixels, so
        # the stroke paints at the cilium pixel default and the micron
        # field is disabled until a pixel size is set, rather than
        # authoring a width that has no effect on the painted stroke. The
        # field's tooltip names the step that enables it.
        self.width_spinbox.setEnabled(False)
        requirement = pixel_size_requirement()
        self.width_spinbox.setToolTip(
            f"{requirement} on Load images to set the width in µm."
        )
        self.width_px_readout.setText(f"= {px} px")

    def ensure_points_layer(self) -> Any:
        layer = self.points_layer
        if layer is not None:
            self._activate_points_layer()
            return layer

        layer = add_points_layer(
            self.viewer,
            np.empty((0, 2), dtype=float),
            size=8,
            face_color=tokens.draft_magenta,
            border_color=tokens.selector_white,
            border_width=0.8,
            name=CILIUM_TRACE_POINTS_LAYER_NAME,
        )
        layer.metadata = dict(getattr(layer, "metadata", {}) or {})
        layer.metadata["ciliascope_layer_role"] = _POINTS_ROLE
        self._points_layer = layer
        self._connect_points_events(layer)
        self._activate_points_layer()
        return layer

    def set_trace_points(self, points_yx: list[tuple[float, float]]) -> Any:
        layer = self.ensure_points_layer()
        set_sliced_layer_data(layer, np.asarray(points_yx, dtype=float).reshape(-1, 2))
        self.refresh_preview()
        return layer

    def refresh_preview(self) -> bool:
        points = self._points_array()
        mask_layer = self._cilium_mask_layer()
        if mask_layer is None:
            self._clear_preview_layer()
            self.status_label.setText("Pick Cilium to trace.")
            return False

        width_px = self._width_px()
        result = rasterize_cilium_trace(
            points_yx=points,
            image_shape=tuple(np.asarray(mask_layer.data).shape),
            width_px=float(width_px),
            current_mask=np.asarray(mask_layer.data),
            session_instance_id=self._preview_session_instance_id(mask_layer),
        )
        if not result.valid:
            self._clear_preview_layer()
            self.status_label.setText(result.message)
            self._activate_points_layer()
            return False

        self._refresh_preview_layer(result.candidate_mask)
        self.status_label.setText(result.message)
        self._activate_points_layer()
        return True

    def apply_to_session_mask(self, *, session_instance_id: int) -> bool:
        mask_layer = self._cilium_mask_layer()
        if mask_layer is None:
            self.status_label.setText("Pick Cilium to trace.")
            return False

        width_px = self._width_px()
        result = rasterize_cilium_trace(
            points_yx=self._points_array(),
            image_shape=tuple(np.asarray(mask_layer.data).shape),
            width_px=float(width_px),
            current_mask=np.asarray(mask_layer.data),
            session_instance_id=int(session_instance_id),
        )
        if not result.valid:
            self._clear_preview_layer()
            self.status_label.setText(result.message)
            self._activate_points_layer()
            return False

        data = np.asarray(mask_layer.data).copy()
        data[result.candidate_mask] = int(session_instance_id)
        mask_layer.data = data
        self.status_label.setText("Traced.")
        self.clear_transient_input(preserve_status=True)
        return True

    def has_transient_input(self) -> bool:
        points = self._points_array()
        if points.shape[0] > 0:
            return True
        return self.preview_layer is not None

    def clear_transient_input(self, *, preserve_status: bool = False) -> None:
        had_recorded_points = self._recorded_point_count > 0
        self._suppress_point_history = True
        try:
            self._clear_preview_layer()
            self._clear_points_layer()
        finally:
            self._suppress_point_history = False
        self._recorded_point_count = 0
        if had_recorded_points and self.on_points_discarded is not None:
            self.on_points_discarded()
        if not preserve_status:
            self.status_label.setText("Trace cleared.")

    def _points_array(self) -> np.ndarray:
        layer = self.points_layer
        if layer is None:
            return np.empty((0, 2), dtype=float)
        return np.asarray(layer.data, dtype=float).reshape(-1, 2)

    def _refresh_preview_layer(self, candidate_mask: np.ndarray) -> None:
        data = np.asarray(candidate_mask, dtype=np.uint8)
        layer = self.preview_layer
        if layer is None:
            layer = self.viewer.add_labels(data, name=CILIUM_TRACE_PREVIEW_LAYER_NAME)
            layer.metadata = dict(getattr(layer, "metadata", {}) or {})
            layer.metadata["ciliascope_layer_role"] = _PREVIEW_ROLE
            try:
                layer.opacity = 0.45
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
            self._preview_layer = layer
            return
        layer.data = data

    def _clear_preview_layer(self) -> None:
        layer = self.preview_layer
        if layer is None:
            return
        self._preview_layer = None
        self._clear_active_layer_reference(layer)
        if layer in self.viewer.layers:
            self.viewer.layers.remove(layer)

    def _clear_points_layer(self) -> None:
        layer = self.points_layer
        if layer is None:
            return
        self._points_layer = None
        self._disconnect_points_events(layer)
        self._clear_active_layer_reference(layer)
        if layer in self.viewer.layers:
            self.viewer.layers.remove(layer)

    def _activate_points_layer(self) -> None:
        layer = self.points_layer
        if layer is None:
            return
        self.viewer.layers.selection.active = layer
        set_layer_mode(layer, "add")

    def _connect_points_events(self, layer: Any) -> None:
        self._disconnect_points_events(layer)
        events = getattr(layer, "events", None)
        data_event = getattr(events, "data", None)
        if data_event is not None:
            self._points_data_event = data_event
            self._points_data_callback = self._on_points_data_changed
            data_event.connect(self._points_data_callback)

    def _disconnect_points_events(self, _layer: Any | None = None) -> None:
        data_event = self._points_data_event
        callback = self._points_data_callback
        self._points_data_event = None
        self._points_data_callback = None
        if data_event is None or callback is None:
            return
        try:
            data_event.disconnect(callback)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _clear_active_layer_reference(self, layer: Any) -> None:
        selection = getattr(self.viewer.layers, "selection", None)
        if getattr(selection, "active", None) is not layer:
            return
        try:
            selection.active = None
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _on_points_data_changed(self, _event: Any | None = None) -> None:
        self._reconcile_point_history()
        self.refresh_preview()

    def _reconcile_point_history(self) -> None:
        """Keep workspace-history entries in step with the placed dots.

        One entry per dot, recorded as dots are added. Programmatic
        writes (undo, clear) run under ``_suppress_point_history`` and
        only resync the count. A non-suppressed shrink (a programmatic
        re-seed to fewer points) rebuilds the entries so the count
        invariant (entries equal live dots) always holds.
        """
        new_count = self._points_array().shape[0]
        if self._suppress_point_history:
            self._recorded_point_count = new_count
            return
        delta = new_count - self._recorded_point_count
        if delta > 0:
            if self.on_point_recorded is not None:
                for _ in range(delta):
                    self.on_point_recorded()
        elif delta < 0:
            if self.on_points_discarded is not None:
                self.on_points_discarded()
            if self.on_point_recorded is not None:
                for _ in range(new_count):
                    self.on_point_recorded()
        self._recorded_point_count = new_count

    def undo_last_point(self) -> bool:
        """Remove the most recently placed trace dot.

        Returns ``False`` when there is no dot to remove so the
        workspace dispatcher can fall through to an earlier edit. The
        dispatcher has already popped this dot's history entry before
        invoking the callback, so the removal itself must not re-record.
        """
        points = self._points_array()
        remaining = points.shape[0]
        if remaining == 0:
            return False
        layer = self.points_layer
        if layer is None:
            return False
        self._suppress_point_history = True
        try:
            set_sliced_layer_data(layer, points[:-1])
        finally:
            self._suppress_point_history = False
        remaining -= 1
        if remaining == 0:
            self.status_label.setText("Removed last trace point.")
        else:
            self.status_label.setText(f"Removed trace point; {remaining} left.")
        return True

    def can_undo_point(self) -> bool:
        return self._points_array().shape[0] > 0

    def _cilium_mask_layer(self) -> Any | None:
        return self.state.layers.mask_layer

    def _preview_session_instance_id(self, mask_layer: Any) -> int:
        if self.session_instance_id_getter is not None:
            session_id = self.session_instance_id_getter()
            if session_id is not None and int(session_id) > 0:
                return int(session_id)
        return int(getattr(mask_layer, "selected_label", 1) or 1)

    def _on_width_changed(self, _value: float) -> None:
        self._refresh_width_readout()
        self.refresh_preview()
