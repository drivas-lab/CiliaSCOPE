"""Shared boundary-fit controller for handle-driven annotation tools."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, QTimer, Signal

from ciliascope.instance_edit.closed_contour import (
    BoundaryRenderStrategy,
    raise_if_self_intersects,
)
from ciliascope.errors import InputRefusal
from ciliascope.instance_edit.fill import fill_all_interior_holes_in_array
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope_napari.shared.layers.layer_helpers import connect_viewer_layer_removed
from ciliascope_napari.shared.layers.layer_writes import (
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.layers.points import (
    add_points_layer,
    set_sliced_layer_data,
)
from ciliascope.state.object_mask_snapshot import (
    restore_object_state,
    snapshot_object_state,
)
from ciliascope.state.edit_history import EditHistory, LabelDelta

_HANDLES_LAYER_NAME = "CiliaSCOPE boundary-fit points"
_CURVE_LAYER_NAME = "CiliaSCOPE boundary-fit curve preview (not saved)"
_INTERIOR_LAYER_NAME = "CiliaSCOPE boundary-fit fill preview (not saved)"


@dataclass(frozen=True)
class CurveInsert:
    """Insertion request returned by a curve hit-test."""

    point_yx: tuple[float, float]
    index: int | None = None


CurveHitTest = Callable[[np.ndarray | None, Any], CurveInsert | None]


def _no_curve_hit(_curve: np.ndarray | None, _event: Any) -> CurveInsert | None:
    return None


@dataclass(frozen=True)
class _SelectionSnapshot:
    selected_ids: tuple[int, ...]
    selected_label: int


class BoundaryFitSession(QObject):
    """Own transient layers for a handle-driven boundary edit."""

    status_changed = Signal(str)
    edit_recorded = Signal()
    boundary_applied = Signal()
    handles_changed = Signal()

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any | None = None,
        strategy: BoundaryRenderStrategy | None = None,
        curve_hit_test: CurveHitTest | None = None,
        mask_layer_getter: Callable[[], Any | None] | None = None,
        selection_overlay: Any | None = None,
        handles_layer_name: str = _HANDLES_LAYER_NAME,
        curve_layer_name: str = _CURVE_LAYER_NAME,
        interior_layer_name: str = _INTERIOR_LAYER_NAME,
        curve_shape_type: str = "polygon",
        close_curve_preview: bool = False,
        preview_interval_ms: int = 16,
        fill_holes_on_confirm: bool = False,
        cache_target_name: str | None = None,
        capture_overlap: Callable[[np.ndarray, np.ndarray, int, str], None]
        | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self.strategy = strategy
        self.curve_hit_test = curve_hit_test or _no_curve_hit
        self.mask_layer_getter = mask_layer_getter
        self.selection_overlay = selection_overlay
        self.handles_layer_name = handles_layer_name
        self.curve_layer_name = curve_layer_name
        self.interior_layer_name = interior_layer_name
        self.curve_shape_type = curve_shape_type
        self.close_curve_preview = bool(close_curve_preview)
        self.fill_holes_on_confirm = bool(fill_holes_on_confirm)
        self.cache_target_name = cache_target_name
        self._capture_overlap = capture_overlap
        self.history = EditHistory(max_ops=32)
        self._history_layer: Any | None = None
        self._selection_history: deque[_SelectionSnapshot] = deque()
        self._object_state_history: deque[
            tuple[dict[int, Any], dict[int, Any]]
        ] = deque()
        self.handles_layer: Any | None = None
        self.curve_layer: Any | None = None
        self.interior_layer: Any | None = None
        self._handles_data_emitter: Any | None = None
        self._curve_insert_callback: Any | None = None
        self._cached_curve: np.ndarray | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(max(1, int(preview_interval_ms)))
        self._preview_timer.timeout.connect(self.render_curve_preview)
        connect_viewer_layer_removed(self.viewer, self._on_layer_removed)

    def activate(self, *, mode: str = "add") -> Any:
        """Create and activate the handles layer."""
        layer = self.ensure_handles_layer()
        self.viewer.layers.selection.active = layer
        self._set_layer_mode(layer, mode)
        if self.selection_overlay is not None:
            self.selection_overlay.freeze()
        return layer

    def ensure_handles_layer(self) -> Any:
        """Return the Points layer that stores editable boundary handles."""
        if self.handles_layer is not None:
            return self.handles_layer
        self.handles_layer = add_points_layer(
            self.viewer,
            np.empty((0, 2), dtype=np.float64),
            size=7,
            face_color=tokens.bootstrap_yellow,
            border_color=tokens.marker_edge_dark,
            name=self.handles_layer_name,
        )
        self._set_layer_metadata(
            self.handles_layer,
            "boundary-fit-handles",
        )
        self._connect_handles_events()
        self._install_curve_insert_callback()
        return self.handles_layer

    def add_handle(self, point_yx: tuple[float, float]) -> None:
        """Append one handle to the Points layer."""
        layer = self.ensure_handles_layer()
        point = np.asarray(
            [[float(point_yx[0]), float(point_yx[1])]],
            dtype=np.float64,
        )
        set_sliced_layer_data(layer, np.concatenate([self.handles(), point], axis=0))

    def insert_handle(
        self,
        point_yx: tuple[float, float],
        *,
        index: int | None = None,
    ) -> None:
        """Insert one handle at ``index`` or append when no index is given."""
        layer = self.ensure_handles_layer()
        point = np.asarray(
            [[float(point_yx[0]), float(point_yx[1])]],
            dtype=np.float64,
        )
        handles = self.handles()
        if index is None:
            set_sliced_layer_data(layer, np.concatenate([handles, point], axis=0))
            return
        insert_at = max(0, min(int(index), handles.shape[0]))
        set_sliced_layer_data(
            layer,
            np.concatenate(
                [handles[:insert_at], point, handles[insert_at:]],
                axis=0,
            ),
        )

    def set_handles(self, handles: np.ndarray) -> None:
        """Replace all handles from an ``(N, 2)`` row/column array."""
        layer = self.ensure_handles_layer()
        set_sliced_layer_data(
            layer, np.asarray(handles, dtype=np.float64).reshape(-1, 2)
        )

    def remove_last_handle(self) -> bool:
        """Remove the newest handle, returning whether anything changed."""
        layer = self.ensure_handles_layer()
        handles = self.handles()
        if handles.shape[0] == 0:
            return False
        set_sliced_layer_data(layer, handles[:-1].copy())
        return True

    def handles(self) -> np.ndarray:
        """Current handle coordinates as an ``(N, 2)`` float array."""
        if self.handles_layer is None:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(self.handles_layer.data, dtype=np.float64).reshape(-1, 2)

    def clear_transient_input(self) -> None:
        """Remove all transient layers owned by this boundary edit."""
        self._preview_timer.stop()
        self._cached_curve = None
        self._remove_layer("interior_layer")
        self._remove_layer("curve_layer")
        self._remove_layer("handles_layer")
        self._thaw_selection_overlay()

    def cancel(self) -> None:
        """Cancel the active edit and retire transient layers."""
        self.clear_transient_input()

    def clear_history(self) -> None:
        self.history.clear()
        self._selection_history.clear()
        self._object_state_history.clear()
        self._history_layer = None

    def clear_history_for_layer(self, layer: object) -> None:
        if self._history_layer is layer:
            self.clear_history()

    def can_undo(self) -> bool:
        layer = self._mask_layer()
        return (
            layer is not None
            and self._history_layer is layer
            and self.history.depth() > 0
        )

    def confirm(self) -> bool:
        """Rasterize handles into the active mask as a fresh instance."""
        try:
            layer, old, rendered, new_id = self._render_confirm_candidate()
        except ValueError as err:
            self._set_status(refusal_or_failure("Drawing the outline", err))
            return False
        footprint = np.asarray(rendered) != 0
        new = old.copy()
        new[footprint] = new_id
        filled_count = 0
        if self.fill_holes_on_confirm:
            new, filled_count = fill_all_interior_holes_in_array(
                new,
                fill_label=new_id,
            )
        # A contour drawn across a neighbor pinches it in the lossy integer
        # layer, but that is same-target overlap, not a split: the neighbor
        # keeps its id and its whole footprint in its object mask, and the
        # re-derived projection rebuilds it. So the layer is not split here.
        changed = np.where(old != new)
        if changed[0].size == 0:
            self._set_status("Closed contour did not change the mask.")
            return False
        delta = LabelDelta.from_pixel_change(old, changed)
        self._prepare_history_for_layer(layer)
        if not self.history.push(delta):
            self._set_status(
                "Closed contour is too large for undo history; no mask changed."
            )
            return False
        self._selection_history.append(
            _SelectionSnapshot(
                selected_ids=tuple(getattr(self.state, "selected_ids", ()) or ()),
                selected_label=int(getattr(layer, "selected_label", 0) or 0),
            )
        )
        while len(self._selection_history) > self.history.depth():
            self._selection_history.popleft()
        layer.data = new.astype(old.dtype, copy=False)
        self._capture_object_overlap_for_commit(old, new, new_id)
        if self.state is not None:
            if self.cache_target_name in {"cilium", "nucleus"}:
                self.state.selection.select_one(self.cache_target_name, new_id)
            self._record_selected_instance_seed(new, new_id)
            if self.cache_target_name is not None:
                self.state.invalidate_label_cache(self.cache_target_name)
        set_selected_label(layer, new_id)
        self._remove_layer("interior_layer")
        self._remove_layer("curve_layer")
        self.reset_handles_for_next_boundary()
        self._thaw_selection_overlay()
        status_text = (
            f"Closed contour confirmed as nucleus {new_id} "
            f"({changed[0].size} pixels, {filled_count} hole pixels filled)."
        )
        self._set_status(status_text)
        self.edit_recorded.emit()
        self.boundary_applied.emit()
        return True

    def confirm_replacement(
        self,
        *,
        instance_id: int,
        selected_ids_after: tuple[int, ...] | None = None,
        selected_label_after: int | None = None,
    ) -> bool:
        """Rasterize handles as a replacement for an existing instance id."""
        try:
            layer, old, new, changed, filled_count = (
                self._render_replacement_candidate(instance_id=int(instance_id))
            )
        except ValueError as err:
            self._set_status(refusal_or_failure("Drawing the outline", err))
            return False
        if changed[0].size == 0:
            self._set_status("Closed contour did not change the mask.")
            return False
        delta = LabelDelta.from_pixel_change(old, changed)
        self._prepare_history_for_layer(layer)
        if not self.history.push(delta):
            self._set_status(
                "Closed contour is too large for undo history; no mask changed."
            )
            return False
        self._selection_history.append(
            _SelectionSnapshot(
                selected_ids=tuple(getattr(self.state, "selected_ids", ()) or ()),
                selected_label=int(getattr(layer, "selected_label", 0) or 0),
            )
        )
        while len(self._selection_history) > self.history.depth():
            self._selection_history.popleft()
        layer.data = new.astype(old.dtype, copy=False)
        self._capture_object_overlap_for_commit(old, new, int(instance_id))
        replacement_id = int(instance_id)
        next_selected_ids = (
            tuple(int(value) for value in selected_ids_after)
            if selected_ids_after is not None
            else (replacement_id,)
        )
        if self.state is not None:
            if self.cache_target_name in {"cilium", "nucleus"}:
                self.state.selection.replace_selection(
                    self.cache_target_name,
                    next_selected_ids,
                    active_instance_id=(
                        next_selected_ids[-1] if next_selected_ids else None
                    ),
                )
            if replacement_id in next_selected_ids:
                self._record_selected_instance_seed(new, replacement_id)
            if self.cache_target_name is not None:
                self.state.invalidate_label_cache(self.cache_target_name)
        next_selected_label = (
            replacement_id
            if selected_label_after is None
            else int(selected_label_after)
        )
        set_selected_label(layer, next_selected_label)
        self._remove_layer("interior_layer")
        self._remove_layer("curve_layer")
        self.reset_handles_for_next_boundary()
        self._thaw_selection_overlay()
        status_text = (
            f"Closed contour replaced nucleus {replacement_id} "
            f"({changed[0].size} pixels, {filled_count} hole pixels filled)."
        )
        self._set_status(status_text)
        self.edit_recorded.emit()
        self.boundary_applied.emit()
        return True

    def _capture_object_overlap_for_commit(
        self, old: np.ndarray, new: np.ndarray, active_id: int
    ) -> None:
        """Snapshot object state for undo and fold the commit's collision.

        The integer projection the boundary tools write is a lossy view; the
        per-object masks are canonical. After the layer is committed, hand the
        integer ``(pre, post, active)`` delta to the shared overlap boundary so
        a contour drawn over another same-target instance is captured as overlap
        rather than silently stealing pixels. The pre-edit object dict and
        records are snapshotted first so undo rolls back the fold alongside the
        pixels; one snapshot is pushed per commit to stay aligned with the
        selection history.
        """

        target = self.cache_target_name
        if target in {"nucleus", "cilium"} and self.state is not None:
            self._object_state_history.append(
                snapshot_object_state(self.state, target)
            )
            if self._capture_overlap is not None:
                self._capture_overlap(
                    np.asarray(old), np.asarray(new), int(active_id), target
                )
        else:
            self._object_state_history.append(({}, {}))
        while len(self._object_state_history) > self.history.depth():
            self._object_state_history.popleft()

    def undo(self) -> bool:
        layer = self._mask_layer()
        if layer is None or self._history_layer is not layer or self.history.depth() == 0:
            return False
        mask = np.asarray(layer.data)
        snapshot = (
            self._selection_history.pop()
            if self._selection_history
            else _SelectionSnapshot(selected_ids=(), selected_label=0)
        )
        object_state = (
            self._object_state_history.pop()
            if self._object_state_history
            else ({}, {})
        )
        self.history.undo(mask)
        layer.data = mask
        if self.cache_target_name in {"cilium", "nucleus"} and self.state is not None:
            restore_object_state(
                self.state,
                self.cache_target_name,
                object_state[0],
                object_state[1],
            )
        if self.state is not None:
            if self.cache_target_name in {"cilium", "nucleus"}:
                self.state.selection.replace_selection(
                    self.cache_target_name,
                    snapshot.selected_ids,
                    active_instance_id=(
                        snapshot.selected_ids[-1] if snapshot.selected_ids else None
                    ),
                )
            if self.cache_target_name is not None:
                self.state.invalidate_label_cache(self.cache_target_name)
        set_selected_label(
            layer,
            int(snapshot.selected_label) if snapshot.selected_ids else 0,
        )
        self._set_status("Closed contour undone.")
        self.boundary_applied.emit()
        return True

    def reset_handles_for_next_boundary(self) -> None:
        """Keep the tool active with an empty handles layer."""
        self._preview_timer.stop()
        self._cached_curve = None
        layer = self.ensure_handles_layer()
        set_sliced_layer_data(layer, np.empty((0, 2), dtype=np.float64))
        self.viewer.layers.selection.active = layer
        self._set_layer_mode(layer, "add")

    def render_interior_preview(self) -> bool:
        """Render an explicit fill preview for the current handles."""
        layer = self._mask_layer()
        if layer is None:
            self._set_status("Create the nucleus mask before closed contour.")
            return False
        try:
            _layer, _old, preview, _new_id = self._render_confirm_candidate()
        except ValueError as err:
            self.clear_interior_preview()
            self._set_status(refusal_or_failure("Previewing the outline", err))
            return False
        if self.interior_layer is None:
            self.interior_layer = self.viewer.add_labels(
                preview,
                name=self.interior_layer_name,
            )
            try:
                self.interior_layer.opacity = 0.45
            except (AttributeError, RuntimeError, ValueError):
                pass
            self._set_layer_metadata(
                self.interior_layer,
                "boundary-fit-interior",
            )
            return True
        self.interior_layer.data = preview
        return True

    def render_replacement_preview(self, *, instance_id: int) -> bool:
        """Render an explicit fill preview for a replacement contour."""
        layer = self._mask_layer()
        if layer is None:
            self._set_status("Create the nucleus mask before closed contour.")
            return False
        try:
            preview = self._render_replacement_preview(
                instance_id=int(instance_id)
            )
        except ValueError as err:
            self.clear_interior_preview()
            self._set_status(refusal_or_failure("Previewing the outline", err))
            return False
        if self.interior_layer is None:
            self.interior_layer = self.viewer.add_labels(
                preview,
                name=self.interior_layer_name,
            )
            try:
                self.interior_layer.opacity = 0.45
            except (AttributeError, RuntimeError, ValueError):
                pass
            self._set_layer_metadata(
                self.interior_layer,
                "boundary-fit-interior",
            )
            return True
        self.interior_layer.data = preview
        return True

    def clear_interior_preview(self) -> None:
        self._remove_layer("interior_layer")

    def clear_curve_preview(self) -> None:
        self._preview_timer.stop()
        self._cached_curve = None
        self._remove_layer("curve_layer")

    def thaw_selection_overlay(self) -> None:
        self._thaw_selection_overlay()

    def confirm_validation_error(self) -> str | None:
        """Return the current confirm-time validation error without committing."""
        try:
            self._render_confirm_candidate()
        except ValueError as err:
            return refusal_or_failure("Drawing the outline", err)
        return None

    def replacement_validation_error(self, *, instance_id: int) -> str | None:
        """Return the replacement validation error without committing."""
        try:
            self._render_replacement_candidate(instance_id=int(instance_id))
        except ValueError as err:
            return refusal_or_failure("Drawing the outline", err)
        return None

    def render_curve_preview(self) -> None:
        """Fit handles and update the edge-only curve preview layer."""
        if self.strategy is None:
            return
        handles = self.handles()
        if handles.shape[0] < self.strategy.min_handles():
            self._cached_curve = None
            self._remove_layer("curve_layer")
            return
        try:
            curve = np.asarray(self.strategy.fit_curve(handles), dtype=np.float64)
        except ValueError as err:
            self._cached_curve = None
            self._remove_layer("curve_layer")
            self._set_status(refusal_or_failure("Fitting the outline", err))
            return
        curve = curve.reshape(-1, 2)
        mask_layer = self._mask_layer()
        if mask_layer is not None:
            shape = getattr(getattr(mask_layer, "data", None), "shape", None)
            if shape is not None and len(shape) >= 2:
                rows, cols = int(shape[0]), int(shape[1])
                clipped = curve.copy()
                clipped[:, 0] = np.clip(clipped[:, 0], 0.0, max(0.0, rows - 1))
                clipped[:, 1] = np.clip(clipped[:, 1], 0.0, max(0.0, cols - 1))
                # Deduplicate consecutive identical points so a clipped
                # arc collapsed onto the canvas edge does not produce
                # degenerate edges that crash vispy triangulation when
                # rendered as a closed polygon. Compares row/col pairs
                # exactly because the clip itself produces exact equality.
                if clipped.shape[0] > 1:
                    diffs = np.any(np.diff(clipped, axis=0) != 0, axis=1)
                    keep = np.concatenate(([True], diffs))
                    clipped = clipped[keep]
                if clipped.shape[0] >= 3:
                    curve = clipped
        if (
            self.close_curve_preview
            and curve.shape[0] >= 2
            and not np.array_equal(curve[0], curve[-1])
        ):
            curve = np.concatenate([curve, curve[:1]], axis=0)
        self._cached_curve = curve
        if self.curve_layer is None:
            self.curve_layer = self.viewer.add_shapes(
                [curve],
                shape_type=self.curve_shape_type,
                edge_width=2,
                edge_color=tokens.as_napari_color(tokens.fitting_preview_lime),
                face_color=tokens.as_napari_color(tokens.transparent),
                name=self.curve_layer_name,
            )
            self._set_layer_metadata(self.curve_layer, "boundary-fit-curve")
            return
        self.curve_layer.data = [curve]
        try:
            self.curve_layer.shape_type = self.curve_shape_type
        except (AttributeError, RuntimeError, ValueError):
            pass

    def _fit_simple_confirm_curve(self) -> np.ndarray:
        handles = self._confirm_handles()
        curve = np.asarray(self.strategy.fit_curve(handles), dtype=np.float64)
        curve = curve.reshape(-1, 2)
        raise_if_self_intersects(curve)
        return curve

    def _render_confirm_candidate(
        self, *, instance_id: int | None = None
    ) -> tuple[Any, np.ndarray, np.ndarray, int]:
        layer = self._mask_layer()
        if layer is None:
            raise InputRefusal("Create the nucleus mask before closed contour.")
        if self.strategy is None:
            raise InputRefusal("Closed contour has no boundary renderer.")
        old = np.asarray(layer.data)
        new_id = (
            self._next_instance_id(layer)
            if instance_id is None
            else int(instance_id)
        )
        curve = self._fit_simple_confirm_curve()
        rendered = self.strategy.rasterize(
            curve,
            original_handles=self._confirm_handles(),
            image_shape=tuple(int(value) for value in old.shape),
            instance_id=new_id,
            clear_existing_pixels_for_id=None,
        )
        footprint = np.asarray(rendered) != 0
        if not np.any(footprint):
            raise InputRefusal("Closed contour did not change the mask.")
        return layer, old, rendered, new_id

    def _render_replacement_candidate(
        self, *, instance_id: int
    ) -> tuple[
        Any,
        np.ndarray,
        np.ndarray,
        tuple[np.ndarray, ...],
        int,
    ]:
        layer = self._mask_layer()
        if layer is None:
            raise InputRefusal("Create the nucleus mask before closed contour.")
        if self.strategy is None:
            raise InputRefusal("Closed contour has no boundary renderer.")
        replacement_id = int(instance_id)
        if replacement_id <= 0:
            raise InputRefusal("Closed contour replacement needs a positive label id.")
        old = np.asarray(layer.data)
        rendered = self._render_replacement_preview(instance_id=replacement_id)
        footprint = np.asarray(rendered) != 0
        cleared = old.copy()
        cleared[cleared == replacement_id] = 0
        new = cleared.copy()
        new[footprint] = replacement_id
        filled_count = 0
        if self.fill_holes_on_confirm:
            new, filled_count = fill_all_interior_holes_in_array(
                new,
                fill_label=replacement_id,
            )
        # A replacement contour that pinches a neighbor is same-target overlap,
        # not a split: the neighbor keeps its id and whole object mask, and the
        # re-derived projection rebuilds it. So the layer is not split here.
        changed = np.where(old != new)
        if changed[0].size == 0:
            raise InputRefusal("Closed contour did not change the mask.")
        return layer, old, new, changed, filled_count

    def _render_replacement_preview(self, *, instance_id: int) -> np.ndarray:
        layer = self._mask_layer()
        if layer is None:
            raise InputRefusal("Create the nucleus mask before closed contour.")
        if self.strategy is None:
            raise InputRefusal("Closed contour has no boundary renderer.")
        replacement_id = int(instance_id)
        old = np.asarray(layer.data)
        curve = self._fit_simple_confirm_curve()
        rendered = self.strategy.rasterize(
            curve,
            original_handles=self._confirm_handles(),
            image_shape=tuple(int(value) for value in old.shape),
            instance_id=replacement_id,
            clear_existing_pixels_for_id=replacement_id,
        )
        footprint = np.asarray(rendered) != 0
        if not np.any(footprint):
            raise InputRefusal("Closed contour did not change the mask.")
        return rendered

    def _confirm_handles(self) -> np.ndarray:
        if self.strategy is None:
            raise InputRefusal("Closed contour has no boundary renderer.")
        handles = self.handles()
        min_handles = self.strategy.min_handles()
        if handles.shape[0] < min_handles:
            raise InputRefusal(
                f"Closed contour needs at least {min_handles} points."
            )
        return handles

    def _mask_layer(self) -> Any | None:
        if self.mask_layer_getter is not None:
            return self.mask_layer_getter()
        return None

    @staticmethod
    def _next_instance_id(layer: Any) -> int:
        return int(np.asarray(layer.data).max()) + 1

    def _prepare_history_for_layer(self, layer: object) -> None:
        if self._history_layer is layer:
            return
        self.clear_history()
        self._history_layer = layer

    def _record_selected_instance_seed(
        self, mask: np.ndarray, instance_id: int
    ) -> None:
        if self.state is None or self.cache_target_name not in {"cilium", "nucleus"}:
            return
        rows, cols = np.nonzero(np.asarray(mask) == int(instance_id))
        if rows.size == 0:
            self.state.selection.clear_seeds_for_ids(
                self.cache_target_name, (int(instance_id),)
            )
            return
        self.state.selection.record_seed(
            self.cache_target_name,
            int(instance_id),
            int(rows[0]),
            int(cols[0]),
        )

    def _set_status(self, message: str) -> None:
        self.status_changed.emit(message)

    def _remove_layer(self, attr: str) -> None:
        layer = getattr(self, attr)
        if layer is None:
            return
        if attr == "handles_layer":
            self._disconnect_handles_events()
        try:
            self.viewer.layers.remove(layer)
        except (ValueError, KeyError):
            pass
        setattr(self, attr, None)

    def _on_layer_removed(self, event: Any) -> None:
        removed = getattr(event, "value", None)
        if removed is self.handles_layer:
            self._disconnect_handles_events()
            self.handles_layer = None
            self.clear_curve_preview()
            self.clear_interior_preview()
        if removed is self.curve_layer:
            self.curve_layer = None
            self._cached_curve = None
        if removed is self.interior_layer:
            self.interior_layer = None

    def _connect_handles_events(self) -> None:
        self._disconnect_handles_events()
        events = getattr(self.handles_layer, "events", None)
        emitter = getattr(events, "data", None) if events is not None else None
        if emitter is None:
            return
        try:
            emitter.connect(self._on_handles_changed)
        except (AttributeError, RuntimeError, ValueError):
            return
        self._handles_data_emitter = emitter

    def _disconnect_handles_events(self) -> None:
        if self._handles_data_emitter is None:
            return
        try:
            self._handles_data_emitter.disconnect(self._on_handles_changed)
        except (AttributeError, RuntimeError, ValueError):
            pass
        self._handles_data_emitter = None

    def _on_handles_changed(self, *_args: Any) -> None:
        self._cached_curve = None
        self.handles_changed.emit()
        if self.strategy is None:
            return
        self._preview_timer.stop()
        self._preview_timer.start()

    def _install_curve_insert_callback(self) -> None:
        layer = self.handles_layer
        callbacks = getattr(layer, "mouse_drag_callbacks", None)
        if layer is None or callbacks is None:
            return
        if self._curve_insert_callback is None:
            self._curve_insert_callback = self._make_curve_insert_callback()
        if self._curve_insert_callback in callbacks:
            return
        try:
            callbacks.append(self._curve_insert_callback)
        except (AttributeError, RuntimeError, ValueError):
            pass

    def _make_curve_insert_callback(self):
        from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only

        def _callback(_layer: Any, event: Any):
            insert = self.curve_hit_test(self._cached_curve, event)
            if insert is None:
                return None
            self.insert_handle(insert.point_yx, index=insert.index)
            return True

        wrapped = left_click_only(_callback)
        setattr(wrapped, "_ciliascope_curve_insert", True)
        return wrapped

    def _thaw_selection_overlay(self) -> None:
        if self.selection_overlay is None:
            return
        self.selection_overlay.thaw_and_refresh()

    @staticmethod
    def _set_layer_mode(layer: Any, mode: str) -> None:
        set_layer_mode(layer, mode)

    @staticmethod
    def _set_layer_metadata(layer: Any, role: str) -> None:
        try:
            layer.metadata["ciliascope_layer_role"] = role
        except (AttributeError, RuntimeError, ValueError):
            pass
