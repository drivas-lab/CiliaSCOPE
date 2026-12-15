"""Derived overlay for object-backed nucleus annotations."""

from __future__ import annotations

from typing import Any

import numpy as np

from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.layer_identity import layer_still_present
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import nucleus_target_spec
from ciliascope_napari.shared.overlays.overlap_region_overlay import mask_contours

NUCLEUS_OBJECT_OVERLAY_NAME = "CiliaSCOPE nucleus objects (not saved)"
NUCLEUS_OVERLAP_REGION_LAYER_NAME = "CiliaSCOPE overlap regions (not saved)"

_STATUS_EDGE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "accepted": tokens.selected_nucleus,
    "ambiguous": tokens.ambiguous_grey,
    "excluded": tokens.not_visible_grey,
}
_OVERLAP_EDGE_COLOR = tokens.draft_magenta
_OVERLAP_FACE_COLOR = tokens.nucleus_overlap_shared_fill
_ACTIVE_EDGE_COLOR = tokens.selector_white
_FACE_COLOR = tokens.transparent


class NucleusObjectOverlayManager:
    """Maintain derived Shapes layers for object-backed nucleus masks."""

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any,
        controller: ViewerLayerController | None = None,
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._controller = controller
        self._layer: Any | None = None
        self._overlap_layer: Any | None = None
        self._overlap_controller = ObjectOverlapController(nucleus_target_spec())
        self._after_refresh: Any | None = None

    def _add_shapes_layer(self, data: Any, *, name: str, reason: str, **kwargs: Any) -> Any:
        """Create the overlay through the layer controller when one is wired.

        Routing the creation through ``ViewerLayerController`` brings these
        Shapes overlays under its transient-overlay reconciliation: if the
        cached reference was nulled by a ``removed`` event while the layer is
        still live, the controller re-adopts that layer instead of stacking a
        duplicate. With no controller (the offscreen overlay-only tests) it
        falls back to a direct viewer add.
        """
        if self._controller is not None:
            return self._controller.add_shapes_layer(
                data,
                name=name,
                transaction=LayerTransaction.TRANSIENT_OVERLAY,
                reason=reason,
                **kwargs,
            )
        return self._viewer.add_shapes(data, name=name, **kwargs)

    @property
    def layer(self) -> Any | None:
        return self._layer

    @property
    def overlap_layer(self) -> Any | None:
        return self._overlap_layer

    def set_after_refresh_callback(self, callback: Any | None) -> None:
        self._after_refresh = callback

    def refresh(self) -> None:
        if self._layer is not None and not self._layer_still_present(self._layer):
            self._layer = None
        if self._overlap_layer is not None and not self._layer_still_present(self._overlap_layer):
            self._overlap_layer = None
        object_masks = getattr(self._state, "nucleus_object_masks", {}) or {}
        object_records = getattr(self._state, "nucleus_objects", {}) or {}
        # The shared-pixel overlay derives from the object masks alone so it
        # shows live during a modeless edit, before any save record exists; the
        # per-instance status outlines below still follow the saved records.
        overlap = (
            self._overlap_controller.derive_overlap_mask(
                {int(nucleus_id): mask for nucleus_id, mask in object_masks.items()}
            )
            if object_masks
            else np.zeros((0, 0), dtype=bool)
        )
        self._refresh_overlap_layer(overlap)
        if not object_masks or not object_records:
            self._clear_object_layer()
            self._notify_after_refresh()
            return

        paths: list[np.ndarray] = []
        edge_colors: list[tuple[float, float, float, float]] = []
        edge_widths: list[float] = []
        shape_object_ids: list[int | None] = []
        active_id = getattr(self._state, "active_nucleus_object_id", None)

        for nucleus_id, nucleus_object in sorted(
            object_records.items(), key=lambda item: int(item[0])
        ):
            mask = object_masks.get(int(nucleus_id))
            if mask is None:
                continue
            color = _STATUS_EDGE_COLORS.get(
                nucleus_object.review_status,
                tokens.ambiguous_grey,
            )
            width = 2.5
            if active_id is not None and int(active_id) == int(nucleus_id):
                color = _ACTIVE_EDGE_COLOR
                width = 4.0
            for contour in mask_contours(mask):
                paths.append(contour)
                edge_colors.append(color)
                edge_widths.append(width)
                shape_object_ids.append(int(nucleus_id))

        projection_layer = self._state.layers.nucleus_mask_layer
        object_record_ids = {int(nucleus_id) for nucleus_id in object_records}
        selected_ids = tuple(
            int(value)
            for value in (getattr(self._state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        if projection_layer is not None and selected_ids:
            projection = np.asarray(projection_layer.data)
            if projection.ndim == 2:
                for nucleus_id in selected_ids:
                    if nucleus_id in object_record_ids:
                        continue
                    mask = projection == int(nucleus_id)
                    if not np.any(mask):
                        continue
                    color = (
                        _ACTIVE_EDGE_COLOR
                        if active_id is not None and int(active_id) == nucleus_id
                        else tokens.selected_nucleus
                    )
                    width = 4.0 if active_id is not None and int(active_id) == nucleus_id else 2.5
                    for contour in mask_contours(mask):
                        paths.append(contour)
                        edge_colors.append(color)
                        edge_widths.append(width)
                        shape_object_ids.append(int(nucleus_id))

        if not paths:
            self._clear_object_layer()
            self._notify_after_refresh()
            return

        face_colors = [_FACE_COLOR for _path in paths]
        if self._layer is None:
            self._layer = self._add_shapes_layer(
                paths,
                shape_type="path",
                name=NUCLEUS_OBJECT_OVERLAY_NAME,
                edge_width=edge_widths,
                edge_color=edge_colors,
                face_color=face_colors,
                reason="refresh nucleus object overlay",
            )
        else:
            try:
                self._layer.data = paths
                self._layer.shape_type = "path"
                self._layer.edge_width = edge_widths
                self._layer.edge_color = edge_colors
                self._layer.face_color = face_colors
            except Exception:
                self.clear()
                self._layer = self._add_shapes_layer(
                    paths,
                    shape_type="path",
                    name=NUCLEUS_OBJECT_OVERLAY_NAME,
                    edge_width=edge_widths,
                    edge_color=edge_colors,
                    face_color=face_colors,
                    reason="refresh nucleus object overlay",
                )
        self._annotate_layer(
            shape_object_ids=tuple(shape_object_ids),
            active_id=None if active_id is None else int(active_id),
        )
        self._notify_after_refresh()

    def clear(self) -> None:
        self._clear_object_layer()
        self._clear_overlap_layer()
        self._notify_after_refresh()

    def _clear_object_layer(self) -> None:
        if self._layer is not None:
            layer = self._layer
            self._layer = None
            try:
                self._viewer.layers.remove(layer)
            except ValueError:
                pass
        self.clear_removed_layer_reference()

    def _clear_overlap_layer(self) -> None:
        if self._overlap_layer is not None:
            layer = self._overlap_layer
            self._overlap_layer = None
            try:
                self._viewer.layers.remove(layer)
            except ValueError:
                pass

    def clear_removed_layer_reference(self) -> None:
        self._layer = None

    def _refresh_overlap_layer(self, overlap_mask: np.ndarray) -> None:
        contours = list(mask_contours(np.asarray(overlap_mask, dtype=bool)))
        if not contours:
            self._clear_overlap_layer()
            return
        polygons = [contour for contour in contours if len(contour) >= 3]
        if not polygons:
            self._clear_overlap_layer()
            return
        edge_widths = [2.0 for _polygon in polygons]
        edge_colors = [_OVERLAP_EDGE_COLOR for _polygon in polygons]
        face_colors = [_OVERLAP_FACE_COLOR for _polygon in polygons]
        if self._overlap_layer is None:
            self._overlap_layer = self._add_shapes_layer(
                polygons,
                shape_type="polygon",
                name=NUCLEUS_OVERLAP_REGION_LAYER_NAME,
                edge_width=edge_widths,
                edge_color=edge_colors,
                face_color=face_colors,
                reason="refresh nucleus overlap regions",
            )
        else:
            try:
                self._overlap_layer.data = polygons
                self._overlap_layer.shape_type = "polygon"
                self._overlap_layer.edge_width = edge_widths
                self._overlap_layer.edge_color = edge_colors
                self._overlap_layer.face_color = face_colors
            except Exception:
                self._clear_overlap_layer()
                self._overlap_layer = self._add_shapes_layer(
                    polygons,
                    shape_type="polygon",
                    name=NUCLEUS_OVERLAP_REGION_LAYER_NAME,
                    edge_width=edge_widths,
                    edge_color=edge_colors,
                    face_color=face_colors,
                    reason="refresh nucleus overlap regions",
                )
        metadata = dict(getattr(self._overlap_layer, "metadata", {}) or {})
        metadata["ciliascope_layer_role"] = "nucleus-overlap-regions"
        metadata["ciliascope_export"] = False
        metadata["ciliascope_overlap_region_count"] = len(contours)
        metadata["ciliascope_overlap_fill_token"] = "nucleus_overlap_shared_fill"
        self._overlap_layer.metadata = metadata

    def _notify_after_refresh(self) -> None:
        if self._after_refresh is not None:
            self._after_refresh()

    def _annotate_layer(
        self,
        *,
        shape_object_ids: tuple[int | None, ...],
        active_id: int | None,
    ) -> None:
        if self._layer is None:
            return
        object_records = getattr(self._state, "nucleus_objects", {}) or {}
        metadata = dict(getattr(self._layer, "metadata", {}) or {})
        metadata["ciliascope_layer_role"] = "nucleus-object-overlay"
        metadata["ciliascope_export"] = False
        metadata["ciliascope_nucleus_object_ids"] = tuple(
            int(nucleus_id) for nucleus_id in sorted(object_records)
        )
        metadata["ciliascope_shape_nucleus_object_ids"] = shape_object_ids
        metadata["ciliascope_nucleus_object_statuses"] = {
            int(nucleus_id): nucleus_object.review_status
            for nucleus_id, nucleus_object in object_records.items()
        }
        metadata["ciliascope_active_nucleus_object_id"] = active_id
        self._layer.metadata = metadata

    def _layer_still_present(self, layer: Any) -> bool:
        return layer_still_present(self._viewer, layer)
