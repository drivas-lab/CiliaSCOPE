"""Target-generic overlay for shared-pixel overlap regions.

Both nucleus and cilium object masks can claim the same canvas pixels when an
annotator draws one instance across another. This overlay renders the shared
region (pixels claimed by two or more instances of a single target) as a
shaded polygon so the annotator can see *where* the conflict is, not only that
one exists. The per-target binding (which object-mask dict to read, the layer
name, the layer role) comes from a :class:`TargetSpec`, so one implementation
serves nucleus, cilium, and any future target.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.layer_identity import layer_still_present
from ciliascope_napari.shared.overlays.mask_outline_geometry import (
    find_contours_with_border_padding,
)
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import TargetSpec

_OVERLAP_EDGE_COLOR = tokens.draft_magenta
_OVERLAP_FACE_COLOR = tokens.object_overlap_shared_fill
_OVERLAP_EDGE_WIDTH = 2.0


class OverlapRegionOverlayManager:
    """Maintain a derived Shapes layer for a target's shared-pixel regions."""

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any,
        spec: TargetSpec,
        layer_name: str,
        layer_role: str,
        fill_token: str = "object_overlap_shared_fill",
        edge_color: tuple[float, float, float, float] = _OVERLAP_EDGE_COLOR,
        face_color: tuple[float, float, float, float] = _OVERLAP_FACE_COLOR,
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._spec = spec
        self._controller = ObjectOverlapController(spec)
        self._layer_name = layer_name
        self._layer_role = layer_role
        self._fill_token = fill_token
        self._edge_color = edge_color
        self._face_color = face_color
        self._layer: Any | None = None

    @property
    def layer(self) -> Any | None:
        return self._layer

    def refresh(self) -> None:
        if self._layer is not None and not self._layer_still_present(self._layer):
            self._layer = None
        object_masks = self._spec.state_masks_accessor(self._state) or {}
        # The overlap derives from the object masks alone so it shows live
        # during a modeless edit, before any save record exists.
        overlap = (
            self._controller.derive_overlap_mask(
                {int(object_id): mask for object_id, mask in object_masks.items()}
            )
            if object_masks
            else np.zeros((0, 0), dtype=bool)
        )
        contours = list(mask_contours(np.asarray(overlap, dtype=bool)))
        polygons = [contour for contour in contours if len(contour) >= 3]
        if not polygons:
            self.clear()
            return
        edge_widths = [_OVERLAP_EDGE_WIDTH for _polygon in polygons]
        edge_colors = [self._edge_color for _polygon in polygons]
        face_colors = [self._face_color for _polygon in polygons]
        if self._layer is None:
            self._layer = self._viewer.add_shapes(
                polygons,
                shape_type="polygon",
                name=self._layer_name,
                edge_width=edge_widths,
                edge_color=edge_colors,
                face_color=face_colors,
            )
        else:
            try:
                self._layer.data = polygons
                self._layer.shape_type = "polygon"
                self._layer.edge_width = edge_widths
                self._layer.edge_color = edge_colors
                self._layer.face_color = face_colors
            except Exception:
                self.clear()
                self._layer = self._viewer.add_shapes(
                    polygons,
                    shape_type="polygon",
                    name=self._layer_name,
                    edge_width=edge_widths,
                    edge_color=edge_colors,
                    face_color=face_colors,
                )
        metadata = dict(getattr(self._layer, "metadata", {}) or {})
        metadata["ciliascope_layer_role"] = self._layer_role
        metadata["ciliascope_export"] = False
        metadata["ciliascope_overlap_region_count"] = len(contours)
        metadata["ciliascope_overlap_fill_token"] = self._fill_token
        self._layer.metadata = metadata

    def clear(self) -> None:
        if self._layer is not None:
            layer = self._layer
            self._layer = None
            try:
                self._viewer.layers.remove(layer)
            except ValueError:
                pass

    def clear_removed_layer_reference(self) -> None:
        self._layer = None

    def _layer_still_present(self, layer: Any) -> bool:
        return layer_still_present(self._viewer, layer)


def mask_contours(mask: np.ndarray | BBoxMask) -> tuple[np.ndarray, ...]:
    """Return the canvas-coordinate boundary contours of a boolean mask."""

    if isinstance(mask, BBoxMask):
        dense = mask.dense
        if not np.any(dense):
            return ()
        origin = np.asarray(mask.origin_yx, dtype=float)
        return tuple(
            contour + origin for contour in find_contours_with_border_padding(dense)
        )
    if mask.ndim != 2 or not np.any(mask):
        return ()
    return tuple(find_contours_with_border_padding(mask))
