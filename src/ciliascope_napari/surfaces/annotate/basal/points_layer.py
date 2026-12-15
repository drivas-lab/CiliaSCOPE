"""Basal-body annotation points-layer routing."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ciliascope.contracts.basal_body_prediction_recipes import (
    is_model_predicted_base_recipe,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.points import set_sliced_layer_data
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope.state.annotation_state import AnnotationState

_POINTS_LAYER_NAME = "basal bodies"
_SUGGESTED_POINTS_LAYER_NAME = "basal bodies (suggested)"
_MODEL_POINTS_LAYER_NAME = "basal bodies (model points)"
_SUGGESTED_AND_MODEL_POINTS_LAYER_NAME = "basal bodies (suggested + model)"

# Sample-transition teardown sweeps the viewer for these stable names so a
# stale cached reference cannot leak the points overlays into the next sample.
BASAL_POINTS_LAYER_NAMES = (
    _POINTS_LAYER_NAME,
    _SUGGESTED_POINTS_LAYER_NAME,
    _MODEL_POINTS_LAYER_NAME,
    _SUGGESTED_AND_MODEL_POINTS_LAYER_NAME,
)
_POINT_FACE_COLOR = tokens.basal_person_point
_SUGGESTED_POINT_FACE_COLOR = tokens.basal_predicted
# A point's diameter in image pixels, held on screen between the limits
# below. Unclamped, a 12-pixel point was about 5 screen pixels across a whole
# field, where it could not be found, and over 100 at the zoom one cilium is
# reviewed at, where it hid the cilium end it marks. At least 10 screen pixels
# keeps every point visible across a field; at most 16 keeps it narrower than
# a cilium is wide at that review zoom.
_POINT_SIZE_PX = 12.0
_POINT_CANVAS_SIZE_LIMITS_PX = (10.0, 16.0)


class BasalPointsLayerController:
    """Own annotated and suggested basal-body Points layer mechanics."""

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        viewer_layer_controller_getter: Callable[[], object | None],
        points_layer_getter: Callable[[], object | None],
        points_layer_setter: Callable[[object | None], None],
        suggested_points_layer_getter: Callable[[], object | None],
        suggested_points_layer_setter: Callable[[object | None], None],
        resolved_basal_body_marker_id: Callable[[], str | None],
        overlay_contrast_for_marker: Callable[
            [str],
            tuple[float, float, float, float],
        ],
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._viewer_layer_controller_getter = viewer_layer_controller_getter
        self._points_layer_getter = points_layer_getter
        self._points_layer_setter = points_layer_setter
        self._suggested_points_layer_getter = suggested_points_layer_getter
        self._suggested_points_layer_setter = suggested_points_layer_setter
        self._resolved_basal_body_marker_id = resolved_basal_body_marker_id
        self._overlay_contrast_for_marker = overlay_contrast_for_marker

    def refresh_points_layer(self, sync_points_layer: Callable[..., None]) -> None:
        annotated: list[tuple[int, float, float]] = []
        suggested: list[tuple[int, float, float]] = []
        model_count = stain_count = 0
        for record in self._state.basal_body.annotations.values():
            if record.row_px is None or record.col_px is None:
                continue
            triple = (record.cilium_id, float(record.row_px), float(record.col_px))
            if record.status == "annotated":
                annotated.append(triple)
            elif record.status == "predicted":
                suggested.append(triple)
                if is_model_predicted_base_recipe(record.source_recipe_id):
                    model_count += 1
                else:
                    stain_count += 1
        # The predicted-points layer is named for what it holds, as the
        # Basal bodies controls are.
        if model_count and stain_count:
            suggested_name = _SUGGESTED_AND_MODEL_POINTS_LAYER_NAME
        elif model_count:
            suggested_name = _MODEL_POINTS_LAYER_NAME
        else:
            suggested_name = _SUGGESTED_POINTS_LAYER_NAME

        # Marker borders contrast against the centrosome channel's imagery, not
        # against the annotation marker's own face colour.
        basal_body_marker = self._resolved_basal_body_marker_id()
        centrosome_contrast = (
            self._overlay_contrast_for_marker(basal_body_marker)
            if basal_body_marker is not None
            else tokens.marker_edge_dark
        )
        sync_points_layer(
            "points_layer",
            annotated,
            name=_POINTS_LAYER_NAME,
            face_color=_POINT_FACE_COLOR,
            edge_color=centrosome_contrast,
        )
        sync_points_layer(
            "suggested_points_layer",
            suggested,
            name=suggested_name,
            face_color=_SUGGESTED_POINT_FACE_COLOR,
            edge_color=centrosome_contrast,
        )

    def sync_points_layer(
        self,
        attr: str,
        triples: list[tuple[int, float, float]],
        *,
        name: str,
        face_color: tokens.CanvasColor,
        edge_color: tokens.CanvasColor,
    ) -> None:
        layer = self._layer_for_attr(attr)
        if not triples:
            if layer is not None:
                review_id_badges.remove_transient_layer(
                    viewer=self._viewer,
                    viewer_layer_controller=self._viewer_layer_controller_getter(),
                    layer=layer,
                    reason="clear basal-body points",
                    fallback_name=name,
                )
                self._set_layer_for_attr(attr, None)
            return
        triples.sort(key=lambda triple: triple[0])
        points = np.array(
            [[row, col] for _cid, row, col in triples],
            dtype=np.float64,
        )
        if layer is None:
            self._set_layer_for_attr(
                attr,
                review_id_badges.add_transient_points_layer(
                    viewer=self._viewer,
                    viewer_layer_controller=self._viewer_layer_controller_getter(),
                    data=points,
                    size=_POINT_SIZE_PX,
                    face_color=face_color,
                    border_color=edge_color,
                    border_width=None,
                    name=name,
                    reason="refresh basal-body points",
                ),
            )
            self._layer_for_attr(attr).canvas_size_limits = _POINT_CANVAS_SIZE_LIMITS_PX
        else:
            set_sliced_layer_data(layer, points)
            layer.name = name
            review_id_badges.set_point_border_color(layer, edge_color)
            review_id_badges.set_point_face_color(layer, face_color)

    def remove_points_layer(self) -> None:
        for attr in ("points_layer", "suggested_points_layer"):
            layer = self._layer_for_attr(attr)
            if layer is None:
                continue
            review_id_badges.remove_transient_layer(
                viewer=self._viewer,
                viewer_layer_controller=self._viewer_layer_controller_getter(),
                layer=layer,
                reason="remove basal-body points",
                fallback_name=self._name_for_attr(attr),
            )
            self._set_layer_for_attr(attr, None)

    def _name_for_attr(self, attr: str) -> str:
        if attr == "points_layer":
            return _POINTS_LAYER_NAME
        if attr == "suggested_points_layer":
            return _SUGGESTED_POINTS_LAYER_NAME
        raise AttributeError(attr)

    def _layer_for_attr(self, attr: str) -> object | None:
        if attr == "points_layer":
            return self._points_layer_getter()
        if attr == "suggested_points_layer":
            return self._suggested_points_layer_getter()
        raise AttributeError(attr)

    def _set_layer_for_attr(self, attr: str, layer: object | None) -> None:
        if attr == "points_layer":
            self._points_layer_setter(layer)
            return
        if attr == "suggested_points_layer":
            self._suggested_points_layer_setter(layer)
            return
        raise AttributeError(attr)
