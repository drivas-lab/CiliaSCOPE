"""cilium_base_endpoint inference-kind registration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from collections.abc import Iterable

from ciliascope.contracts.sample_package import REVIEWED_ASSIGNMENT_SOURCES
from ciliascope.data.label_geometry import (
    bbox_mask_centroids,
    label_centroids,
    nearest_label_pixels_to_points,
)
from ciliascope_napari.shared.ports.inference_kinds import (
    Estimator,
    InferenceKind,
    register_inference_kind,
)
from ciliascope.state.annotation_state import AnnotationState

CILIUM_BASE_ENDPOINT_KIND_ID = "cilium_base_endpoint"


@dataclass(frozen=True)
class BaseEndpointRecord:
    """Persisted output of the cilium_base_endpoint inference."""

    cilium_id: int
    row: float
    col: float
    estimator_id: str


def _centroid_available(state: AnnotationState) -> bool:
    return state.layers.mask_layer is not None


def _nearest_pixel_available(state: AnnotationState) -> bool:
    if state.layers.mask_layer is None:
        return False
    if state.layers.nucleus_mask_layer is None and not state.nucleus_object_masks:
        return False
    live_cilium_ids = _live_cilium_ids(state)
    return any(
        int(cilium_id) in live_cilium_ids and link.parent_nucleus_id is not None
        for cilium_id, link in state.link.links.items()
    )


def _basal_body_available(state: AnnotationState) -> bool:
    live_cilium_ids = _live_cilium_ids(state)
    return any(
        int(cilium_id) in live_cilium_ids and annotation.status == "annotated"
        for cilium_id, annotation in state.basal_body.annotations.items()
    )


def _parent_link_base_available(state: AnnotationState) -> bool:
    live_cilium_ids = _live_cilium_ids(state)
    return any(
        int(cilium_id) in live_cilium_ids and _has_reviewed_parent_link_base(link)
        for cilium_id, link in state.link.links.items()
    )


def _compute_centroid_from_state(state: AnnotationState, *, cilium_id: int) -> np.ndarray | None:
    return _compute_centroid_batch_from_state(state, (int(cilium_id),))[int(cilium_id)]


def _compute_nearest_pixel_from_state(
    state: AnnotationState, *, cilium_id: int
) -> np.ndarray | None:
    return _compute_nearest_pixel_batch_from_state(state, (int(cilium_id),))[int(cilium_id)]


def _compute_centroid_batch_from_state(
    state: AnnotationState, cilium_ids: Iterable[int]
) -> dict[int, np.ndarray | None]:
    """Centroid endpoint for many cilia from a single label scan.

    Each id maps to the arithmetic centroid of its cilium label region, or
    ``None`` when the mask is absent or the id is not a live cilium label.
    """
    ids = [int(cilium_id) for cilium_id in cilium_ids]
    if state.layers.mask_layer is None:
        return {cid: None for cid in ids}
    live = _live_cilium_ids(state)
    mask = np.asarray(state.layers.mask_layer.data)
    centroids = label_centroids(mask)
    result: dict[int, np.ndarray | None] = {}
    for cid in ids:
        if cid not in live:
            result[cid] = None
            continue
        centroid = centroids.get(cid)
        result[cid] = (
            None if centroid is None else np.asarray(centroid, dtype=np.float64)
        )
    return result


def _compute_nearest_pixel_batch_from_state(
    state: AnnotationState, cilium_ids: Iterable[int]
) -> dict[int, np.ndarray | None]:
    """Nearest-pixel endpoint for many cilia from a single label scan.

    Each id maps to the cilium-mask pixel nearest its parent nucleus
    centroid, or ``None`` when the cilium is not live, has no parent, or the
    parent nucleus is absent. The parent centroid comes from the nucleus
    object masks when the sample carries them, otherwise from the nucleus
    label layer.
    """
    ids = [int(cilium_id) for cilium_id in cilium_ids]
    if state.layers.mask_layer is None or (
        state.layers.nucleus_mask_layer is None and not state.nucleus_object_masks
    ):
        return {cid: None for cid in ids}
    live = _live_cilium_ids(state)
    nucleus_layer_centroids: dict[int, np.ndarray] | None = None
    targets: dict[int, np.ndarray] = {}
    for cid in ids:
        if cid not in live:
            continue
        link = state.link.links.get(cid)
        if link is None or link.parent_nucleus_id is None:
            continue
        parent_id = int(link.parent_nucleus_id)
        if state.nucleus_object_masks:
            nucleus_mask = state.nucleus_object_masks.get(parent_id)
            if nucleus_mask is None:
                continue
            centroid = bbox_mask_centroids({parent_id: nucleus_mask}).get(parent_id)
        else:
            if nucleus_layer_centroids is None:
                nucleus = np.asarray(state.layers.nucleus_mask_layer.data)
                nucleus_layer_centroids = label_centroids(nucleus)
            centroid = nucleus_layer_centroids.get(parent_id)
        if centroid is None:
            continue
        targets[cid] = np.asarray(centroid, dtype=np.float64).reshape(2)
    mask = np.asarray(state.layers.mask_layer.data)
    nearest = nearest_label_pixels_to_points(mask, targets)
    return {cid: nearest.get(cid) for cid in ids}


def _compute_basal_body_from_state(state: AnnotationState, *, cilium_id: int) -> np.ndarray | None:
    if int(cilium_id) not in _live_cilium_ids(state):
        return None
    annotation = state.basal_body.annotation_for(int(cilium_id))
    if annotation is None or annotation.status != "annotated":
        return None
    if annotation.row_px is None or annotation.col_px is None:
        return None
    return np.array(
        [float(annotation.row_px), float(annotation.col_px)],
        dtype=np.float64,
    )


def _compute_parent_link_base_from_state(
    state: AnnotationState, *, cilium_id: int
) -> np.ndarray | None:
    if int(cilium_id) not in _live_cilium_ids(state):
        return None
    link = state.link.links.get(int(cilium_id))
    if not _has_reviewed_parent_link_base(link):
        return None
    return np.array(
        [float(link.base_row_px), float(link.base_col_px)],
        dtype=np.float64,
    )


def _live_cilium_ids(state: AnnotationState) -> set[int]:
    return {int(value) for value in state.cilium_label_ids()}


def _has_reviewed_parent_link_base(link: object | None) -> bool:
    if link is None:
        return False
    if getattr(link, "assignment_source", None) not in REVIEWED_ASSIGNMENT_SOURCES:
        return False
    return (
        getattr(link, "base_row_px", None) is not None
        and getattr(link, "base_col_px", None) is not None
    )


_ESTIMATORS = (
    Estimator(
        estimator_id="centroid",
        description="The line starts at the centre of the cilium mask.",
        compute=_compute_centroid_from_state,
        availability=_centroid_available,
        batch_compute=_compute_centroid_batch_from_state,
    ),
    Estimator(
        estimator_id="nearest_pixel_to_nucleus",
        description=(
            "The line starts at the cilium pixel closest to the centre of its "
            "parent nucleus."
        ),
        compute=_compute_nearest_pixel_from_state,
        availability=_nearest_pixel_available,
        batch_compute=_compute_nearest_pixel_batch_from_state,
    ),
    Estimator(
        estimator_id="basal_body_channel",
        description=(
            "The line starts at the basal body placed in Basal bodies; only "
            "for cilia whose basal body has been placed."
        ),
        compute=_compute_basal_body_from_state,
        availability=_basal_body_available,
    ),
    Estimator(
        estimator_id="parent_link_base",
        description=(
            "The line starts at the cilium base saved with a reviewed parent "
            "link; only for links that have one."
        ),
        compute=_compute_parent_link_base_from_state,
        availability=_parent_link_base_available,
    ),
)


_KIND = InferenceKind(
    kind_id=CILIUM_BASE_ENDPOINT_KIND_ID,
    provenance_schema=BaseEndpointRecord,
    estimators=_ESTIMATORS,
)


_REGISTERED = False


def ensure_registered() -> None:
    """Register the inference kind if not yet registered."""
    global _REGISTERED
    if _REGISTERED:
        return
    register_inference_kind(_KIND)
    _REGISTERED = True
