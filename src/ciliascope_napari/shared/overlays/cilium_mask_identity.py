"""Qt-free helpers for cilium identity derived from instance masks.

Cilium identity comes from mask labels: the per-instance mask is canonical
truth and each cilium is named by its label value. These helpers enumerate
the cilium identities present in an annotation state and resolve a camera
centroid and seed pixel for navigation, reading only the mask layer and the
stored object masks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ciliascope.data.label_geometry import (
    bbox_mask_centroids,
    label_centroids,
    representative_object_pixel,
)

# A zero-size label array so the object-mask fallback path of
# representative_object_pixel resolves the seed directly from the stored
# BBoxMask without building a synthetic full-canvas label array.
_EMPTY_LABELS = np.zeros((0, 0), dtype=np.int64)


def cilium_ids_for_state(state: Any) -> tuple[int, ...]:
    cilium_ids = {int(value) for value in state.cilium_label_ids()}
    cilium_ids.update(int(value) for value in getattr(state, "cilium_objects", ()))
    cilium_ids.update(int(value) for value in getattr(state, "cilium_object_masks", ()))
    return tuple(sorted(cilium_ids))


def cilium_anchor_for_state(
    state: Any,
    cilium_id: int,
) -> tuple[tuple[float, float], tuple[int, int]] | None:
    """Return a camera centroid and seed pixel for a cilium identity.

    The primary label projection is preferred because it is what the annotator
    sees. Fully hidden object-backed cilia still need review-table navigation,
    so an explicit object mask supplies the fallback footprint.
    """

    mask_layer = getattr(getattr(state, "layers", None), "mask_layer", None)
    if mask_layer is not None:
        data = np.asarray(getattr(mask_layer, "data", None))
        if data.ndim == 2:
            seed = representative_object_pixel(data, int(cilium_id))
            if seed is not None:
                centroid = label_centroids(data)[int(cilium_id)]
                return (
                    (float(centroid[0]), float(centroid[1])),
                    seed,
                )

    object_masks = getattr(state, "cilium_object_masks", {}) or {}
    object_mask = object_masks.get(int(cilium_id))
    if object_mask is None:
        return None
    seed = representative_object_pixel(
        _EMPTY_LABELS,
        int(cilium_id),
        fallback_object_mask=object_mask,
    )
    if seed is None:
        return None
    centroid = bbox_mask_centroids({int(cilium_id): object_mask})[int(cilium_id)]
    return (
        (float(centroid[0]), float(centroid[1])),
        seed,
    )
