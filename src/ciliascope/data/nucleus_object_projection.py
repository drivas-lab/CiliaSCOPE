"""Projection helpers for overlap-capable nucleus object masks.

Thin nucleus-specific wrappers over :mod:`ciliascope.data.object_projection`.
The nucleus projection is built purely from object masks (``base_mask=None``);
the io layer equality-guards it against the companion label image rather than
unioning implicit labels, so no base mask is forwarded here.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    SamplePackage,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.object_projection import (
    accepted_object_ids,
    derive_instance_projection,
)

__all__ = [
    "accepted_nucleus_object_ids",
    "accepted_nucleus_object_masks",
    "derive_nucleus_instance_projection",
]
from ciliascope.contracts.sample_payload import SamplePayload


def accepted_nucleus_object_ids(package: SamplePackage) -> tuple[int, ...]:
    """Return accepted ``nucleus_id`` values from ``package.nucleus_objects`` in
    ascending order.
    """

    return accepted_object_ids(
        package.nucleus_objects,
        id_attr="nucleus_id",
        accepted_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    )


def accepted_nucleus_object_masks(payload: SamplePayload) -> dict[int, BBoxMask]:
    """Return ``{nucleus_id: BBoxMask}`` for accepted nuclei in ascending id order
    without inflating canvases.

    Raises ``ValueError`` if an accepted nucleus has no loaded entry in
    ``payload.nucleus_object_masks``.
    """

    accepted_ids = accepted_nucleus_object_ids(payload.package)
    masks: dict[int, BBoxMask] = {}
    for nucleus_id in accepted_ids:
        try:
            masks[nucleus_id] = payload.nucleus_object_masks[nucleus_id]
        except KeyError as err:
            raise ValueError(
                f"accepted nucleus object {nucleus_id} has no loaded object mask"
            ) from err
    return masks


def derive_nucleus_instance_projection(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    shape: tuple[int, int],
) -> np.ndarray:
    """Project nuclei onto a (height, width) label image. The lowest ID wins overlaps.
    Edit individual masks to retain hidden pixels.
    """

    return derive_instance_projection(object_masks, shape=shape, base_mask=None)
