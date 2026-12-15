"""Projection helpers for overlap-capable cilium object masks.

Thin cilium-specific wrappers over :mod:`ciliascope.data.object_projection`.
The cilium projection forwards ``base_mask=payload.mask`` so foreground labels
without an explicit object record stay in the projection as implicit cilia.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.contracts.sample_package import (
    ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    SamplePackage,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.object_projection import (
    derive_instance_projection,
    effective_instance_bbox_masks,
    effective_instance_masks,
    require_no_nonaccepted_objects,
)
from ciliascope.contracts.sample_payload import SamplePayload


def require_no_nonaccepted_cilium_objects(package: SamplePackage, *, use: str) -> None:
    """Reject normal truth consumers when any stored cilium object is unaccepted.

    Parameters
    ----------
    package : SamplePackage
    use : str
        What the caller is reading the objects for, named in the error.

    Raises
    ------
    ValueError
        As :func:`ciliascope.data.object_projection.require_no_nonaccepted_objects`.
    """

    require_no_nonaccepted_objects(
        package.cilium_objects,
        id_attr="cilium_id",
        accepted_status=ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
        noun="cilium",
        use=use,
    )


def derive_cilium_instance_projection(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    shape: tuple[int, int],
    base_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Project effective cilium masks to a lossy cilium-instance label mask.

    :func:`ciliascope.data.object_projection.derive_instance_projection`
    under the cilium name.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        Cilium object masks keyed by ``cilium_id``.
    shape : tuple of int
        Canvas ``(height, width)``.
    base_mask : numpy.ndarray or None
        When given, its foreground labels without explicit object records
        are kept as implicit cilium masks.

    Returns
    -------
    numpy.ndarray
        Label mask in which shared pixels are assigned to the lowest
        ``cilium_id``.
    """

    return derive_instance_projection(object_masks, shape=shape, base_mask=base_mask)


def effective_cilium_masks(payload: SamplePayload) -> dict[int, np.ndarray]:
    """Return explicit object masks plus implicit label masks for ordinary cilia.

    Parameters
    ----------
    payload : SamplePayload
        The loaded sample.

    Returns
    -------
    dict of int to numpy.ndarray
        Canvas-shaped boolean arrays, both for explicit per-cilium object
        masks (inflated from the stored BBoxMask) and for implicit cilia
        whose pixels live in ``payload.mask`` as a label-image entry.

    Raises
    ------
    ValueError
        If a stored cilium object is not accepted or the primary mask is not
        2-D.
    """

    require_no_nonaccepted_cilium_objects(payload.package, use="effective cilium masks")
    primary = np.asarray(payload.mask)
    if primary.ndim != 2:
        raise ValueError(f"primary cilium mask must be 2-D, got {primary.shape}")
    return effective_instance_masks(payload.cilium_object_masks, base_mask=primary)


def effective_cilium_bbox_masks(payload: SamplePayload) -> dict[int, BBoxMask]:
    """Return the cilia of :func:`effective_cilium_masks` as bbox crops.

    Parameters
    ----------
    payload : SamplePayload
        The loaded sample.

    Returns
    -------
    dict of int to BBoxMask
        Same identities and pixels, each held as its bounding-box crop and
        canvas origin instead of a canvas-shaped array, so the per-cilium
        footprint is the cilium's own extent rather than the whole field.

    Raises
    ------
    ValueError
        As :func:`effective_cilium_masks`.
    """

    require_no_nonaccepted_cilium_objects(payload.package, use="effective cilium masks")
    primary = np.asarray(payload.mask)
    if primary.ndim != 2:
        raise ValueError(f"primary cilium mask must be 2-D, got {primary.shape}")
    return effective_instance_bbox_masks(payload.cilium_object_masks, base_mask=primary)
