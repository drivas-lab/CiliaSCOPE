"""Dense image-space target for the multi-head cilium network's nucleus-distance head.

The nucleus-distance head regresses a signed distance to the nucleus
boundary, a field derived from geometry rather than from a class label. It is
built as a pure array function so it can be tested against analytical ground
truth and re-derived after a spatial augmentation. The base head's
endpoint-side target is in
:mod:`ciliascope.training.objectives.base_orientation_target`.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def nucleus_signed_distance(nucleus_instances: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance from each pixel to the nearest nucleus boundary.

    Parameters
    ----------
    nucleus_instances : np.ndarray
        Nucleus label map; every pixel ``> 0`` is nucleus foreground,
        whatever its instance id.

    Returns
    -------
    np.ndarray
        ``float32`` field of the input's shape, in pixels (no pixel-size
        scaling is applied). All zeros when the map has no foreground.

    Notes
    -----
    With ``F`` the foreground (``nucleus_instances > 0``) and ``EDT`` the
    Euclidean distance transform of :func:`scipy.ndimage.distance_transform_edt`
    (distance from each nonzero pixel to the nearest zero pixel)::

        d = EDT(~F) - EDT(F)

    so ``d`` is positive outside a nucleus (distance to the nearest nucleus
    pixel) and negative inside (minus the distance to the nearest background
    pixel). The zero level set lies between the two pixel rings that touch
    the boundary, which take the values ``+1`` and ``-1``; that boundary is
    the geometry the head shapes the encoder around (how a cilium pixel sits
    relative to its nucleus).

    An all-background map has no nucleus to measure distance to; the
    all-zero field it returns is paired with ``nucleus_distance_valid=False``
    in :func:`ciliascope.training.objectives.aux_target_derivation.rederive_aux_targets`,
    which removes that sample from the nucleus-distance loss rather than
    regressing toward a meaningless constant.
    """
    nucleus_instances = np.asarray(nucleus_instances)
    foreground = nucleus_instances > 0
    if not foreground.any():
        return np.zeros(nucleus_instances.shape, dtype=np.float32)

    outside = ndimage.distance_transform_edt(~foreground)
    inside = ndimage.distance_transform_edt(foreground)
    return (outside - inside).astype(np.float32)
