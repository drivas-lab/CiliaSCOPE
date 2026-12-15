"""Reduce a nucleus instance mask to a prior conditioning raster.

A cilium model can be conditioned on a nucleus prior channel, an extra input
plane derived from a nucleus instance mask. :func:`nucleus_prior_raster`
computes the plane in one of three representations (``binary``, ``distance``,
``decay_outside``; definitions in its Notes), chosen at run time.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage

from ciliascope.io.formats.prior_planes import (
    PRIOR_SOURCE_ORACLE,
    PRIOR_SOURCE_PLACEBO,
    PRIOR_SOURCE_PREDICTED,
)

PriorRepresentation = Literal["binary", "distance", "decay_outside"]

#: Default exponential decay scale (in physical micrometers) outside nuclei for the
#: ``decay_outside`` prior representation.
DEFAULT_DECAY_SIGMA_UM: float = 4.0

_REPRESENTATIONS: frozenset[str] = frozenset({"binary", "distance", "decay_outside"})

# The nucleus-prior preprocessing variants, each mapped to the prior identity
# its materialized plane carries. This is the single map from a variant name to
# the (source, representation) a scored prior's stamp must match, so the code
# that names variants and the code that checks stamps cannot drift apart.
_VARIANT_TO_IDENTITY: dict[str, tuple[str, str | None]] = {
    "predicted-binary": (PRIOR_SOURCE_PREDICTED, "binary"),
    "predicted-distance": (PRIOR_SOURCE_PREDICTED, "distance"),
    "predicted-decay-outside": (PRIOR_SOURCE_PREDICTED, "decay_outside"),
    "oracle-binary": (PRIOR_SOURCE_ORACLE, "binary"),
    "oracle-distance": (PRIOR_SOURCE_ORACLE, "distance"),
    "oracle-decay-outside": (PRIOR_SOURCE_ORACLE, "decay_outside"),
    "placebo": (PRIOR_SOURCE_PLACEBO, None),
}

# The nucleus-prior preprocessing variants, in a fixed order. Code that
# materializes every prior variant iterates this, and per-variant prior
# directories are named by these strings.
PRIOR_VARIANTS: tuple[str, ...] = tuple(_VARIANT_TO_IDENTITY)


def prior_identity_for_variant(variant: str) -> tuple[str, str | None]:
    """Map a nucleus-prior preprocessing variant to its prior identity.

    Parameters
    ----------
    variant : str
        One of :data:`PRIOR_VARIANTS`.

    Returns
    -------
    tuple[str, str | None]
        The ``(source, representation)`` a prior materialized for this
        variant carries and a scored prior's stamp must match. The placebo
        has no representation, so its representation is ``None``.

    Raises
    ------
    ValueError
        If the variant has no defined prior identity.
    """
    if variant not in _VARIANT_TO_IDENTITY:
        raise ValueError(
            f"no prior identity is defined for preprocessing variant {variant!r}; "
            f"known variants are {sorted(_VARIANT_TO_IDENTITY)}"
        )
    return _VARIANT_TO_IDENTITY[variant]


def nucleus_prior_raster(
    instance_mask: np.ndarray,
    *,
    representation: PriorRepresentation,
    pixel_size_um: float | None = None,
    decay_sigma_um: float = DEFAULT_DECAY_SIGMA_UM,
) -> np.ndarray:
    """Return a float32 plane in [0, 1]. Binary marks positive labels. Distance uses
    each instance’s interior Euclidean distances divided by the image-wide peak.
    Outside decay is exp(-distance_um / decay_sigma_um), with positive pixel size and
    decay length required. An empty mask yields zeros.
    """
    if representation not in _REPRESENTATIONS:
        raise ValueError(
            f"representation must be one of {sorted(_REPRESENTATIONS)}, got {representation!r}"
        )
    instance_mask = np.asarray(instance_mask)
    foreground = instance_mask > 0

    if representation == "binary":
        return foreground.astype(np.float32)

    if representation == "decay_outside":
        if pixel_size_um is None or not (np.isfinite(float(pixel_size_um)) and float(pixel_size_um) > 0.0):
            raise ValueError(
                "decay_outside prior requires a positive physical pixel_size_um; "
                f"got {pixel_size_um!r}"
            )
        sigma_um = float(decay_sigma_um)
        if not (np.isfinite(sigma_um) and sigma_um > 0.0):
            raise ValueError(f"decay_sigma_um must be positive, got {decay_sigma_um!r}")
        if not np.any(foreground):
            return np.zeros(instance_mask.shape, dtype=np.float32)
        dist_px = ndimage.distance_transform_edt(~foreground)
        dist_um = dist_px * float(pixel_size_um)
        return np.exp(-dist_um / sigma_um).astype(np.float32)

    prior = np.zeros(instance_mask.shape, dtype=np.float32)
    for label in np.unique(instance_mask[foreground]):
        label_mask = instance_mask == label
        distance = ndimage.distance_transform_edt(label_mask)
        prior[label_mask] = distance[label_mask].astype(np.float32)
    peak = float(prior.max())
    if peak > 0.0:
        prior /= peak
    return prior
