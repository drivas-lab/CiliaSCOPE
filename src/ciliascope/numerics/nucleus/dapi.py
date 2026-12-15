"""DAPI intensity reductions over an accepted nucleus mask."""

from __future__ import annotations

import math

from ciliascope.numerics.intensity.within_mask import compute_intensity_within_mask_scalars

__all__ = ["compute_nucleus_dapi_scalars"]


def compute_nucleus_dapi_scalars(image, mask) -> dict:
    """Integrated and mean DAPI signal of one nucleus, and its coefficient of variation.

    Parameters
    ----------
    image
        The DAPI channel, 2-D float32 or float64 in detector units.
    mask
        The nucleus's boolean mask of the same shape.

    Returns
    -------
    dict
        ``integrated_dapi_au`` (sum over the foreground pixels),
        ``nucleus_mean_dapi_au`` and ``dapi_cv_within_nucleus``, the
        population standard deviation over the mean. The coefficient of
        variation is ``None`` when the mean is not positive, where a ratio to
        it has no meaning as a relative spread.

    Raises
    ------
    TypeError, ValueError
        As
        :func:`ciliascope.numerics.intensity.within_mask.compute_intensity_within_mask_scalars`;
        also ``ValueError`` when the coefficient of variation is not finite.
    """
    scalars = compute_intensity_within_mask_scalars(image, mask)
    mean = scalars["mean_intensity_within_mask_au"]
    cv = None
    if mean > 0.0:
        cv = scalars["std_intensity_within_mask_au"] / mean
        if not math.isfinite(cv):
            raise ValueError(
                "DAPI coefficient of variation within nucleus produced a non-finite value"
            )
    return {
        "integrated_dapi_au": scalars["integrated_intensity_au"],
        "nucleus_mean_dapi_au": mean,
        "dapi_cv_within_nucleus": cv,
    }
