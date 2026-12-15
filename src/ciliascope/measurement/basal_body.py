"""Provisional basal-body suggestion from a centrosome-marker channel.

Validates the inputs and calls the recipe in
:func:`ciliascope.numerics.intensity.basal_body.diagnose_basal_body_channel`,
which thresholds local centrosome-marker signal around each cilium mask and
ranks the thresholded component centroids against the mask extremes under a
distance cap. The output is a candidate (row, col) point, a *predicted*
review record for the annotator, not reviewed basal-body truth; the
annotator accepts or corrects it. Inference post-processing
(:mod:`ciliascope.inference.postprocess.basal_body_suggestion`) calls it
with no Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.basal_body_recipes import BasalBodyRecipe
from ciliascope.contracts.validators import require_positive_float
from ciliascope.numerics.intensity.basal_body import (
    diagnose_basal_body_channel as _diagnose_basal_body_channel,
)


@dataclass(frozen=True)
class BasalBodyChannelCandidate:
    """Per-cilium basal-body (C02) suggestion with a diagnostic miss reason.

    Attributes
    ----------
    point : np.ndarray | None
        Suggested (row, col) point in full-image pixel coordinates, float64,
        or ``None`` when the recipe found no candidate.
    reason : str | None
        Miss code from :mod:`ciliascope.numerics.intensity.basal_body` when
        ``point`` is ``None``; ``None`` when a point was found.
    """

    point: np.ndarray | None
    reason: str | None = None


def compute_basal_body_channel(
    *,
    cilium_mask: np.ndarray,
    cilium_id: int,
    centrosome_channel: np.ndarray,
    pixel_size_um: float,
    max_distance_um: float,
    dilation_radius_px: int,
    recipe: BasalBodyRecipe,
) -> np.ndarray | None:
    """Return a candidate basal-body (C02) point for one cilium, or ``None``.

    Same computation as :func:`diagnose_basal_body_channel`, returning only
    the point. The point is a provisional suggestion, not reviewed
    basal-body truth.

    Parameters
    ----------
    cilium_mask : np.ndarray
        Instance-label image of the cilia.
    cilium_id : int
        Label of the cilium in ``cilium_mask``.
    centrosome_channel : np.ndarray
        Centrosome-marker channel, same shape as ``cilium_mask``.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    max_distance_um : float
        Largest distance, in micrometres, from the chosen centroid to the
        nearer cilium extreme.
    dilation_radius_px : int
        Disk radius, in pixels, of the search neighbourhood around the
        cilium.
    recipe : BasalBodyRecipe
        Per-marker support-fraction and component-size thresholds. The
        caller resolves it from the sample's channels with
        :func:`ciliascope.contracts.basal_body_recipes.resolve_basal_body_recipe`,
        so the recipe is always chosen explicitly.

    Returns
    -------
    np.ndarray | None
        The (row, col) point in full-image pixel coordinates, or ``None``.

    Raises
    ------
    ValueError, TypeError
        As :func:`diagnose_basal_body_channel`.
    """
    return diagnose_basal_body_channel(
        cilium_mask=cilium_mask,
        cilium_id=cilium_id,
        centrosome_channel=centrosome_channel,
        pixel_size_um=pixel_size_um,
        max_distance_um=max_distance_um,
        dilation_radius_px=dilation_radius_px,
        recipe=recipe,
    ).point


def diagnose_basal_body_channel(
    *,
    cilium_mask: np.ndarray,
    cilium_id: int,
    centrosome_channel: np.ndarray,
    pixel_size_um: float,
    max_distance_um: float,
    dilation_radius_px: int,
    recipe: BasalBodyRecipe,
) -> BasalBodyChannelCandidate:
    """Return a basal-body (C02) point or the reason none could be suggested.

    The recipe (disk dilation of the cilium footprint, Otsu thresholding
    over the positive neighbourhood intensities, connected-component
    labelling, half-peak support sizing, and distance-capped ranking
    against the cilium's principal-axis extremes) runs in
    :func:`ciliascope.numerics.intensity.basal_body.diagnose_basal_body_channel`.
    This function validates the inputs, converts the arrays and wraps the
    result; it adds no numerical logic.

    Parameters
    ----------
    cilium_mask : np.ndarray
        Instance-label image of the cilia; converted to int64.
    cilium_id : int
        Label of the cilium in ``cilium_mask``.
    centrosome_channel : np.ndarray
        Centrosome-marker channel, same shape as ``cilium_mask``. Widened to
        float64 before the call so the threshold and half-peak counts are
        computed at full precision.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    max_distance_um : float
        Largest distance, in micrometres, from the chosen centroid to the
        nearer cilium extreme.
    dilation_radius_px : int
        Disk radius, in pixels, of the search neighbourhood.
    recipe : BasalBodyRecipe
        Support fraction and minimum and maximum component support in
        pixels.

    Returns
    -------
    BasalBodyChannelCandidate
        The point, or ``None`` with the miss reason.

    Raises
    ------
    ValueError
        If the mask and channel shapes differ, if ``pixel_size_um`` or
        ``max_distance_um`` is not finite and positive, if
        ``dilation_radius_px`` is not a positive ``int`` (booleans are
        refused), or for any input the numerical recipe refuses.
    TypeError
        If ``pixel_size_um`` or ``max_distance_um`` is not a real number
        (strings and booleans included).
    """
    if cilium_mask.shape != centrosome_channel.shape:
        raise ValueError(
            "cilium_mask and centrosome_channel must share shape, got "
            f"{cilium_mask.shape} and {centrosome_channel.shape}"
        )
    require_positive_float(pixel_size_um, "pixel_size_um")
    require_positive_float(max_distance_um, "max_distance_um")
    if (
        isinstance(dilation_radius_px, bool)
        or not isinstance(dilation_radius_px, int)
        or dilation_radius_px <= 0
    ):
        raise ValueError(
            f"dilation_radius_px must be a positive integer, got {dilation_radius_px!r}"
        )

    result = _diagnose_basal_body_channel(
        np.ascontiguousarray(cilium_mask, dtype=np.int64),
        cilium_id,
        np.ascontiguousarray(centrosome_channel, dtype=np.float64),
        float(pixel_size_um),
        float(max_distance_um),
        dilation_radius_px,
        float(recipe.component_support_fraction),
        recipe.component_min_support_px,
        recipe.component_max_support_px,
    )
    point = result["point"]
    if point is None:
        return BasalBodyChannelCandidate(point=None, reason=result["reason"])
    return BasalBodyChannelCandidate(
        point=np.asarray(point, dtype=np.float64),
        reason=None,
    )


__all__ = [
    "BasalBodyChannelCandidate",
    "compute_basal_body_channel",
    "diagnose_basal_body_channel",
]
