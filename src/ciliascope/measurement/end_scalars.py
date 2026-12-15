"""One channel's base-to-tip and end-enrichment scalars along one cilium.

The segmentation channel's columns and every declared marker's are filled by
:func:`centerline_end_scalars`, so the two can differ only in the channel
sampled and in that channel's own local background.
"""

from __future__ import annotations

from numbers import Real

import numpy as np

from ciliascope.contracts.signal_scalars import (
    BACKGROUND_SUBTRACTED_RATIO_IDS,
    END_ENRICHMENT_RATIO_IDS,
    END_ENRICHMENT_REASON_CODES,
    END_ENRICHMENT_REASON_COLUMN,
    END_ENRICHMENT_REGION_IDS,
)
from ciliascope.numerics.intensity import end_enrichment
from ciliascope.numerics.intensity.base_to_tip import compute_base_to_tip_intensity_scalars
from ciliascope.numerics.intensity.end_enrichment import compute_end_enrichment_scalars

if (
    end_enrichment.END_ENRICHMENT_REGION_IDS != END_ENRICHMENT_REGION_IDS
    or end_enrichment.END_ENRICHMENT_RATIO_IDS != END_ENRICHMENT_RATIO_IDS
    or not set(end_enrichment.END_ENRICHMENT_REASON_CODES) <= set(END_ENRICHMENT_REASON_CODES)
):
    raise RuntimeError(
        "the end-enrichment reducer and the per-cilium column contract name "
        "different regions, ratios or blank reasons"
    )

BASE_WINDOW_MEAN_KEY = "base_mean_au"
TIP_WINDOW_MEAN_KEY = "tip_mean_au"

END_SCALAR_KEYS: tuple[str, ...] = (
    BASE_WINDOW_MEAN_KEY,
    TIP_WINDOW_MEAN_KEY,
    *BACKGROUND_SUBTRACTED_RATIO_IDS,
    *END_ENRICHMENT_REGION_IDS,
    END_ENRICHMENT_REASON_COLUMN,
)
"""Every key :func:`centerline_end_scalars` returns."""


def background_median_au(background: object) -> float | None:
    """The local background, in detector units, held by a background payload.

    ``background`` is the mapping of one channel's local-background scalars,
    or ``None`` when no background was taken. Returns ``None`` in that case
    and when the ring held no pixel, so the mapping carries no median.
    """

    if background is None:
        return None
    value = background["background_median_au"]  # type: ignore[index]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"background_median_au must be a real number, got {type(value).__name__}")
    return float(value)


def centerline_end_scalars(
    profile_au: np.ndarray,
    path_px: np.ndarray,
    pixel_size_um: float,
    *,
    endpoint_fraction: float,
    end_window_um: float,
    base_source: str,
    background_au: float | None,
) -> dict[str, object]:
    """Base and tip intensities and every background-subtracted end ratio of one channel.

    ``profile_au`` is the channel's intensity, in detector units, at each row
    of ``path_px``, the cilium's centerline in ``(row, col)`` pixels ordered
    base to tip. ``background_au`` is the channel's local background for this
    cilium, or ``None`` when there is none. ``endpoint_fraction`` sets the
    two fractional windows of the tip-to-base ratio and ``end_window_um`` the
    fixed windows, in micrometres, of the end-enrichment ratios.

    Returns the raw base-window and tip-window means, the tip-to-base ratio
    and end disparity on the background-subtracted signal
    (:func:`~ciliascope.numerics.intensity.base_to_tip.compute_base_to_tip_intensity_scalars`),
    and the four region values, three ratios and blank reason of
    :func:`~ciliascope.numerics.intensity.end_enrichment.compute_end_enrichment_scalars`,
    the reason under ``end_enrichment_reason_code``.
    """

    profile = np.asarray(profile_au, dtype=np.float64)
    path = np.asarray(path_px, dtype=np.float64)
    ends = compute_base_to_tip_intensity_scalars(
        profile, path, endpoint_fraction, base_source, background_au
    )
    enrichment = compute_end_enrichment_scalars(
        profile, path, float(pixel_size_um), background_au, end_window_um, base_source
    )
    scalars: dict[str, object] = {
        BASE_WINDOW_MEAN_KEY: ends["base_mean_au"],
        TIP_WINDOW_MEAN_KEY: ends["tip_mean_au"],
        "tip_to_base_ratio": ends["tip_to_base_ratio"],
        "intensity_end_disparity_ratio": ends["intensity_end_disparity_ratio"],
    }
    for key in (*END_ENRICHMENT_REGION_IDS, *END_ENRICHMENT_RATIO_IDS):
        scalars[key] = enrichment[key]
    scalars[END_ENRICHMENT_REASON_COLUMN] = enrichment["reason_code"]
    if set(scalars) != set(END_SCALAR_KEYS):
        raise RuntimeError(f"end scalar set {sorted(scalars)} does not match {END_SCALAR_KEYS}")
    return scalars


__all__ = [
    "BASE_WINDOW_MEAN_KEY",
    "END_SCALAR_KEYS",
    "TIP_WINDOW_MEAN_KEY",
    "background_median_au",
    "centerline_end_scalars",
]
