"""Per-object intensity reductions over the foreground pixels of a mask.

The reducer consumes exactly the foreground pixels of a binary mask in one
image channel; it never reads an image value outside the mask, so a
non-finite background pixel does not affect the result.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.intensity.profile import float_image
from ciliascope.numerics.intensity.saturation import ChannelClipping


def _non_finite(operation: str) -> ValueError:
    return ValueError(f"{operation} produced a non-finite value")


def top_decile_tail_mean(values: np.ndarray) -> float:
    """Exact upper-decile (top-10%) tail mean of the foreground intensities.

    Parameters
    ----------
    values : numpy.ndarray
        1-D array of foreground intensities.

    Returns
    -------
    float
        The empirical tail mean at alpha = 1/10; ``nan`` for an empty array.
        For ``N < 10`` it is the brightest value (``k = 0``, boundary term
        alone), so it is well-defined for every non-empty mask.

    Notes
    -----
    "Mean intensity of the brightest 10% of voxels" has no unique value when
    the voxel count ``N`` is not a multiple of ten, because ``0.1 * N`` is then
    a non-integer number of samples and rounding it (floor, ceiling, or
    nearest) is an arbitrary convention. The well-defined quantity is the
    empirical alpha-tail mean at alpha = 1/10: the average of exactly the top
    ``0.1 * N`` of the mass, with the boundary order statistic carrying the
    leftover fractional weight. This is Definition 2.6 of [1]_, applied to the
    empirical distribution of the foreground voxels.

    With ``k = floor(N / 10)`` fully weighted brightest samples and the
    boundary weight ``r = N mod 10`` (out of ten), the exact tail mean is
    ``(sum(top k) + (r / 10) * u_{k+1}) / (N / 10)``. Clearing the tenths gives
    the integer-coefficient form used here, which needs a single final
    division and no floating-point floor::

        (10 * sum(top k) + r * u_{k+1}) / N

    The brightest ``k`` values are summed in ascending order, ``10 * u`` added
    one term at a time starting from ``0.0``, and the boundary term is added
    last; any other order would shift the IEEE-754 result in the last place.

    References
    ----------
    .. [1] Acerbi and Tasche, "On the coherence of Expected Shortfall",
       Journal of Banking and Finance 26 (2002) 1487-1503.
    """
    n = values.size
    if n == 0:
        return math.nan
    full_weight_count = n // 10
    boundary_weight = n % 10
    ordered = np.sort(values, kind="stable")
    tail = ordered[n - full_weight_count :]
    weighted_sum = 0.0
    for value in tail.tolist():
        weighted_sum += 10.0 * value
    if boundary_weight > 0:
        weighted_sum += float(boundary_weight) * float(ordered[n - full_weight_count - 1])
    return weighted_sum / float(n)


def median_of_values(values: np.ndarray) -> float:
    """Median of a non-empty set of finite values.

    Parameters
    ----------
    values : numpy.ndarray
        1-D array of finite values.

    Returns
    -------
    float
        The middle order statistic for an odd count; for an even count the
        mean of the two middle order statistics, the usual sample median;
        ``nan`` for an empty array.

    Notes
    -----
    The even-count mean is formed as ``lower + (upper - lower) / 2``.
    Detector counts are integers, so that mean is exact.
    """
    n = values.size
    if n == 0:
        return math.nan
    ordered = np.sort(values, kind="stable")
    upper = float(ordered[n // 2])
    if n % 2 == 1:
        return upper
    lower = float(ordered[n // 2 - 1])
    return lower + (upper - lower) / 2.0


def _foreground_values(image, mask) -> np.ndarray:
    """Validate the image and mask, then widen foreground values in raster order."""
    if not (isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.dtype == np.bool_):
        raise TypeError("mask must be a bool numpy.ndarray with shape (H, W)")
    image = float_image(image)
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("intensity image has zero extent")
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("intensity mask has zero extent")
    if image.shape != mask.shape:
        raise ValueError(
            f"image shape ({image.shape[0]}, {image.shape[1]}) does not match mask shape "
            f"({mask.shape[0]}, {mask.shape[1]})"
        )

    # Raster order, as the mask is scanned row by row.
    rows, cols = np.nonzero(mask)
    values = image[rows, cols]
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        index = int(bad[0])
        raise ValueError(
            f"foreground intensity at row {int(rows[index])}, col {int(cols[index])} is "
            f"non-finite: {float_text(float(values[index]))}"
        )
    if values.size == 0:
        raise ValueError("intensity mask contains no foreground pixels")
    return values


def _sum_and_mean(values: np.ndarray) -> tuple[float, float]:
    """Sum validated foreground values left to right from positive zero."""
    running = np.cumsum(values)
    if not np.all(np.isfinite(running)):
        raise _non_finite("integrated intensity within mask")
    integrated = float(running[-1]) + 0.0
    count = float(values.size)
    mean = integrated / count
    if not math.isfinite(mean):
        raise _non_finite("mean intensity within mask")
    return integrated, mean


@np.errstate(over="ignore", invalid="ignore")
def mean_intensity_within_mask(image, mask) -> float:
    """Float64 raster-order mean of the boolean foreground of a 2-D image.

    Parameters
    ----------
    image
        2-D float32 or float64 image in detector units.
    mask : numpy.ndarray
        2-D boolean mask of the same shape.

    Returns
    -------
    float
        Mean of the foreground values. Background values are not read.

    Raises
    ------
    TypeError
        For a mask that is not a 2-D boolean array.
    ValueError
        For an image that is not a 2-D float32 or float64 array, an empty
        image or mask, incompatible shapes, empty foreground, non-finite
        foreground, or arithmetic overflow.

    Notes
    -----
    Float32 detector values are widened to float64, then summed left to right
    in raster order from positive zero and divided by the count; the sum is
    the one :func:`compute_intensity_within_mask_scalars` reports.
    """
    _, mean = _sum_and_mean(_foreground_values(image, mask))
    return mean


# Overflow to infinity is checked explicitly where the definition rejects it;
# numpy's floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def compute_intensity_within_mask_scalars(image, mask) -> dict:
    """Magnitude reductions of one channel over the foreground pixels of a mask.

    Parameters
    ----------
    image
        2-D float32 or float64 array in detector units.
    mask
        2-D boolean array of the same shape.

    Returns
    -------
    dict
        ``min_intensity_within_mask_au``, ``max_intensity_within_mask_au``,
        ``integrated_intensity_au`` (sum over foreground pixels, left to right
        in raster order), ``mean_intensity_within_mask_au``,
        ``median_intensity_within_mask_au`` (:func:`median_of_values`),
        ``std_intensity_within_mask_au`` (population, two-pass: squared
        deviations from the mean summed left to right, divided by the count)
        and ``top_10pct_mean_intensity_au`` (:func:`top_decile_tail_mean`).

    Raises
    ------
    TypeError
        For a mask that is not a 2-D boolean array.
    ValueError
        For an image that is not a 2-D float32 or float64 array; on an empty
        image or mask, a shape mismatch, a mask without
        foreground, a non-finite foreground intensity, or a reduction that
        overflows.
    """
    values = _foreground_values(image, mask)
    # Every value is finite, so the extrema are finite by construction.
    minimum = float(values.min())
    maximum = float(values.max())
    integrated, mean = _sum_and_mean(values)
    count = float(values.size)

    deviations = values - mean
    variance_running = np.cumsum(deviations * deviations)
    if not np.all(np.isfinite(variance_running)):
        raise _non_finite("intensity variance within mask")
    std = math.sqrt((float(variance_running[-1]) + 0.0) / count)
    if not math.isfinite(std):
        raise _non_finite("intensity standard deviation within mask")

    tail_mean = top_decile_tail_mean(values)
    if not math.isfinite(tail_mean):
        raise _non_finite("top-decile tail-mean intensity within mask")

    median = median_of_values(values)
    if not math.isfinite(median):
        raise _non_finite("median intensity within mask")

    return {
        "min_intensity_within_mask_au": minimum,
        "max_intensity_within_mask_au": maximum,
        "integrated_intensity_au": integrated,
        "mean_intensity_within_mask_au": mean,
        "median_intensity_within_mask_au": median,
        "std_intensity_within_mask_au": std,
        "top_10pct_mean_intensity_au": tail_mean,
    }


def saturated_pixel_fraction_within_mask(image, mask, saturation_level_au: float) -> float:
    """Fraction of a mask's foreground pixels that sit at the channel's clip value.

    A pixel at the clip value was clipped: its true intensity is unknown and
    at least the ceiling, so every mean, sum and maximum over a mask
    containing such pixels is a lower bound. The fraction says how much of
    the mask that applies to.

    Parameters
    ----------
    image
        2-D float32 or float64 image.
    mask
        2-D boolean mask of the same shape.
    saturation_level_au : float
        The value the channel clips at, in the image's own units: the
        largest it could record.

    Returns
    -------
    float
        Foreground pixels exactly equal to ``saturation_level_au`` over all
        foreground pixels, in ``[0, 1]``.

    Raises
    ------
    TypeError
        As :func:`compute_intensity_within_mask_scalars`.
    ValueError
        For a ceiling that is not a positive finite number, the image and
        mask faults :func:`compute_intensity_within_mask_scalars` refuses, or
        a foreground value above ``saturation_level_au``: that contradicts the
        stated ceiling, and a fraction counted against a wrong ceiling would
        report clipped pixels as unclipped.
    """
    level = float(saturation_level_au)
    if not (math.isfinite(level) and level > 0.0):
        raise ValueError(
            f"saturation_level_au must be a positive finite number, got {float_text(level)}"
        )
    values = _foreground_values(image, mask)
    brightest = float(values.max())
    if brightest > level:
        raise ValueError(
            f"foreground intensity {float_text(brightest)} exceeds the stated saturation "
            f"level {float_text(level)}"
        )
    return float(np.count_nonzero(values == level)) / float(values.size)


def compute_intensity_within_mask_scalars_with_saturation(
    image, mask, channel_clipping: ChannelClipping | None
) -> dict:
    """The within-mask reductions together with how much of the mask clipped.

    Parameters
    ----------
    image
        2-D float32 or float64 image.
    mask
        2-D boolean mask of the same shape.
    channel_clipping : ChannelClipping or None
        The verdict
        :func:`ciliascope.numerics.intensity.saturation.detect_channel_clipping`
        reached for the whole channel in this field.

    Returns
    -------
    dict
        The keys of :func:`compute_intensity_within_mask_scalars` plus
        ``saturation_level_au`` and ``saturated_pixel_fraction_within_mask``:

        * clipped at a value: that value and the share of the mask's pixels
          at it;
        * not clipped: no level (``None``) and a fraction of exactly zero,
          since no pixel of the channel sits on a clip;
        * ``channel_clipping`` is ``None``, the channel too sparse in values
          to judge: both ``None``, never zero, since an untested channel is
          not evidence that nothing clipped.

    Raises
    ------
    TypeError, ValueError
        As :func:`compute_intensity_within_mask_scalars` and
        :func:`saturated_pixel_fraction_within_mask`.
    """
    scalars = compute_intensity_within_mask_scalars(image, mask)
    if channel_clipping is None:
        scalars["saturation_level_au"] = None
        scalars["saturated_pixel_fraction_within_mask"] = None
        return scalars
    if channel_clipping.level_au is None:
        scalars["saturation_level_au"] = None
        scalars["saturated_pixel_fraction_within_mask"] = 0.0
        return scalars
    scalars["saturation_level_au"] = float(channel_clipping.level_au)
    scalars["saturated_pixel_fraction_within_mask"] = saturated_pixel_fraction_within_mask(
        image, mask, channel_clipping.level_au
    )
    return scalars
