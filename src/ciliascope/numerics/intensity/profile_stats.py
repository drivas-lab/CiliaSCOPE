"""Per-cilium intensity-profile descriptors.

Reduces a 1-D intensity profile plus its 2-D path to the scalar quantities
that populate the per-cilium measurement CSV.
:func:`compute_intensity_profile_descriptors` computes the arclength once and
shares it across every descriptor, so one call yields the whole set for a
cilium.

Notes
-----
Profile values are in detector units (``_au``); arclength enters in pixels
for the dimensionless shape descriptors (spread, length fraction, window
means) and in micrometres, through
:func:`ciliascope.numerics.units.px_to_um`, for the moments reported in
micrometres.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import cumulative_chord_length
from ciliascope.numerics.summation import sequential_sum
from ciliascope.numerics.intensity.base_to_tip import (
    ZeroTotalLengthError,
    base_to_tip_scalars_from_arclength,
)
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um


def _fmax(a: float, b: float) -> float:
    """IEEE maxNum: the larger operand, or the other one when either is NaN."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


def _non_finite(operation: str) -> ValueError:
    return ValueError(f"{operation} produced a non-finite result")


def _arclength_integral(profile: np.ndarray, arclength_um: np.ndarray) -> float:
    """Trapezoid-rule line integral of I(s) ds over the sampled arclength.

    ``arclength_um`` holds the cumulative arclength of each sample in
    micrometres, so the result carries detector units times micrometres.

    Every interval is weighted by its own width. The sampler walks the
    centerline in whole-pixel steps and adds one final, shorter step at the
    curve's end; weighting that last interval like the others overstates the
    integral by up to one sample's worth, a relative error of order 1/n. A
    single-sample profile has no interval and integrates to the empty sum
    (``-0.0``).
    """
    areas = 0.5 * (profile[:-1] + profile[1:]) * (arclength_um[1:] - arclength_um[:-1])
    return sequential_sum(areas)


def _cv(profile: np.ndarray) -> float | None:
    """Population coefficient of variation sigma / |mu|; ``None`` when mu is zero."""
    n = float(profile.size)
    mean = sequential_sum(profile) / n
    if mean == 0.0:
        return None
    deviations = profile - mean
    variance = sequential_sum(deviations * deviations) / n
    return math.sqrt(variance) / abs(mean)


def _peak_count(profile: np.ndarray) -> int:
    """Strict interior local maxima: ``p[i] > p[i-1]`` and ``p[i] > p[i+1]``."""
    if profile.size < 3:
        return 0
    middle = profile[1:-1]
    return int(np.count_nonzero((middle > profile[:-2]) & (middle > profile[2:])))


def _ks_distance(profile: np.ndarray) -> float | None:
    """Kolmogorov-Smirnov distance from the uniform CDF.

    Treats the profile as a discrete distribution over its sample positions:
    ``F_emp(i) = cumsum(profile)[i] / total``, ``F_unif(i) = (i + 1) / n``.
    Returns ``max |F_emp - F_unif|``; ``None`` when the total is zero.
    """
    n = profile.size
    total = sequential_sum(profile)
    if total == 0.0:
        return None
    cumsum = 0.0
    max_gap = 0.0
    for i, value in enumerate(profile.tolist()):
        cumsum += value
        gap = abs(cumsum / total - float(i + 1) / float(n))
        if gap > max_gap:
            max_gap = gap
    return max_gap


def _roughness_pair(profile: np.ndarray) -> tuple[float | None, float | None]:
    """``(mean|D| / mu, std_pop(D) / mu)`` with ``D`` the first differences.

    The population standard deviation is two-pass (mean first, then the sum of
    squared deviations), the numerically stable form ``np.std`` uses.
    """
    n = profile.size
    if n < 2:
        return None, None
    mean_intensity = sequential_sum(profile) / float(n)
    if mean_intensity == 0.0:
        return None, None
    nd = float(n - 1)
    diffs = (profile[1:] - profile[:-1]).tolist()
    sum_abs = 0.0
    sum_diff = 0.0
    for d in diffs:
        sum_abs += abs(d)
        sum_diff += d
    mfd = (sum_abs / nd) / mean_intensity
    mean_diff = sum_diff / nd
    var_sum = 0.0
    for d in diffs:
        dev = d - mean_diff
        var_sum += dev * dev
    snc = math.sqrt(_fmax(var_sum / nd, 0.0)) / mean_intensity
    return mfd, snc


def _spatial_spread(bg_subtracted: np.ndarray, arclength: list[float]) -> float | None:
    """Piecewise-linear intensity-weighted spatial spread sigma_s / L.

    ``bg_subtracted`` is the background-subtracted profile; negative residuals
    are clipped to zero. The moment formulas are exact integrals of a
    piecewise-linear weight over each segment ``[s_i, s_{i+1}]``::

        mass_i   = h (y0 + y1) / 2
        first_i  = h^2 (y0/6 + y1/3)     (local 1st moment within segment)
        second_i = h^3 (y0/12 + y1/4)    (local 2nd moment within segment)

    derived from the integral over ``[0, h]`` of ``t^k [y0 + (y1 - y0) t / h] dt``
    for ``k`` in ``{0, 1, 2}``.
    """
    n = bg_subtracted.size
    signal_array = np.where(bg_subtracted > 0.0, bg_subtracted, 0.0)
    if sequential_sum(signal_array) == 0.0:
        return None
    total_length = arclength[n - 1] - arclength[0]
    if total_length == 0.0:
        return 0.0
    signal = signal_array.tolist()
    mass = 0.0
    first_moment_sum = 0.0
    second_moment_sum = 0.0
    for i in range(n - 1):
        h = arclength[i + 1] - arclength[i]
        y0 = signal[i]
        y1 = signal[i + 1]
        s0 = arclength[i]
        seg_mass = h * (y0 + y1) / 2.0
        first_local = h * h * (y0 / 6.0 + y1 / 3.0)
        second_local = h * h * h * (y0 / 12.0 + y1 / 4.0)
        mass += seg_mass
        first_moment_sum += s0 * seg_mass + first_local
        second_moment_sum += s0 * s0 * seg_mass + 2.0 * s0 * first_local + second_local
    if mass == 0.0:
        return None
    mean_s = first_moment_sum / mass
    variance = _fmax(second_moment_sum / mass - mean_s * mean_s, 0.0)
    return math.sqrt(variance) / total_length


def _length_fraction(profile: list[float], background: float, arclength: list[float]) -> float:
    """Fraction of arclength where the profile is strictly above background.

    Treats the profile as piecewise-linear and adds the exact sub-span on the
    above side of each threshold crossing.
    """
    n = len(profile)
    total_length = arclength[n - 1] - arclength[0]
    if total_length <= 0.0:
        return 0.0
    above_length = 0.0
    for i in range(n - 1):
        span = arclength[i + 1] - arclength[i]
        if span == 0.0:
            continue
        left = profile[i]
        right = profile[i + 1]
        left_above = left > background
        right_above = right > background
        if left_above and right_above:
            above_length += span
        elif left_above != right_above:
            crossing = (background - left) / (right - left)
            if left_above:
                above_length += span * crossing
            else:
                above_length += span * (1.0 - crossing)
    return above_length / total_length


def _first_moment(profile: np.ndarray, arclength_um: np.ndarray) -> float | None:
    """Intensity-weighted centroid of arclength, ``sum(I_i s_i) / sum(I_i)``."""
    total = sequential_sum(profile)
    if total == 0.0:
        return None
    return sequential_sum(profile * arclength_um) / total


def _skewness(profile: np.ndarray, arclength_um: np.ndarray) -> tuple[float, float] | None:
    """Skewness g1 of the intensity-weighted arclength distribution.

    The profile defines a discrete distribution over the sample arclengths
    ``s_i`` with weights ``w_i = p_i / sum(p)``. With weighted mean
    ``mu = sum(w_i s_i)`` and weighted central moments
    ``m_k = sum(w_i (s_i - mu)^k)``, the returned value is the Fisher-Pearson
    moment coefficient ``g1 = m3 / m2^(3/2)`` of that distribution, as the
    pair ``(|g1|, g1)``.

    No small-sample correction is applied. Corrections such as
    ``sqrt(n (n - 1)) / (n - 2)`` estimate the skewness of a population from
    ``n`` independent draws; here the samples are a deterministic arclength
    grid weighted by intensity, so ``n`` is the resampling density of the
    centerline, and a correction in ``n`` would make the value depend on how
    finely the path was sampled rather than on how the intensity is
    distributed along it. For the same reason there is no minimum sample
    count: ``g1`` is defined for any profile whose weighted variance is
    positive, including a two-sample profile with weight at both positions,
    and a one-sample profile has zero variance.

    Returns ``None`` when the total weight is zero or the weighted variance
    ``m2`` is not positive, as for a single occupied position (a point mass,
    whose skewness is undefined).
    """
    total = sequential_sum(profile)
    if total == 0.0:
        return None
    mu = sequential_sum((profile / total) * arclength_um)
    m2 = 0.0
    m3 = 0.0
    for p, s in zip(profile.tolist(), arclength_um.tolist()):
        w = p / total
        dev = s - mu
        m2 += w * dev * dev
        m3 += w * dev * dev * dev
    if not m2 > 0.0:
        return None
    # m2**1.5 underflows to zero for a positive m2 below about 1e-205, where
    # the ratio is as undefined as for a zero variance.
    try:
        scale = m2**1.5
    except OverflowError as exc:
        raise _non_finite("skewness scale") from exc
    if not scale > 0.0:
        return None
    signed = m3 / scale
    return abs(signed), signed


# Overflow to infinity is checked explicitly where the definition rejects it;
# numpy's floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def compute_intensity_profile_descriptors(
    profile,
    path,
    pixel_size_um: float,
    background_au: float | None,
    endpoint_fraction: float | None,
) -> dict:
    """Scalar descriptors of one intensity profile along its centerline.

    Parameters
    ----------
    profile
        1-D float64 array of intensities in detector units, one per row of
        ``path``.
    path
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates ordered
        from base to tip.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    background_au : float or None
        Finite local background, or ``None``; enables the
        background-referenced descriptors.
    endpoint_fraction : float or None
        In ``(0, 0.5]``, or ``None``; enables the raw base and tip window
        means. Their ratio is not a descriptor of the profile alone: it is
        taken on the signal above the cilium's local background, by
        :func:`ciliascope.numerics.intensity.base_to_tip.compute_base_to_tip_intensity_scalars`.

    Returns
    -------
    dict
        ``centerline_mean_au`` (left-to-right sum over the samples divided by
        their count), ``centerline_integrated_au_um`` (trapezoid line
        integral, detector units times micrometres), ``cv``, ``peak_count``,
        ``ks_distance_from_uniform``, ``roughness_first_difference``,
        ``roughness_shot_noise``, ``total_length_um``,
        ``first_moment_um_from_base``, ``centroid_offset_um`` (the first
        moment minus half the total length), ``skewness_magnitude``,
        ``skewness_signed``, ``base_mean_au``, ``tip_mean_au``,
        ``spatial_spread_normalized``, ``length_fraction_above_background``,
        ``intensity_over_background_mean`` and
        ``intensity_over_background_max`` (the profile mean and maximum over
        the background, ``None`` when the background is zero). Each
        descriptor's definition is on the private helper that computes it.

        Every value is a finite number or ``None``; a descriptor whose
        definition divides by a zero total or needs more samples than the
        profile has is ``None``. ``ks_distance_from_uniform``,
        ``first_moment_um_from_base``, ``centroid_offset_um`` and the two
        skewness values read the profile as a distribution of intensity
        along the path, so they are ``None`` when any sample is negative, as
        it can be in a background-subtracted or offset-corrected image:
        negative weights define no distribution, and the moments computed
        from them are not moments of anything.

    Raises
    ------
    TypeError
        If ``profile`` is not a 1-D float64 array or ``path`` not a 2-D
        float64 array.
    ValueError
        On an invalid pixel size, an empty or non-finite profile, a
        profile/path length mismatch, a non-finite background, an endpoint
        fraction outside ``(0, 0.5]``, an invalid path, or a non-finite
        result.
    """
    if not (isinstance(profile, np.ndarray) and profile.ndim == 1 and profile.dtype == np.float64):
        raise TypeError("profile must be a 1-D float64 numpy.ndarray")
    if not (isinstance(path, np.ndarray) and path.ndim == 2 and path.dtype == np.float64):
        raise TypeError("path must be a 2-D float64 numpy.ndarray")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    if background_au is not None:
        background_au = float(background_au)
    if endpoint_fraction is not None:
        endpoint_fraction = float(endpoint_fraction)

    n = profile.size
    if n == 0:
        raise ValueError("intensity profile is empty")
    if n != path.shape[0]:
        raise ValueError(f"profile length {n} does not match path row count {path.shape[0]}")
    bad = np.flatnonzero(~np.isfinite(profile))
    if bad.size:
        raise ValueError(f"profile contains a non-finite value at index {int(bad[0])}")
    if background_au is not None and not math.isfinite(background_au):
        raise ValueError("background_au must be finite")
    if endpoint_fraction is not None and (
        not math.isfinite(endpoint_fraction) or endpoint_fraction <= 0.0 or endpoint_fraction > 0.5
    ):
        raise ValueError(
            f"endpoint_fraction must be in (0.0, 0.5], got {float_text(endpoint_fraction)}"
        )

    # Arclength, computed once and shared across all descriptors.
    arclength_px = cumulative_chord_length(path)
    arclength_um = px_to_um(arclength_px, pixel_size_um)
    arclength_px_list = arclength_px.tolist()
    total_length_um = float(arclength_um[n - 1])
    total_length_px = arclength_px_list[n - 1]

    # Profile-only descriptors. The mean reduces the already-validated finite
    # samples of a non-empty profile, so it cannot be undefined.
    centerline_mean_au = sequential_sum(profile) / float(n)
    centerline_integrated_au_um = _arclength_integral(profile, arclength_um)
    cv = _cv(profile)
    peaks = _peak_count(profile)
    defines_distribution = not bool(np.any(profile < 0.0))
    ks = _ks_distance(profile) if defines_distribution else None
    rough_fd, rough_sn = _roughness_pair(profile)

    # Arclength-dependent descriptors.
    first_moment = _first_moment(profile, arclength_um) if defines_distribution else None
    centroid = None if first_moment is None else first_moment - total_length_um / 2.0
    skew = _skewness(profile, arclength_um) if defines_distribution else None
    skew_mag, skew_signed = (None, None) if skew is None else skew

    # Endpoint-fraction-dependent descriptors.
    base_mean = tip_mean = None
    if endpoint_fraction is not None:
        try:
            ends = base_to_tip_scalars_from_arclength(
                profile, arclength_px, endpoint_fraction, "nucleus", None
            )
        except ZeroTotalLengthError:
            pass
        else:
            base_mean = ends["base_mean_au"]
            tip_mean = ends["tip_mean_au"]

    # Background-dependent descriptors.
    spread = length_fraction = iob_mean = iob_max = None
    if background_au is not None:
        bg = background_au
        bg_sub = profile - bg
        if n >= 2 and total_length_px > 0.0:
            spread = _spatial_spread(bg_sub, arclength_px_list)
        elif n == 1:
            spread = 0.0 if _fmax(float(bg_sub[0]), 0.0) > 0.0 else None
        if n >= 2 and total_length_px > 0.0:
            length_fraction = _length_fraction(profile.tolist(), bg, arclength_px_list)
        else:
            length_fraction = 0.0
        if bg != 0.0:
            mean_p = sequential_sum(profile) / float(n)
            max_p = -math.inf
            for value in profile.tolist():
                max_p = _fmax(max_p, value)
            iob_mean = mean_p / bg
            iob_max = max_p / bg

    descriptors = {
        "centerline_mean_au": centerline_mean_au,
        "centerline_integrated_au_um": centerline_integrated_au_um,
        "cv": cv,
        "peak_count": peaks,
        "ks_distance_from_uniform": ks,
        "roughness_first_difference": rough_fd,
        "roughness_shot_noise": rough_sn,
        "total_length_um": total_length_um,
        "first_moment_um_from_base": first_moment,
        "centroid_offset_um": centroid,
        "skewness_magnitude": skew_mag,
        "skewness_signed": skew_signed,
        "base_mean_au": base_mean,
        "tip_mean_au": tip_mean,
        "spatial_spread_normalized": spread,
        "length_fraction_above_background": length_fraction,
        "intensity_over_background_mean": iob_mean,
        "intensity_over_background_max": iob_max,
    }
    # Every descriptor is a finite number or None; an overflow anywhere in
    # the arithmetic above surfaces here under the name of the output it
    # would have corrupted.
    for key, value in descriptors.items():
        if value is not None and not math.isfinite(value):
            raise _non_finite(key)
    return descriptors
