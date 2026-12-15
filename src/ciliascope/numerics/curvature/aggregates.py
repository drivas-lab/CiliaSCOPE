"""Per-cilium curvature aggregate scalars.

Reduces an already-computed signed curvature profile (per micrometre),
aligned to its arclength coordinates (micrometres), into the scalar columns
of the per-cilium table. Integral quantities keep their dimensional meaning:
total turning is in radians, bending energy in inverse micrometres.

Running sums are accumulated left to right
(:func:`~ciliascope.numerics.summation.sequential_sum` or a plain loop), never
pairwise, so the reported integrals are reproducible to the bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics._text import float_text
from ciliascope.numerics.summation import sequential_sum
from ciliascope.numerics.units import (
    validate_finite_profile,
    validate_finite_um,
    validate_pixel_size_um,
)

DEFAULT_TRIM_FRACTION_PER_END = 0.05
"""Fraction of the profile's arclength dropped from each end before the
interior scalars are reduced. The dropped length is never less than one pixel
or the caller's noise floor, and it comes on top of whatever the estimator
already left out at each end.

This fraction is a trimming convention. The physical extent of an end
effect varies. The estimates below come from running the registered
estimators on rasterized centerlines of known curvature at 0.05 to
1.00 um/px and lengths of 1 to 10 um. See
:data:`DEFAULT_TAIL_TRIM_FRACTION_PER_END` for the panel of curves.
The packaged curvature profiles use the B-spline estimator.

- The fit has few pieces: the median number of interior knots is zero on
  paths under 50 pixels, one from 50 to 100 and two from 100 to 250. On
  circular arcs that turn more than one radian (paths of 25 pixels or more)
  it overestimates curvature across the outer quarter at each end, by 7 to 17
  percent at the worst point, and underestimates it by under 8 percent at the
  middle, so no trim near 0.05 removes the end bias.
- The interior median does not need it removed: on paths of 25 pixels or more
  its 90th-percentile error stays within 2 percent of its value at 0.05 for
  every trim from none to 0.30.
- Against their true value over the same interior, the robust maximum's error
  falls as the fraction rises (to 0.34 to 0.39 of its value at 0.05 by 0.30)
  while the interquartile range's rises (to 1.7 to 1.8 times). Against the
  whole cilium, which is what those columns report, see
  :data:`DEFAULT_TAIL_TRIM_FRACTION_PER_END`.
- For profiles shorter than 20 pixels the one-pixel floor sets the trim and
  this fraction has no effect.
"""

DEFAULT_TAIL_TRIM_FRACTION_PER_END = 0.05
"""Fraction of the profile's arclength dropped from each end before the
interquartile range, the 95th percentile (the robust maximum) and the 99th
percentile of |curvature| are taken. The dropped length is floored like
:data:`DEFAULT_TRIM_FRACTION_PER_END`, and it is never so long that the
interior these three cover falls below the minimum interior arclength, so a
cilium whose median is reported has them reported too. The value equals
:data:`DEFAULT_TRIM_FRACTION_PER_END`, so by default the three are taken over
the median's interior.

A reader takes these columns to describe the whole cilium, including a bend
at its tip or just above its base, so the fraction is selected against the
true value over the whole centerline. In the characterization described on
:data:`DEFAULT_TRIM_FRACTION_PER_END`, the panel holds eight kinds of
centerline: a straight segment; circular arcs of radius 0.5 to 10 um;
clothoids whose curvature rises linearly to the tip and falls linearly from
the base; a hooked tip and a bend just above the base, each an arc of radius
1 or 0.5 um over the outer or inner 15 percent of the length; and an arc over
half the length joined to a straight half, in both orders. Each candidate
fraction from 0.05 to 0.45 is scored, for the packaged B-spline estimator on
every profile whose median is reported, by the 90th-percentile error of each
scalar with every kind weighted equally. The fraction is selected by a stated
criterion: the smallest candidate whose error is within 5 percent of the
smallest any candidate reaches, on both centerline routes. The 5 percent is a
convention that prefers the lighter trim where the error is flat. Applied to
each scalar separately, the criterion selects 0.05, no trim beyond the
median's, for all three, so they share this one constant.

- A heavier trim removes the fit's end overestimate on arcs but also the true
  curvature of a bend near an end: at 0.20 the 90th-percentile error is 1.38
  to 1.39 times its value at 0.05 for the interquartile range, 1.21 to 1.27
  for the 95th and 1.28 to 1.59 for the 99th percentile, and at 0.35 it is
  larger again for all three.
- The trim does not let the estimator resolve a tight bend at an end. On
  hooked tips and basal bends the 90th-percentile error of the 95th
  percentile is at least five times its value on arcs at every candidate
  fraction: the B-spline fit smooths such a bend whatever the trim.
"""

DEFAULT_MINIMUM_INTERIOR_ARCLENGTH_UM = 0.5
"""Interior arclength in micrometres below which the interior scalars are
refused (``below_min_arclength``) instead of reported.

The value sits at the accuracy limit that point noise places on any
curvature estimate. Fitting the exact circle to N points spaced one pixel
apart, each displaced perpendicular to the curve with standard deviation
sigma, gives curvature to a relative standard error eps only once
N = 2 (sigma R / eps)^0.4, and no general smoother does better on the same
points. With the quantization noise sigma = sqrt(1/12) px of a rasterized
centerline, an interior of 0.5 um at 0.09 um/px reaches eps = 1/3 for
curvature of 0.75 per um and above. Utcke takes one third as the error at
which even the sign of curvature is unreliable in the worst case, so the
floor admits medians at that limit and not better. Because the required
length grows as R^0.4, no single floor gives one accuracy at every
curvature. The bound is Eq. 18 of:

cite-id: utcke-2003-curvature-error-bounds
Utcke 2003, Eq. 18, "Error-Bounds on Curvature Estimation".

The packaged estimator's measured error agrees with that limit: a normal
error of standard deviation one third has its 90th percentile of absolute
error near 55 percent, and the figure measured just above the floor, below,
is 45 to 60 percent. In the
characterization described on :data:`DEFAULT_TRIM_FRACTION_PER_END` the
error of the interior median falls steadily as the interior lengthens and
has no knee that singles a value out. With the B-spline
estimator on circular arcs of 0.1 to 2 per um, the 90th-percentile error
relative to the true curvature is 80 to 110 percent for interiors under 0.5
um, 45 to 60 percent from 0.5 to 1 um, 15 to 35 percent from 1 to 2 um, 7 to
14 percent from 2 to 4 um and under 5 percent beyond, at 0.05 to 0.20 um/px.
The floor refuses interiors whose median is uninformative and still admits
medians off by half in one cilium in ten. It is in micrometres because that
error agrees within a factor of two across those pixel sizes at a given
interior length in micrometres, and differs by more than that at a given
length in pixels. At 0.09 um/px it refuses cilia of 1.0 um and reports at
least 95 percent of those 1.5 um and longer.
"""

REFUSED_REASON_OK = "ok"
REFUSED_REASON_BELOW_MIN_ARCLENGTH = "below_min_arclength"

_QUANTILE_BISECTION_STEPS = 80
"""Bisection steps for an arclength quantile of |curvature|. Each step halves
the bracket ``[0, max |kappa|]``, so after 80 halvings the quantile is known to
within ``2**-80`` (about ``8e-25``) of the largest curvature on the path. That
is below the spacing of doubles at the quantile unless the quantile is more
than about ``2**28`` times smaller than that maximum, as for a nearly straight
profile with one sharp bend, where it is still within ``8e-25`` of the
maximum in absolute terms."""

_SCALAR_KEYS = (
    "curvature_interior_arclength_um",
    "curvature_interior_median_per_um",
    "curvature_interior_iqr_per_um",
    "curvature_robust_max_per_um",
    "curvature_p99_per_um",
    "curvature_sign_changes",
    "curvature_signed_mean_per_um",
    "total_turning_rad",
    "bending_energy_per_um",
)


@dataclass(frozen=True)
class CurvatureTrimPolicy:
    """Policy controlling the interior curvature slice.

    Attributes
    ----------
    trim_fraction_per_end : float
        Fraction of the profile's arclength trimmed from each end for every
        scalar except the interquartile range and the 95th and 99th
        percentiles; ``minimum_interior_arclength_um`` is checked against
        this interior. Finite and in ``[0, 0.5)``.
    tail_trim_fraction_per_end : float
        The same fraction for the interquartile range and the 95th and 99th
        percentiles. Finite and in ``[0, 0.5)``.
    minimum_interior_arclength_um : float
        Interior arclength in micrometres below which the scalars are
        refused; finite and non-negative.
    trim_pixel_floor : bool
        Keep every end trim at least one pixel long, the rule every
        measurement uses. ``False`` lets a zero fraction reduce the whole
        profile, which the trim-fraction characterization needs for its
        untrimmed reference row. The noise floor applies either way.
    """

    trim_fraction_per_end: float = DEFAULT_TRIM_FRACTION_PER_END
    tail_trim_fraction_per_end: float = DEFAULT_TAIL_TRIM_FRACTION_PER_END
    minimum_interior_arclength_um: float = DEFAULT_MINIMUM_INTERIOR_ARCLENGTH_UM
    trim_pixel_floor: bool = True


def _non_finite() -> ValueError:
    return ValueError("curvature aggregate result is non-finite")


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise _non_finite()
    return value


def _refused() -> dict:
    out: dict = {key: None for key in _SCALAR_KEYS}
    out["curvature_interior_refused_reason"] = REFUSED_REASON_BELOW_MIN_ARCLENGTH
    return out


def _validate_profile(
    curvatures: np.ndarray,
    arclength: np.ndarray,
    noise_sigma_floor_um: float,
    policy: CurvatureTrimPolicy,
) -> None:
    n = curvatures.shape[0]
    if n == 0:
        raise ValueError("curvature profile is empty")
    if n != arclength.shape[0]:
        raise ValueError(
            f"curvature length {n} does not match arclength length {arclength.shape[0]}"
        )
    if n < 2:
        raise ValueError(
            "curvature profile needs at least two samples to define an arclength interval"
        )
    bad = np.flatnonzero(~np.isfinite(curvatures))
    if bad.size:
        raise ValueError(f"curvature profile contains a non-finite value at index {int(bad[0])}")
    s = arclength.tolist()
    for i, value in enumerate(s):
        if not math.isfinite(value):
            raise ValueError(f"arclength contains a non-finite value at index {i}")
        if i > 0 and value <= s[i - 1]:
            raise ValueError(f"arclength is not strictly increasing at segment ending {i}")
    if not math.isfinite(noise_sigma_floor_um):
        raise ValueError("noise floor must be finite")
    if noise_sigma_floor_um < 0.0:
        raise ValueError("noise floor must be non-negative")
    for value, label in (
        (policy.trim_fraction_per_end, "trim fraction"),
        (policy.tail_trim_fraction_per_end, "tail trim fraction"),
    ):
        if not math.isfinite(value) or value < 0.0 or value >= 0.5:
            raise ValueError(
                f"{label} must be finite and in [0.0, 0.5), got {float_text(float(value))}"
            )
    if not isinstance(policy.trim_pixel_floor, (bool, np.bool_)):
        raise TypeError("trim_pixel_floor must be a bool")
    minimum = policy.minimum_interior_arclength_um
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError(
            "minimum interior arclength must be finite and non-negative, got "
            f"{float_text(float(policy.minimum_interior_arclength_um))} um"
        )


def _end_trim_length(
    total_arclength_um: float,
    trim_fraction_per_end: float,
    pixel_size_um: float,
    noise_sigma_floor_um: float,
    pixel_floor: bool = True,
) -> float:
    """``max(fraction * total arclength, pixel size, noise floor)`` in micrometres.

    Without ``pixel_floor`` the pixel-size term is omitted.
    """
    trim = total_arclength_um * trim_fraction_per_end
    if pixel_floor:
        trim = max(trim, pixel_size_um)
    trim = max(trim, noise_sigma_floor_um)
    return _finite(trim)


def _tail_trim_length(
    total_arclength_um: float,
    median_trim_um: float,
    pixel_size_um: float,
    noise_sigma_floor_um: float,
    policy: CurvatureTrimPolicy,
) -> float:
    """Per-end trim for the interquartile range and the upper percentiles.

    The tail fraction's trim, capped where it would leave less than the
    minimum interior arclength. The cap is never below the median's own trim,
    which already leaves at least that minimum.
    """
    uncapped = _end_trim_length(
        total_arclength_um,
        policy.tail_trim_fraction_per_end,
        pixel_size_um,
        noise_sigma_floor_um,
        policy.trim_pixel_floor,
    )
    spare = total_arclength_um - policy.minimum_interior_arclength_um
    cap = max(0.5 * spare, median_trim_um)
    return _finite(min(uncapped, cap))


def _interpolate_curvature(k: list[float], s: list[float], target: float) -> float:
    if target <= s[0]:
        return k[0]
    last = len(s) - 1
    if target >= s[last]:
        return k[last]
    for i in range(last):
        s0 = s[i]
        s1 = s[i + 1]
        if target <= s1:
            t = (target - s0) / (s1 - s0)
            return _finite(k[i] + t * (k[i + 1] - k[i]))
    raise _non_finite()


def _trimmed_profile(k: list[float], s: list[float], trim_um: float):
    """The profile restricted to ``[s0 + trim, s_end - trim]``, cut points interpolated.

    ``None`` when the interior is empty. Returns ``(curvatures, arclength,
    interior_length_um)`` as float64 arrays and a float.
    """
    interior_start = s[0] + trim_um
    interior_end = s[-1] - trim_um
    if interior_end <= interior_start:
        return None
    trimmed_k = [_interpolate_curvature(k, s, interior_start)]
    trimmed_s = [_finite(interior_start)]
    for k_value, s_value in zip(k, s):
        if interior_start < s_value < interior_end:
            trimmed_k.append(k_value)
            trimmed_s.append(s_value)
    trimmed_k.append(_interpolate_curvature(k, s, interior_end))
    trimmed_s.append(_finite(interior_end))
    length = _finite(interior_end - interior_start)
    return np.array(trimmed_k), np.array(trimmed_s), length


def _integrate_signed(k: np.ndarray, s: np.ndarray) -> float:
    ds = s[1:] - s[:-1]
    return _finite(sequential_sum(0.5 * (k[:-1] + k[1:]) * ds, empty_sum=0.0))


def _integrate_squared(k: np.ndarray, s: np.ndarray) -> float:
    ds = s[1:] - s[:-1]
    k0 = k[:-1]
    k1 = k[1:]
    return _finite(sequential_sum((k0 * k0 + k0 * k1 + k1 * k1) * ds / 3.0, empty_sum=0.0))


def _integrate_abs_linear_segment(k0: float, k1: float, ds: float) -> float:
    """Integral of |kappa| over one segment on which kappa is linear in arclength.

    When the two ends have opposite signs the segment is split at its zero
    crossing ``t = -k0 / (k1 - k0)`` so each part is a triangle.
    """
    if k0 == 0.0 and k1 == 0.0:
        return 0.0
    if k0 == 0.0 or k1 == 0.0 or (k0 > 0.0) == (k1 > 0.0):
        return 0.5 * (abs(k0) + abs(k1)) * ds
    zero_t = -k0 / (k1 - k0)
    return 0.5 * abs(k0) * zero_t * ds + 0.5 * abs(k1) * (1.0 - zero_t) * ds


def _integrate_abs(k: np.ndarray, s: np.ndarray) -> float:
    ks = k.tolist()
    ss = s.tolist()
    total = 0.0
    for i in range(len(ks) - 1):
        total += _integrate_abs_linear_segment(ks[i], ks[i + 1], ss[i + 1] - ss[i])
    return _finite(total)


def _sign_changes(values: np.ndarray) -> int:
    """Number of sign changes of the profile, skipping exact zeros."""
    previous = 0
    changes = 0
    for value in values.tolist():
        sign = 1 if value > 0.0 else (-1 if value < 0.0 else 0)
        if sign == 0:
            continue
        if previous != 0 and sign != previous:
            changes += 1
        previous = sign
    return changes


@cached_njit
def _arclength_quantile_abs(k: np.ndarray, s: np.ndarray, p: float) -> float:
    """Arclength-weighted ``p``-quantile of |kappa| over a piecewise-linear profile.

    The smallest threshold ``tau`` (found by bisection on ``[0, max |kappa|]``)
    such that the arclength on which ``|kappa| <= tau`` is at least ``p`` times
    the profile's arclength. Each segment contributes the exact fraction of
    its length on which the linear interpolant stays within ``[-tau, tau]``,
    and the covered length is summed left to right. Compiled with numba
    because the bisection evaluates the whole profile at every step; the
    arithmetic is the same scalar sequence a plain loop performs. Returns NaN
    when a covered length is not finite, which the caller reports.
    """
    n = k.shape[0]
    upper = 0.0
    for i in range(n):
        value = abs(k[i])
        if value > upper:
            upper = value
    if upper == 0.0:
        return 0.0
    target_length = p * (s[n - 1] - s[0])
    lo = 0.0
    hi = upper
    for _ in range(_QUANTILE_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        covered = 0.0
        for i in range(n - 1):
            ds = s[i + 1] - s[i]
            k0 = k[i]
            k1 = k[i + 1]
            if k0 == k1:
                fraction = 1.0 if abs(k0) <= mid else 0.0
            else:
                slope = k1 - k0
                t_at_neg = (-mid - k0) / slope
                t_at_pos = (mid - k0) / slope
                t_lo = max(min(t_at_neg, t_at_pos), 0.0)
                t_hi = min(max(t_at_neg, t_at_pos), 1.0)
                fraction = max(t_hi - t_lo, 0.0)
            covered += ds * fraction
        if not np.isfinite(covered):
            return np.nan
        if covered >= target_length:
            hi = mid
        else:
            lo = mid
    return hi


def compute_curvature_aggregate_scalars_with_policy(
    curvature_per_um,
    arclength_um,
    pixel_size_um: float,
    noise_sigma_floor_um: float,
    policy: CurvatureTrimPolicy,
) -> dict:
    """Reduce a signed curvature profile to the per-cilium scalars under an explicit policy.

    Parameters
    ----------
    curvature_per_um
        Signed curvature profile in 1/um.
    arclength_um
        Arclength coordinate of each sample in micrometres, strictly
        increasing, aligned with ``curvature_per_um``.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    noise_sigma_floor_um : float
        Noise floor in micrometres; finite and non-negative.
    policy : CurvatureTrimPolicy
        Trim fractions, minimum interior and pixel floor.

    Returns
    -------
    dict
        The keys and semantics of
        :func:`compute_curvature_aggregate_scalars`.

    Raises
    ------
    TypeError
        If ``policy.trim_pixel_floor`` is not a bool.
    ValueError
        On a non-positive or non-finite pixel size, an invalid profile, a
        non-finite or negative noise floor, an invalid trim policy, or a
        non-finite result.

    Notes
    -----
    The trim is ``max(trim_fraction_per_end * profile arclength, pixel size,
    noise floor)`` at each end of the profile as given (the pixel-size term
    only with ``trim_pixel_floor``). That profile is what the estimator
    returned, after the estimator's own end trim, so the two trims add. All
    scalars except the three tail statistics, including the integrals
    ``total_turning_rad`` and ``bending_energy_per_um``, cover this trimmed
    interior only, and ``curvature_interior_arclength_um`` is its length.

    The interquartile range and the 95th and 99th percentiles are taken over
    the interior left by a trim of ``max(tail_trim_fraction_per_end *
    profile arclength, pixel size, noise floor)`` at each end, shortened if
    needed so that interior is no shorter than
    ``minimum_interior_arclength_um``; it is never shortened below the
    median's own trim.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    k = validate_finite_profile(curvature_per_um, "curvature_per_um")
    s = validate_finite_profile(arclength_um, "arclength_um")
    _validate_profile(k, s, noise_sigma_floor_um, policy)
    k_list = k.tolist()
    s_list = s.tolist()

    total_arclength = _finite(s_list[-1] - s_list[0])
    trim = _end_trim_length(
        total_arclength,
        policy.trim_fraction_per_end,
        pixel_size_um,
        noise_sigma_floor_um,
        policy.trim_pixel_floor,
    )
    interior = _trimmed_profile(k_list, s_list, trim)
    if interior is None:
        return _refused()
    interior_k, interior_s, interior_length = interior
    if interior_length < policy.minimum_interior_arclength_um:
        return _refused()

    tail_trim = _tail_trim_length(
        total_arclength, trim, pixel_size_um, noise_sigma_floor_um, policy
    )
    # The cap leaves the tail interior at least the minimum interior arclength,
    # and a tail fraction under one half leaves it non-empty when that minimum
    # is zero, so an empty tail interior is not expected; it is refused like a
    # short median interior rather than reported.
    tail = _trimmed_profile(k_list, s_list, tail_trim)
    if tail is None:
        return _refused()
    tail_k, tail_s, _ = tail

    median = _arclength_quantile_abs(interior_k, interior_s, 0.5)
    q25 = _arclength_quantile_abs(tail_k, tail_s, 0.25)
    q75 = _arclength_quantile_abs(tail_k, tail_s, 0.75)
    p95 = _arclength_quantile_abs(tail_k, tail_s, 0.95)
    p99 = _arclength_quantile_abs(tail_k, tail_s, 0.99)
    signed_mean = _integrate_signed(interior_k, interior_s) / interior_length

    return {
        "curvature_interior_arclength_um": interior_length,
        "curvature_interior_median_per_um": _finite(median),
        "curvature_interior_iqr_per_um": _finite(q75 - q25),
        "curvature_robust_max_per_um": _finite(p95),
        "curvature_p99_per_um": _finite(p99),
        "curvature_sign_changes": _sign_changes(interior_k),
        "curvature_signed_mean_per_um": _finite(signed_mean),
        "total_turning_rad": _integrate_abs(interior_k, interior_s),
        "bending_energy_per_um": _integrate_squared(interior_k, interior_s),
        "curvature_interior_refused_reason": REFUSED_REASON_OK,
    }


def compute_curvature_aggregate_scalars(
    curvature_per_um, arclength_um, *, pixel_size_um: float, noise_sigma_floor_um: float
) -> dict:
    """Reduce a signed curvature profile to the per-cilium scalars under the default policy.

    Parameters
    ----------
    curvature_per_um
        Signed curvature profile in 1/um, as the estimator returned it.
    arclength_um
        Arclength coordinate of each sample in micrometres, strictly
        increasing, aligned sample by sample with ``curvature_per_um``.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    noise_sigma_floor_um : float
        Noise floor in micrometres; finite and non-negative.

    Returns
    -------
    dict
        Keys ``curvature_interior_arclength_um``,
        ``curvature_interior_median_per_um``,
        ``curvature_interior_iqr_per_um``, ``curvature_robust_max_per_um``
        (95th percentile), ``curvature_p99_per_um``,
        ``curvature_sign_changes``, ``curvature_signed_mean_per_um``,
        ``total_turning_rad``, ``bending_energy_per_um`` and
        ``curvature_interior_refused_reason``. An interior shorter than the
        policy minimum gives every scalar ``None`` with reason
        ``"below_min_arclength"``; otherwise the reason is ``"ok"``.

    Raises
    ------
    ValueError
        On a non-finite curvature or arclength value, a non-positive or
        non-finite pixel size, a non-finite or negative noise floor, an empty
        or one-sample profile, a length mismatch, non-increasing arclength,
        or a non-finite result.

    Notes
    -----
    The trim is applied to the profile as given. Estimators have already
    left out samples at each end (the B-spline builder drops ``trim_k``
    samples, the smoother one, the sliding circle fit half a window), so the
    two trims add and the interior is shorter than the cilium by both. The
    default trims are :data:`DEFAULT_TRIM_FRACTION_PER_END` and
    :data:`DEFAULT_TAIL_TRIM_FRACTION_PER_END`, which by default leave the
    same interior.

    The curvature is interpolated linearly in arclength at the two cut
    points, and every scalar is taken over the interior between them.
    ``total_turning_rad`` (integral of |kappa|, in radians) and
    ``bending_energy_per_um`` (integral of kappa^2) cover the interior only,
    not the whole cilium: a constant-curvature profile spanning a semicircle
    gives 0.9 pi of turning under the default trim, not pi. Integrals use
    the trapezoid rule on the piecewise-linear profile; |kappa| is split at
    each zero crossing, and kappa^2 is integrated exactly per segment.
    ``curvature_interior_median_per_um`` is the median of the absolute
    curvature, so a straight cilium reports the estimator's noise level, not
    zero. Quantiles of |kappa| are arclength-weighted over the
    piecewise-linear profile, found by 80 bisection steps on
    ``[0, max |kappa|]``. Sign changes skip exact zeros.
    """
    k = validate_finite_profile(curvature_per_um, "curvature_per_um")
    s = validate_finite_profile(arclength_um, "arclength_um")
    pixel_size = validate_pixel_size_um(pixel_size_um)
    noise_floor = validate_finite_um(noise_sigma_floor_um, "noise_sigma_floor_um")
    return compute_curvature_aggregate_scalars_with_policy(
        k, s, pixel_size, noise_floor, CurvatureTrimPolicy()
    )
