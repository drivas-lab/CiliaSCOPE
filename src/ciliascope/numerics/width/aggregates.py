"""Per-cilium width aggregate scalars.

Reduces a width profile aligned to physical arclength into the base, middle
and tip width columns used by the cohort analysis, the base-to-tip taper
ratio, and the strict interior local extrema of the profile (constrictions
and bulges). Widths and arclengths are in micrometres.
"""

from __future__ import annotations

import math
from numbers import Real

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import trapezoid_mean_over_window
from ciliascope.numerics.units import validate_finite_profile


def width_reporting_windows(endpoint_fraction: float) -> dict[str, tuple[float, float]]:
    """Base, mid and tip windows as fractions of profile arclength.

    The measurement profile sets the endpoint fraction on the width
    estimator, as it does for the base and tip intensity summaries.

    Parameters
    ----------
    endpoint_fraction : float
        ``f``, a finite real number in ``(0, 0.5]``.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{"base": (0, f), "mid": (0.5 - f, 0.5 + f), "tip": (1 - f, 1)}``.
        The base and tip windows each span ``f`` of the cilium and the mid
        window ``2 f``; with ``f = 0.1`` the windows are the first 10%, the
        central 40-60% and the last 10%.

    Raises
    ------
    TypeError
        If ``endpoint_fraction`` is not a real number, or is a bool.
    ValueError
        Unless ``f`` is finite and in ``(0, 0.5]``.
    """
    if isinstance(endpoint_fraction, bool) or not isinstance(endpoint_fraction, Real):
        raise TypeError(
            f"endpoint_fraction must be a real number, got {type(endpoint_fraction).__name__}"
        )
    f = float(endpoint_fraction)
    if not math.isfinite(f) or not 0.0 < f <= 0.5:
        raise ValueError(f"endpoint_fraction must lie in (0, 0.5], got {endpoint_fraction!r}")
    return {"base": (0.0, f), "mid": (0.5 - f, 0.5 + f), "tip": (1.0 - f, 1.0)}


def _window(arclength: list[float], start_fraction: float, end_fraction: float):
    start = arclength[0]
    end = arclength[-1]
    length = end - start
    return start + start_fraction * length, start + end_fraction * length


def _validate_window_support(arclength: list[float], start_fraction: float, end_fraction: float):
    """Refuse a window that one profile segment spans more than the whole of.

    A segment longer than the window it overlaps means the window mean is an
    interpolation between two samples outside it, not a measurement of it.
    """
    window_start, window_end = _window(arclength, start_fraction, end_fraction)
    window_width = window_end - window_start
    for segment_start, segment_end in zip(arclength[:-1], arclength[1:]):
        if segment_end <= window_start or segment_start >= window_end:
            continue
        if segment_end - segment_start > window_width:
            raise ValueError(
                f"width profile segment [{float_text(segment_start)}, "
                f"{float_text(segment_end)}] um under-resolves reporting window "
                f"[{float_text(window_start)}, {float_text(window_end)}] um"
            )


def _mean_over_window(widths, arclength, window_start: float, window_end: float) -> float:
    if window_end - window_start <= 0.0:
        raise ValueError("width aggregate result is non-finite")
    mean = trapezoid_mean_over_window(widths, arclength, window_start, window_end)
    if not math.isfinite(mean):
        raise ValueError("width aggregate result is non-finite")
    return mean


def _strict_local_extrema(widths: list[float], maxima: bool) -> tuple[float | None, int]:
    count = 0
    extreme: float | None = None
    for left, center, right in zip(widths[:-2], widths[1:-1], widths[2:]):
        if maxima:
            hit = center > left and center > right
        else:
            hit = center < left and center < right
        if hit:
            count += 1
            if extreme is None:
                extreme = center
            elif maxima:
                extreme = max(extreme, center)
            else:
                extreme = min(extreme, center)
    if extreme is not None and not math.isfinite(extreme):
        raise ValueError("width aggregate result is non-finite")
    return extreme, count


def compute_width_aggregate_scalars(
    width_profile_um, arclength_um, *, endpoint_fraction: float
) -> dict:
    """Base, mid and tip widths, taper ratio and interior extrema of a width profile.

    Parameters
    ----------
    width_profile_um
        Width profile in micrometres, aligned sample by sample with
        ``arclength_um``.
    arclength_um
        Arclength in micrometres, strictly increasing.
    endpoint_fraction : float
        Window fraction passed to :func:`width_reporting_windows`.

    Returns
    -------
    dict
        ``{"width_at_base_um", "width_at_tip_um", "width_mid_um",
        "width_taper_ratio", "width_local_min_um",
        "width_constriction_count", "width_local_max_um",
        "width_bulge_count"}``. Base, mid and tip widths are the
        arclength-weighted (trapezoidal) means over the windows. The taper
        ratio is tip width over base width. A strict interior local minimum
        is a sample narrower than both neighbours (a constriction), a strict
        local maximum one wider than both (a bulge); the deepest
        constriction and tallest bulge are reported with their counts, and
        ``None`` when there is none (not ``0.0``, because a genuine
        zero-width constriction is admissible).

    Raises
    ------
    TypeError
        If ``endpoint_fraction`` is not a real number.
    ValueError
        On an endpoint fraction outside ``(0, 0.5]``, a non-finite value, an
        empty profile, a length mismatch, fewer than two samples, a negative
        width, non-increasing arclength, a reporting window spanned by a
        single longer segment (its mean would interpolate between two
        samples outside it rather than measure it), a zero base width, or a
        non-finite result.
    """
    windows = width_reporting_windows(endpoint_fraction)
    widths_array = validate_finite_profile(width_profile_um, "width_profile_um")
    arclength_array = validate_finite_profile(arclength_um, "arclength_um")
    widths = widths_array.tolist()
    arclength = arclength_array.tolist()

    if not widths:
        raise ValueError("width profile is empty")
    if len(widths) != len(arclength):
        raise ValueError(
            f"width profile length {len(widths)} does not match arclength length "
            f"{len(arclength)}"
        )
    if len(widths) < 2:
        raise ValueError("width profile needs at least two samples to define arclength windows")
    for index, width in enumerate(widths):
        if width < 0.0:
            raise ValueError(
                f"width profile contains a negative value {float_text(width)} um at index {index}"
            )
    for index in range(1, len(arclength)):
        if arclength[index] <= arclength[index - 1]:
            raise ValueError(f"arclength is not strictly increasing at segment ending {index}")
    for name in ("base", "mid", "tip"):
        _validate_window_support(arclength, *windows[name])

    base = _mean_over_window(widths, arclength, *_window(arclength, *windows["base"]))
    mid = _mean_over_window(widths, arclength, *_window(arclength, *windows["mid"]))
    tip = _mean_over_window(widths, arclength, *_window(arclength, *windows["tip"]))
    if base == 0.0:
        raise ValueError("base width is zero, so taper ratio is undefined")
    taper_ratio = tip / base
    if not math.isfinite(taper_ratio):
        raise ValueError("width aggregate result is non-finite")
    local_max, bulge_count = _strict_local_extrema(widths, maxima=True)
    local_min, constriction_count = _strict_local_extrema(widths, maxima=False)
    return {
        "width_at_base_um": base,
        "width_at_tip_um": tip,
        "width_mid_um": mid,
        "width_taper_ratio": taper_ratio,
        "width_local_min_um": local_min,
        "width_constriction_count": constriction_count,
        "width_local_max_um": local_max,
        "width_bulge_count": bulge_count,
    }

