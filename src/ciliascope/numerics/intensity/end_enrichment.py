"""End-enrichment scalars: how the two ends of a cilium compare with its shaft.

A marker that accumulates at the tip or at the base of a cilium raises the
intensity there against the shaft between them. A tip-to-base ratio cannot
show it when both ends rise together, so each end is set against the shaft
on its own.

Notes
-----
Along the centre line, oriented base to tip and of length ``L`` micrometres,
with an end window of ``W`` micrometres::

    base window   [0, W]             arclength-weighted mean
    shaft         [W, L - 2W]        median of the samples in the span
    neck window   [L - 2W, L - W]    arclength-weighted mean
    tip window    [L - W, L]         arclength-weighted mean

Every region is read from the profile with the cilium's local background
subtracted. Three ratios follow: tip over shaft, base over shaft, and tip
over neck, the window just proximal to the tip.

The windows are fixed lengths, not fractions of ``L``: a fractional window
widens with the cilium, so a condition with longer cilia would average its
end signal over more of the shaft. The window values are means, not maxima:
the maximum of noisy samples exceeds their mean by an amount set by the noise
alone, so a ratio built on a maximum grows as the signal falls and reports an
enrichment in dim cilia that is not there. The shaft takes a median so that
one bright punctum along it does not move the reference level.

Window means are those of the piecewise-linear profile
(:func:`ciliascope.numerics.geometry.path.trapezoid_mean_over_window`).
Arclength is accumulated in pixels and converted once, through
:func:`ciliascope.numerics.units.px_to_um`.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import cumulative_chord_length, trapezoid_mean_over_window
from ciliascope.numerics.intensity.base_to_tip import BASE_DESIGNATION_SOURCES, validate_profile
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um

END_ENRICHMENT_REGION_IDS: tuple[str, ...] = (
    "base_window_mean_subtracted_au",
    "shaft_median_subtracted_au",
    "neck_window_mean_subtracted_au",
    "tip_window_mean_subtracted_au",
)
"""The four background-subtracted region values, in detector units."""

END_ENRICHMENT_RATIO_IDS: tuple[str, ...] = (
    "tip_to_shaft_ratio",
    "base_to_shaft_ratio",
    "tip_to_neck_ratio",
)
"""The three dimensionless ratios built from the region values."""

NO_BACKGROUND_REASON = "local_background_unavailable"
"""No local background was measured for the cilium in this channel."""

ORIENTATION_UNAVAILABLE_REASON = "orientation_unavailable"
"""The base was not determined from the specimen, so neither end is the tip."""

TOO_SHORT_REASON = "shorter_than_four_end_windows"
"""``L < 4W``: the two end windows and the neck leave a shaft shorter than one window."""

SHAFT_NOT_SAMPLED_REASON = "shaft_not_sampled"
"""The profile is sampled too coarsely for any sample to fall in the shaft."""

NOT_ABOVE_BACKGROUND_REASON = "signal_not_above_background"
"""A ratio's numerator or denominator is at or below background."""

END_ENRICHMENT_REASON_CODES: tuple[str, ...] = (
    NO_BACKGROUND_REASON,
    ORIENTATION_UNAVAILABLE_REASON,
    TOO_SHORT_REASON,
    SHAFT_NOT_SAMPLED_REASON,
    NOT_ABOVE_BACKGROUND_REASON,
)

_FALLBACK_BASE_SOURCE = "fallback_lex"


def validate_end_window_um(end_window_um: float) -> float:
    """``end_window_um`` as a finite, strictly positive float.

    Parameters
    ----------
    end_window_um : float
        End-window length in micrometres.

    Returns
    -------
    float
        The validated length.

    Raises
    ------
    ValueError
        If the length is not finite or not strictly positive.
    """

    value = float(end_window_um)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"end_window_um must be a positive finite length, got {float_text(value)}"
        )
    return value


def _blank(reason_code: str) -> dict:
    scalars: dict = {key: None for key in (*END_ENRICHMENT_REGION_IDS, *END_ENRICHMENT_RATIO_IDS)}
    scalars["reason_code"] = reason_code
    return scalars


def _median(values: list[float]) -> float:
    """The median of a non-empty list; the mean of the two middle values for an even count."""

    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _ratio(numerator_au: float, denominator_au: float) -> float | None:
    """``numerator / denominator`` when both are above background, else ``None``."""

    if not (numerator_au > 0.0 and denominator_au > 0.0):
        return None
    return numerator_au / denominator_au


# Overflow to infinity is checked explicitly on every returned value; numpy's
# floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def compute_end_enrichment_scalars(
    profile_au,
    path_px,
    pixel_size_um: float,
    background_au: float | None,
    end_window_um: float,
    base_source: str,
) -> dict:
    """Base, shaft, neck and tip intensities of one cilium and the ratios between them.

    Region definitions and why they are fixed-length means and a shaft
    median: the module Notes.

    Parameters
    ----------
    profile_au
        1-D float64 array of intensities in detector units, one per row of
        ``path_px``.
    path_px
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates ordered
        from base to tip.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    background_au : float or None
        The cilium's local background in the same channel, or ``None`` when
        none was measured.
    end_window_um : float
        The window length ``W`` in micrometres.
    base_source : str
        How the base endpoint was determined (``"nucleus"``,
        ``"basal_body"``, ``"model"`` or ``"fallback_lex"``).

    Returns
    -------
    dict
        The four region values (:data:`END_ENRICHMENT_REGION_IDS`, detector
        units, background subtracted, signed), the three ratios
        (:data:`END_ENRICHMENT_RATIO_IDS`) and ``reason_code``.

        All seven values are ``None`` and ``reason_code`` says why when, in
        this order, there is no background (``local_background_unavailable``),
        the base was not determined from the specimen
        (``orientation_unavailable``), the centre line is shorter than ``4W``
        (``shorter_than_four_end_windows``; at exactly ``4W`` it is
        measured), or no sample falls in the shaft span, ends included
        (``shaft_not_sampled``).

        Otherwise the four region values are reported. A ratio is ``None``
        when its numerator or its denominator is not strictly positive, since
        a signal at or below background has no ratio on a logarithmic scale;
        then ``reason_code`` is ``signal_not_above_background``. With all
        three ratios defined ``reason_code`` is ``None``.

    Raises
    ------
    TypeError
        For arrays of the wrong type, dimension or dtype.
    ValueError
        For an unknown ``base_source``, an empty or non-finite profile, a
        length mismatch, an invalid path, a non-positive or non-finite pixel
        size or window, a non-finite background, or a non-finite result.
    """

    if not (
        isinstance(profile_au, np.ndarray)
        and profile_au.ndim == 1
        and profile_au.dtype == np.float64
    ):
        raise TypeError("profile_au must be a 1-D float64 numpy.ndarray")
    if not (isinstance(path_px, np.ndarray) and path_px.ndim == 2 and path_px.dtype == np.float64):
        raise TypeError("path_px must be a 2-D float64 numpy.ndarray")
    if base_source not in BASE_DESIGNATION_SOURCES:
        raise ValueError(
            "base_source must be 'nucleus', 'basal_body', 'model', or 'fallback_lex', "
            f'got "{base_source}"'
        )
    validate_profile(profile_au)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    window_um = validate_end_window_um(end_window_um)
    if background_au is not None:
        background_au = float(background_au)
        if not math.isfinite(background_au):
            raise ValueError("background_au must be finite or None")
    if path_px.shape[0] != profile_au.shape[0]:
        raise ValueError(
            f"profile length {profile_au.shape[0]} does not match path row count "
            f"{path_px.shape[0]}"
        )
    arclength_um = px_to_um(cumulative_chord_length(path_px), pixel_size_um).tolist()
    length_um = arclength_um[-1]
    if not math.isfinite(length_um):
        raise ValueError("centre-line length in micrometres produced a non-finite result")

    if background_au is None:
        return _blank(NO_BACKGROUND_REASON)
    if base_source == _FALLBACK_BASE_SOURCE:
        return _blank(ORIENTATION_UNAVAILABLE_REASON)
    if length_um < 4.0 * window_um:
        return _blank(TOO_SHORT_REASON)

    subtracted_au = (profile_au - background_au).tolist()
    shaft_end_um = length_um - 2.0 * window_um
    tip_start_um = length_um - window_um
    shaft_samples_au = [
        value
        for value, position_um in zip(subtracted_au, arclength_um)
        if window_um <= position_um <= shaft_end_um
    ]
    if not shaft_samples_au:
        return _blank(SHAFT_NOT_SAMPLED_REASON)

    base_au = trapezoid_mean_over_window(subtracted_au, arclength_um, 0.0, window_um)
    shaft_au = _median(shaft_samples_au)
    neck_au = trapezoid_mean_over_window(subtracted_au, arclength_um, shaft_end_um, tip_start_um)
    tip_au = trapezoid_mean_over_window(subtracted_au, arclength_um, tip_start_um, length_um)
    scalars: dict = {
        "base_window_mean_subtracted_au": base_au,
        "shaft_median_subtracted_au": shaft_au,
        "neck_window_mean_subtracted_au": neck_au,
        "tip_window_mean_subtracted_au": tip_au,
        "tip_to_shaft_ratio": _ratio(tip_au, shaft_au),
        "base_to_shaft_ratio": _ratio(base_au, shaft_au),
        "tip_to_neck_ratio": _ratio(tip_au, neck_au),
    }
    for key, value in scalars.items():
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{key} produced a non-finite result")
    scalars["reason_code"] = (
        NOT_ABOVE_BACKGROUND_REASON
        if any(scalars[key] is None for key in END_ENRICHMENT_RATIO_IDS)
        else None
    )
    return scalars
