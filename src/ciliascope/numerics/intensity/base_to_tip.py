"""Base-to-tip intensity scalars.

Notes
-----
Direction-dependent intensity summaries are biologically meaningful only when
the base endpoint was determined from the specimen: read off the basal body,
which is the cilium's base; read off the image by a trained base head; or
inferred from nucleus proximity. Fallback endpoint ordering is deterministic
provenance, not a biological base assignment, so this reducer refuses the
signed tip-to-base ratio for it and reports only a dimensionless endpoint
disequilibrium scalar for QC.

Window means are arclength-weighted trapezoid means of the piecewise-linear
profile (:func:`ciliascope.numerics.geometry.path.trapezoid_mean_over_window`)
over the first and last ``endpoint_fraction`` of the path's chord length in
pixels; the means are in detector units and the ratios are dimensionless, so
no pixel size enters.

Both ratios are taken on the signal above the cilium's local background. A
raw window mean is signal plus background, so a raw tip-to-base ratio is
``(tip + B) / (base + B)``: it is pulled toward one, and pulled further the
dimmer the cilium, which makes two conditions of different brightness differ
in the ratio when their signal is distributed alike. The window means
themselves are reported raw.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import cumulative_chord_length, trapezoid_mean_over_window

#: The provenance values a base designation can carry. The first three name
#: evidence taken from the specimen and admit the signed tip-to-base ratio;
#: ``fallback_lex`` is a deterministic endpoint order and does not.
BASE_DESIGNATION_SOURCES = ("nucleus", "basal_body", "model", "fallback_lex")


def validate_profile(profile) -> np.ndarray:
    """``profile`` as a 1-D float64 array.

    Parameters
    ----------
    profile
        Array-like of intensities.

    Returns
    -------
    numpy.ndarray
        The profile as 1-D float64.

    Raises
    ------
    TypeError
        If the profile is not 1-D.
    ValueError
        If the profile is empty or holds a non-finite value.
    """
    array = np.asarray(profile, dtype=np.float64)
    if array.ndim != 1:
        raise TypeError("profile must be a 1-D float64 numpy.ndarray")
    if array.size == 0:
        raise ValueError("intensity profile is empty")
    bad = np.flatnonzero(~np.isfinite(array))
    if bad.size:
        raise ValueError(f"profile contains a non-finite value at index {int(bad[0])}")
    return array


def validate_endpoint_fraction(endpoint_fraction: float) -> float:
    """``endpoint_fraction`` as a float in ``(0, 0.5]``.

    Parameters
    ----------
    endpoint_fraction : float
        Fraction of the path's chord length in each end window.

    Returns
    -------
    float
        The validated fraction.

    Raises
    ------
    ValueError
        If the fraction is not finite or lies outside ``(0, 0.5]``.
    """
    value = float(endpoint_fraction)
    if not math.isfinite(value) or value <= 0.0 or value > 0.5:
        raise ValueError(f"endpoint_fraction must be in (0.0, 0.5], got {float_text(value)}")
    return value


class ZeroTotalLengthError(ValueError):
    """The path has zero chord length, so the base and tip windows are empty."""

    def __init__(self) -> None:
        super().__init__("base-to-tip intensity windows require non-zero total path length")


def validate_background_au(background_au: float | None) -> float | None:
    """``background_au`` as a finite float, or ``None`` for no background.

    Parameters
    ----------
    background_au : float or None
        Local background in detector units, or ``None``.

    Returns
    -------
    float or None
        The validated background.

    Raises
    ------
    ValueError
        If the background is not finite.
    """
    if background_au is None:
        return None
    value = float(background_au)
    if not math.isfinite(value):
        raise ValueError("background_au must be finite or None")
    return value


def base_to_tip_scalars_from_arclength(
    profile: np.ndarray,
    arclength_px: np.ndarray,
    endpoint_fraction: float,
    base_source: str,
    background_au: float | None,
) -> dict:
    """Base and tip window means and the ratio admitted by ``base_source``.

    The reduction behind :func:`compute_base_to_tip_intensity_scalars`, for
    callers that already hold validated inputs and a cumulative arclength.

    Parameters
    ----------
    profile : numpy.ndarray
        Validated 1-D float64 intensities in detector units.
    arclength_px : numpy.ndarray
        Cumulative arclength in pixels from the base, the same length as
        ``profile``.
    endpoint_fraction : float
        Validated fraction in ``(0, 0.5]``.
    base_source : str
        One of :data:`BASE_DESIGNATION_SOURCES`.
    background_au : float or None
        Finite local background, or ``None``.

    Returns
    -------
    dict
        As :func:`compute_base_to_tip_intensity_scalars`.

    Raises
    ------
    ZeroTotalLengthError
        When the path has zero length.
    ValueError
        When the total length, a mean or a ratio is not finite.
    """
    values = profile.tolist()
    arclength = arclength_px.tolist()
    total_length_px = arclength[-1]
    if not math.isfinite(total_length_px):
        raise ValueError("total path length produced a non-finite result")
    if total_length_px <= 0.0:
        raise ZeroTotalLengthError()

    window_len = endpoint_fraction * total_length_px
    base_mean = trapezoid_mean_over_window(values, arclength, 0.0, window_len)
    tip_mean = trapezoid_mean_over_window(
        values, arclength, total_length_px - window_len, total_length_px
    )
    tip_to_base_ratio = None
    disparity = None
    if base_source == "fallback_lex":
        profile_mean = trapezoid_mean_over_window(values, arclength, 0.0, total_length_px)
        if not math.isfinite(profile_mean):
            raise ValueError("arclength-weighted profile mean intensity produced a non-finite result")
        if background_au is not None:
            # The background cancels in the difference of the two window
            # means; only the mean they are scaled by carries it.
            signal_mean = profile_mean - background_au
            if signal_mean > 0.0:
                disparity = abs(tip_mean - base_mean) / signal_mean
    elif background_au is not None:
        # A nucleus-inferred base, an observed basal body and a trained base
        # head's reading each fix the base from the specimen, so each admits
        # the signed ratio. A window at or below background has no signal to
        # take a ratio of.
        tip_signal = tip_mean - background_au
        base_signal = base_mean - background_au
        if tip_signal > 0.0 and base_signal > 0.0:
            tip_to_base_ratio = tip_signal / base_signal
    if not math.isfinite(base_mean):
        raise ValueError("base-window mean intensity produced a non-finite result")
    if not math.isfinite(tip_mean):
        raise ValueError("tip-window mean intensity produced a non-finite result")
    if tip_to_base_ratio is not None and not math.isfinite(tip_to_base_ratio):
        raise ValueError("tip-to-base intensity ratio produced a non-finite result")
    if disparity is not None and not math.isfinite(disparity):
        raise ValueError("endpoint intensity disparity ratio produced a non-finite result")
    return {
        "base_mean_au": base_mean,
        "tip_mean_au": tip_mean,
        "tip_to_base_ratio": tip_to_base_ratio,
        "intensity_end_disparity_ratio": disparity,
    }


# Overflow to infinity is checked explicitly where the definition rejects it;
# numpy's floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def compute_base_to_tip_intensity_scalars(
    profile, path, endpoint_fraction: float, base_source: str, background_au: float | None
) -> dict:
    """Arclength-weighted base and tip window means of an intensity profile.

    Parameters
    ----------
    profile
        1-D float64 array of intensities (detector units), one per row of
        ``path``.
    path
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates ordered
        from base to tip.
    endpoint_fraction : float
        The base window is the first and the tip window the last
        ``endpoint_fraction`` (in ``(0, 0.5]``) of the path's chord length.
    base_source : str
        How the base endpoint was determined, one of
        :data:`BASE_DESIGNATION_SOURCES`.
    background_au : float or None
        The cilium's local background ``B`` in the same channel, or ``None``
        when none was measured.

    Returns
    -------
    dict
        ``base_mean_au`` and ``tip_mean_au`` (the raw window means),
        ``tip_to_base_ratio`` and ``intensity_end_disparity_ratio``.
        ``"nucleus"``, ``"basal_body"`` or ``"model"`` admit
        ``tip_to_base_ratio = (tip - B) / (base - B)``, ``None`` unless both
        windows are strictly above the background; ``"fallback_lex"`` reports
        ``tip_to_base_ratio = None`` and
        ``intensity_end_disparity_ratio = |tip - base| / (mean - B)``, the
        mean taken over the whole path and the ratio ``None`` unless that
        mean is strictly above the background. Without a background both
        ratios are ``None``.

    Raises
    ------
    TypeError
        If ``profile`` is not a 1-D float64 array or ``path`` not a 2-D
        float64 array.
    ValueError
        On an unknown ``base_source``, an empty or non-finite profile, an
        endpoint fraction outside ``(0, 0.5]``, a non-finite background, a
        length mismatch, an invalid path, a zero-length path, or a non-finite
        result.
    """
    profile = _float64_vector(profile)
    path = _float64_matrix(path)
    if base_source not in BASE_DESIGNATION_SOURCES:
        raise ValueError(
            "base_source must be 'nucleus', 'basal_body', 'model', or 'fallback_lex', "
            f'got "{base_source}"'
        )
    validate_profile(profile)
    endpoint_fraction = validate_endpoint_fraction(endpoint_fraction)
    background_au = validate_background_au(background_au)
    if path.shape[0] != profile.shape[0]:
        raise ValueError(
            f"profile length {profile.shape[0]} does not match path row count {path.shape[0]}"
        )
    arclength_px = cumulative_chord_length(path)
    try:
        return base_to_tip_scalars_from_arclength(
            profile, arclength_px, endpoint_fraction, base_source, background_au
        )
    except ZeroTotalLengthError as error:
        raise ValueError(str(error)) from None


def _float64_vector(values) -> np.ndarray:
    if not (isinstance(values, np.ndarray) and values.ndim == 1 and values.dtype == np.float64):
        raise TypeError("profile must be a 1-D float64 numpy.ndarray")
    return values


def _float64_matrix(values) -> np.ndarray:
    if not (isinstance(values, np.ndarray) and values.ndim == 2 and values.dtype == np.float64):
        raise TypeError("path must be a 2-D float64 numpy.ndarray")
    return values
