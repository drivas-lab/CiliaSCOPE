"""Circular-statistics helpers for cilium orientation.

Two summaries are offered because two different questions are asked of the
same angles. A cilium's orientation is directed: the base carries the basal
body, so an orientation and its reverse are distinguishable measurements.
Asking whether cilia point the same way is a question about those directions
and is answered by the mean resultant vector. Asking whether cilia are
parallel is a question about the axes they lie on, and folding an orientation
onto its reverse is exactly what the double-angle transform does. A field of
anti-parallel cilia is perfectly aligned and has no preferred direction, so
the two summaries disagree there by construction rather than by error.

Neither summary averages the angles as numbers. The wrap at the end of the
signed range is an artifact of writing an angle down, not a property of the
angle, and an arithmetic mean of angles straddling it lands away from every
observation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

OrientationSourceRange = Literal["axial_0_180", "signed_minus180_180"]


@dataclass(frozen=True)
class AxialOrientationSummary:
    """Double-angle summary for axial orientations.

    Attributes
    ----------
    n_orientations : int
        Number of orientations summarized.
    order_parameter : float
        Mean resultant length of the doubled angles, in [0, 1]: 1.0 when all
        cilia lie on one axis, 0.0 when the axes cancel.
    mean_axis_deg : float or None
        Mean axis in [0, 180) degrees; ``None`` when the resultant is zero
        and no axis is defined.
    dispersion_deg : float or None
        Circular standard deviation of the axes in degrees; ``None`` with
        ``mean_axis_deg``.
    source_range : OrientationSourceRange
        Range convention of the input angles.
    reference_api : str
        The SciPy functions the summary delegates to.
    """

    n_orientations: int
    order_parameter: float
    mean_axis_deg: float | None
    dispersion_deg: float | None
    source_range: OrientationSourceRange
    reference_api: str


@dataclass(frozen=True)
class DirectedOrientationSummary:
    """Mean-resultant-vector summary for directed orientations.

    Attributes
    ----------
    n_orientations : int
        Number of orientations summarized.
    resultant_length : float
        Length of the mean unit vector, in [0, 1]: 1.0 when every orientation
        is identical, 0.0 when they cancel. A field whose cilia lie on one
        axis in equal numbers either way cancels here while scoring 1.0 on
        the axial ``order_parameter``.
    mean_direction_deg : float or None
        Mean direction in (-180, 180] degrees; ``None`` when the resultant is
        zero and no direction is defined.
    dispersion_deg : float or None
        Circular standard deviation in degrees; ``None`` with
        ``mean_direction_deg``.
    source_range : OrientationSourceRange
        Always ``"signed_minus180_180"``.
    reference_api : str
        The SciPy functions the summary delegates to.
    """

    n_orientations: int
    resultant_length: float
    mean_direction_deg: float | None
    dispersion_deg: float | None
    source_range: OrientationSourceRange
    reference_api: str


def summarize_axial_orientations_deg(
    orientation_deg: Sequence[float] | np.ndarray,
    *,
    source_range: OrientationSourceRange = "axial_0_180",
) -> AxialOrientationSummary:
    """Summarize axial orientations with the standard double-angle transform.

    Parameters
    ----------
    orientation_deg : Sequence[float] or np.ndarray
        Non-empty one-dimensional finite orientations in degrees.
    source_range : OrientationSourceRange
        ``"axial_0_180"``: values must lie in [0, 180).
        ``"signed_minus180_180"``: values must lie in (-180, 180] and are
        folded onto [0, 180) modulo 180 before summarizing.

    Returns
    -------
    AxialOrientationSummary

    Raises
    ------
    TypeError
        If the input is not numeric.
    ValueError
        If ``source_range`` is not one of the two conventions, the input is
        empty, not one-dimensional or not finite, or a value lies outside the
        declared range.

    Notes
    -----
    Each axis ``θ`` is doubled to ``2θ`` so that ``θ`` and ``θ + 180°`` map to
    the same angle. With ``R`` the mean resultant length of the doubled
    angles, ``order_parameter = 1 - scipy.stats.circvar(2θ) = R``,
    ``mean_axis_deg = circmean(2θ) / 2`` modulo 180, and
    ``dispersion_deg = circstd(2θ) / 2``, all over ``[0, 2π)``.

    When ``R`` is at or below the rounding-error floor
    ``sqrt(2) · γ``, ``γ = (n+1)·eps / (1 - (n+1)·eps)`` for ``n`` values and
    float64 ``eps``, the axes cancel: ``order_parameter`` is 0.0 and the mean
    axis and dispersion are ``None``, since a direction computed from a
    resultant that is zero up to rounding is noise. ``R`` is clipped to 1.0.
    """

    values = _orientation_array(orientation_deg, source_range=source_range)
    doubled_rad = np.deg2rad(2.0 * values)
    mean_cos = float(np.mean(np.cos(doubled_rad)))
    mean_sin = float(np.mean(np.sin(doubled_rad)))
    resultant = float(math.hypot(mean_cos, mean_sin))
    if resultant > 1.0:
        resultant = 1.0
    if resultant <= _resultant_zero_abs_tolerance(values.size):
        return AxialOrientationSummary(
            n_orientations=int(values.size),
            order_parameter=0.0,
            mean_axis_deg=None,
            dispersion_deg=None,
            source_range=source_range,
            reference_api="scipy.stats.circmean/circvar/circstd",
        )

    order = float(1.0 - stats.circvar(doubled_rad, high=2.0 * math.pi, low=0.0))
    mean_axis = float(
        (
            0.5
            * math.degrees(
                stats.circmean(doubled_rad, high=2.0 * math.pi, low=0.0)
            )
        )
        % 180.0
    )
    dispersion = float(
        math.degrees(
            0.5 * stats.circstd(doubled_rad, high=2.0 * math.pi, low=0.0)
        )
    )
    return AxialOrientationSummary(
        n_orientations=int(values.size),
        order_parameter=order,
        mean_axis_deg=mean_axis,
        dispersion_deg=dispersion,
        source_range=source_range,
        reference_api="scipy.stats.circmean/circvar/circstd",
    )


def summarize_directed_orientations_deg(
    orientation_deg: Sequence[float] | np.ndarray,
) -> DirectedOrientationSummary:
    """Summarize directed orientations as their mean resultant vector.

    Parameters
    ----------
    orientation_deg : Sequence[float] or np.ndarray
        Non-empty one-dimensional finite orientations in degrees, in the
        signed range (-180, 180].

    Returns
    -------
    DirectedOrientationSummary

    Raises
    ------
    TypeError
        If the input is not numeric.
    ValueError
        If the input is empty, not one-dimensional, not finite, or outside
        (-180, 180].

    Notes
    -----
    There is no axial entry point: folding an orientation into [0, 180)
    discards the base-to-tip direction this summary reports on, so accepting
    already-folded values would return a direction the caller no longer has.

    ``resultant_length = 1 - scipy.stats.circvar(θ)``,
    ``mean_direction_deg = circmean(θ)`` and ``dispersion_deg = circstd(θ)``
    over ``[-π, π)``; a mean of exactly -180 is reported as 180 to stay in
    (-180, 180]. The zero-resultant floor is the one described in
    :func:`summarize_axial_orientations_deg`.
    """

    values = _signed_orientation_array(orientation_deg)
    radians = np.deg2rad(values)
    mean_cos = float(np.mean(np.cos(radians)))
    mean_sin = float(np.mean(np.sin(radians)))
    resultant = float(math.hypot(mean_cos, mean_sin))
    if resultant > 1.0:
        resultant = 1.0
    if resultant <= _resultant_zero_abs_tolerance(values.size):
        return DirectedOrientationSummary(
            n_orientations=int(values.size),
            resultant_length=0.0,
            mean_direction_deg=None,
            dispersion_deg=None,
            source_range="signed_minus180_180",
            reference_api="scipy.stats.circmean/circvar/circstd",
        )

    length = float(1.0 - stats.circvar(radians, high=math.pi, low=-math.pi))
    mean_direction = float(
        math.degrees(stats.circmean(radians, high=math.pi, low=-math.pi))
    )
    if mean_direction <= -180.0:
        mean_direction = 180.0
    dispersion = float(
        math.degrees(stats.circstd(radians, high=math.pi, low=-math.pi))
    )
    return DirectedOrientationSummary(
        n_orientations=int(values.size),
        resultant_length=length,
        mean_direction_deg=mean_direction,
        dispersion_deg=dispersion,
        source_range="signed_minus180_180",
        reference_api="scipy.stats.circmean/circvar/circstd",
    )


def _orientation_array(
    values: Sequence[float] | np.ndarray,
    *,
    source_range: str,
) -> np.ndarray:
    if source_range not in ("axial_0_180", "signed_minus180_180"):
        raise ValueError("source_range must be 'axial_0_180' or 'signed_minus180_180'")
    if source_range == "axial_0_180":
        numeric = _numeric_orientation_array(values)
        if np.any((numeric < 0.0) | (numeric >= 180.0)):
            raise ValueError("orientation_deg must be in the axial range [0, 180)")
        return numeric
    axial = np.mod(_signed_orientation_array(values), 180.0)
    axial[axial == -0.0] = 0.0
    return axial


def _signed_orientation_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    numeric = _numeric_orientation_array(values)
    if np.any((numeric <= -180.0) | (numeric > 180.0)):
        raise ValueError("orientation_deg must be in the signed source range (-180, 180]")
    return numeric


def _numeric_orientation_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("orientation_deg must be a non-empty one-dimensional array")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("orientation_deg must be numeric")
    numeric = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("orientation_deg must be finite")
    return numeric


def _resultant_zero_abs_tolerance(n_values: int) -> float:
    """Return the length at or below which a resultant counts as zero.

    ``sqrt(2) · γ`` with ``γ = (n+1)·eps / (1 - (n+1)·eps)``; infinite when
    ``(n+1)·eps >= 1``.
    """
    eps = float(np.finfo(np.float64).eps)
    operations = n_values + 1
    if operations * eps >= 1.0:
        return math.inf
    gamma = (operations * eps) / (1.0 - operations * eps)
    return math.sqrt(2.0) * gamma
