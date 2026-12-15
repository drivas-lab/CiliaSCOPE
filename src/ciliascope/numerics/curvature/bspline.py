"""B-spline analytic curvature estimator.

Signed pointwise curvature from a parametric cubic B-spline fitted to a
rasterized 2-D path and differentiated analytically:
``kappa = (x' y'' - y' x'') / (x'^2 + y'^2)^(3/2)``. The derivative and
Frenet stages are checked against SciPy, and the path-to-curvature pipeline
against dense raw-staircase semicircles.

The input path is the raw rasterized skeleton: integer-valued pixel
coordinates after round-to-nearest quantization and adjacent-duplicate
removal. Unlike the Whittaker-Henderson estimator this one takes unresampled
input, so that estimator's post-resample calibration does not carry over.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.bspline.fitpack import evaluate_curve_component
from ciliascope.numerics.bspline.open_spline import (
    ParametricSplineFit,
    fit_parametric_spline,
    non_negative_count,
)
from ciliascope.numerics.geometry import euclidean_sq
from ciliascope.numerics.geometry.path import (
    as_path_array,
    first_non_finite_row,
    total_chord_length_unchecked,
)
from ciliascope.numerics.units import per_px_to_per_um, validate_pixel_size_um

MIN_PATH_LENGTH = 8
"""Minimum path length for B-spline curvature estimation.

A cubic B-spline needs at least ``degree + 1 = 4`` control points and the
chord-length parameterization at least two points. Eight is an acceptance
policy, not an accuracy guarantee: on short consecutive staircase windows of
a rasterized circle, a fit at or above this length can still be off from
the circle's curvature by more than 25 percent. A
path of 8 points leaves ``8 - 2 * trim_k`` output points: 4 at ``trim_k = 2``,
2 at the ``trim_k = 3`` every packaged profile that measures curvature sets,
and none at ``trim_k = 4``, which needs a longer path.
"""

_SPLINE_DEGREE = 3


def bspline_rss_budget_for_path_length(n: int) -> float:
    """Residual-sum-of-squares budget the curvature fit uses for ``n`` raw points.

    Parameters
    ----------
    n : int
        Number of raw path points; a non-negative integer.

    Returns
    -------
    float
        ``n / 6``, in square pixels.

    Raises
    ------
    TypeError, ValueError
        If ``n`` is not a non-negative integer.

    Notes
    -----
    ``n / 6`` is the Reinsch-Dierckx budget ``S = 2 m sigma^2`` with the
    quantization noise ``sigma = sqrt(1/12)`` px of a rasterized path,
    calibrated against the SciPy-equivalence and raw-staircase reference
    fixtures. A relative-error bound needs the realised smoothing parameter
    per cell to compute the effective bandwidth; reading the budget from
    here keeps the bound and the estimator from drifting apart if it is
    recalibrated.
    """
    return float(non_negative_count(n, "n")) / 6.0


def validate_trim(trim_k) -> int:
    """Validate the number of samples trimmed from each end of a profile.

    Parameters
    ----------
    trim_k
        Candidate trim.

    Returns
    -------
    int
        ``trim_k`` as a non-negative int.

    Raises
    ------
    TypeError, ValueError
        If ``trim_k`` is not a non-negative integer.
    """
    return non_negative_count(trim_k, "trim_k")


def fitted_curvature_spline(path: np.ndarray) -> ParametricSplineFit:
    """Shared prechecks and fit of the B-spline curvature and tangent estimators.

    Parameters
    ----------
    path : numpy.ndarray
        Raw ``(N, 2)`` ``(row, col)`` path in pixels.

    Returns
    -------
    ParametricSplineFit
        The cubic spline fitted with the budget
        :func:`bspline_rss_budget_for_path_length`.

    Raises
    ------
    ValueError
        On a wrong column count, fewer than :data:`MIN_PATH_LENGTH` points,
        a non-finite coordinate, a geometrically degenerate path (total
        chord length below 1 px), or a failed fit.

    Notes
    -----
    A path whose total chord is below 1 px spans less than one pixel step:
    the fit returns near-zero derivative vectors and the curvature formula
    would amplify rounding in its denominator into large values that still
    pass a finiteness check. One pixel is the minimum non-trivial chord of a
    rasterized path after adjacent-duplicate removal, since two distinct
    pixels are at least 1 px apart.
    """
    if path.shape[1] != 2:
        raise ValueError(f"path must have exactly 2 columns, got {path.shape[1]}")
    n = path.shape[0]
    if n < MIN_PATH_LENGTH:
        raise ValueError(
            f"input length {n} < minimum {MIN_PATH_LENGTH} for B-spline curvature"
        )
    row = first_non_finite_row(path)
    if row is not None:
        raise ValueError(f"non-finite input coordinate at index {row}")
    if total_chord_length_unchecked(path) < 1.0:
        raise ValueError(
            "path is geometrically degenerate (total chord length below one pixel)"
        )
    fit = fit_parametric_spline(path, bspline_rss_budget_for_path_length(n))
    if fit is None:
        raise ValueError("parametric B-spline fit failed")
    return fit


def trimmed_bounds(n: int, trim_k: int) -> tuple[int, int]:
    """Index range kept after trimming ``trim_k`` samples from each end.

    Parameters
    ----------
    n : int
        Number of samples.
    trim_k : int
        Samples dropped from each end.

    Returns
    -------
    tuple of int
        ``(start, end)``, the half-open range ``[start, end)``.

    Raises
    ------
    ValueError
        If the trim leaves no samples.
    """
    start = min(trim_k, n)
    end = max(n - trim_k, 0)
    if end <= start:
        raise ValueError(
            f"trimming {trim_k} points from each end of {n}-point path leaves no output"
        )
    return start, end


def curvature_bspline(path, pixel_size_um: float, trim_k: int) -> np.ndarray:
    """Signed curvature in 1/um at each retained sample of a fitted cubic B-spline.

    The spline is fitted with the budget
    :func:`bspline_rss_budget_for_path_length` (``N / 6``), differentiated
    analytically at each vertex's chord-length parameter, and its Frenet
    curvature converted from 1/px to 1/um.

    Parameters
    ----------
    path
        Raw ``(N, 2)`` ``(row, col)`` rasterized path in pixels, not
        resampled.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    trim_k : int
        Samples dropped from each end. The accuracy calibration covers
        ``trim_k`` in {3, 4}; other non-negative values are accepted without
        a calibrated accuracy claim.

    Returns
    -------
    numpy.ndarray
        Float64 curvature in 1/um, length ``N - 2 * trim_k``.

    Raises
    ------
    TypeError
        If ``trim_k`` is not an integer.
    ValueError
        On a non-positive or non-finite pixel size, a negative trim, a wrong
        column count, fewer than 8 points, a non-finite coordinate, a path
        whose total chord is under 1 px, a failed fit, a trim that leaves no
        output, or a sample whose tangent vanishes (zero denominator) or
        whose curvature is non-finite.

    Notes
    -----
    ``kappa = (x' y'' - y' x'') / (x'^2 + y'^2)^(3/2)``. The cubed tangent
    norm is computed with ``math.pow(., 1.5)``, the same libm call on every
    build; an overflow there is kept as an infinite denominator, and the
    quotient must still be finite. The denominator is tested for exact
    zero, which happens only where the tangent vanishes (a cusp in the
    parameterisation, or the spline doubling back), so small tangents are
    not discarded.
    """
    array = as_path_array(path)
    trim = validate_trim(trim_k)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    fit = fitted_curvature_spline(array)
    u = fit.parameters
    dx = evaluate_curve_component(fit.knots, fit.coeffs_x, u, _SPLINE_DEGREE, 1)
    dy = evaluate_curve_component(fit.knots, fit.coeffs_y, u, _SPLINE_DEGREE, 1)
    d2x = evaluate_curve_component(fit.knots, fit.coeffs_x, u, _SPLINE_DEGREE, 2)
    d2y = evaluate_curve_component(fit.knots, fit.coeffs_y, u, _SPLINE_DEGREE, 2)
    start, end = trimmed_bounds(array.shape[0], trim)

    out = np.empty(end - start, dtype=np.float64)
    for offset, i in enumerate(range(start, end)):
        dxi = float(dx[i])
        dyi = float(dy[i])
        numerator = dxi * float(d2y[i]) - dyi * float(d2x[i])
        # |tangent|^3 via the platform pow, the same libm call on every
        # build of this estimator.
        try:
            denominator = math.pow(euclidean_sq(dxi, dyi), 1.5)
        except OverflowError:
            # Preserve the IEEE infinite denominator; the quotient below
            # must still be finite before a curvature is returned.
            denominator = math.inf
        # Exactly zero only where the tangent vanishes (a cusp in the
        # parameterisation, or the spline doubling back); an exact test
        # rejects that degeneracy without discarding small tangents.
        if denominator == 0.0:
            raise ValueError(f"non-finite curvature at output index {offset}")
        kappa_per_px = numerator / denominator
        if not math.isfinite(kappa_per_px):
            raise ValueError(f"non-finite curvature at output index {offset}")
        kappa_per_um = per_px_to_per_um(kappa_per_px, pixel_size)
        if not math.isfinite(kappa_per_um):
            raise ValueError(f"non-finite curvature at output index {offset}")
        out[offset] = kappa_per_um
    return out
