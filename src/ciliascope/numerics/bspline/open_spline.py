"""Open parametric B-spline fit of a 2-D path with a searched control count.

The fit evaluates a family of open-uniform spline spaces from ``degree + 1``
controls up to ``min(n, 64)`` and keeps the first, lowest-complexity fit
whose residual sum of squares stays within a budget ``S``, or the
lowest-RSS fit when none does. Each candidate is the fixed-knot
least-squares spline that ``scipy.interpolate.make_lsq_spline`` computes at
that complexity, solved by the Givens QR of
:mod:`~ciliascope.numerics.bspline.fitpack`. Input paths have the row (y)
coordinate in column 0 and the column (x) coordinate in column 1, in pixels.

Notes
-----
The budget is the Reinsch-Dierckx smoothing factor. For a parametric 2-D
path of ``m`` points with per-coordinate noise ``sigma`` the criterion is
``S = 2 m sigma^2``; for raw rasterized paths ``sigma = sqrt(1/12)`` px from
quantization, giving ``S = m / 6`` (Eq. 5.52 with Eq. 6.47 of [1]_). That
reference is scoped to the value of ``S`` and to the Givens primitives; it
is not a claim of parity with FITPACK's adaptive smoothing spline
(``curfit``/``splprep``). Interior knots here are placed open-uniformly and
only their count is searched, which is strictly less expressive than
FITPACK's adaptive knot placement.

The 64-control cap bounds assembly cost. An uncapped SciPy candidate search
confirms that the first fit within ``N / 6`` square pixels lies below the
cap on canonical semicircles of radius 5-200 pixels. This is
fixture-specific evidence, not an accuracy guarantee for arbitrary paths or
zero-budget interpolation. The same panel compares the default 256-sample
polyline with the continuous fitted curve at zero and ``N / 6`` budgets:
zero-budget fits can oscillate between vertices and exceed the panel's
half-pixel sampling target, so 256 samples is not a general accuracy
guarantee.

References
----------
cite-id: dierckx-1993-eq552-smoothing-factor
.. [1] Dierckx 1993, Curve and Surface Fitting with Splines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ciliascope.numerics.bspline.fitpack import (
    chord_length_parameterization,
    _non_negative_integer,
    evaluate_curve_component,
    search_open_control_count,
)
from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import (
    as_path_array,
    first_non_finite_row,
    total_chord_length_unchecked,
)

#: Degree of the cubic basis the measurement path and the checked evaluators use.
_CUBIC = 3


@dataclass(frozen=True)
class ParametricSplineFit:
    """A fitted open parametric spline.

    Attributes
    ----------
    knots : numpy.ndarray
        Knot vector shared by both coordinate components.
    coeffs_x : numpy.ndarray
        Coefficients of the column coordinate (path column 1), in pixels.
    coeffs_y : numpy.ndarray
        Coefficients of the row coordinate (path column 0), in pixels.
    parameters : numpy.ndarray
        Chord-length parameter of each input vertex, on ``[0, 1]``.
    degree : int
        Spline degree the fit used.
    """

    knots: np.ndarray
    coeffs_x: np.ndarray
    coeffs_y: np.ndarray
    parameters: np.ndarray
    degree: int


def select_open_spline_degree(n_vertices: int) -> int:
    """Open-spline degree for a path of ``n_vertices`` vertices.

    A cilium trace lets an annotator place as few as two points, while a
    cubic B-spline needs four controls, a quadratic three, and a straight
    chord two.

    Parameters
    ----------
    n_vertices : int
        Number of path vertices; a non-negative integer.

    Returns
    -------
    int
        ``min(3, max(n_vertices - 1, 0))``. A single vertex gives degree 0,
        which cannot define a curve; :func:`adaptive_spline_input_error`
        rejects it through its ``degree + 1`` minimum.

    Raises
    ------
    TypeError, ValueError
        If ``n_vertices`` is not a non-negative integer.
    """
    n_vertices = non_negative_count(n_vertices, "n_vertices")
    return min(3, max(n_vertices - 1, 0))


def adaptive_spline_input_error(path: np.ndarray, rss_budget: float, degree: int) -> str | None:
    """Why an open fit of ``degree`` would reject these inputs.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path in pixels.
    rss_budget : float
        Residual budget in square pixels.
    degree : int
        Spline degree.

    Returns
    -------
    str or None
        The reason, checked in this order: a wrong column count, fewer than
        ``degree + 1`` vertices, a non-finite or negative budget, a
        non-finite coordinate, coincident vertices (zero total chord).
        ``None`` when the inputs are acceptable.
    """
    if path.shape[1] != 2:
        return f"path must have exactly 2 columns, got {path.shape[1]}"
    min_vertices = degree + 1
    if path.shape[0] < min_vertices:
        return f"path must have at least {min_vertices} vertices, got {path.shape[0]}"
    if not (math.isfinite(rss_budget) and rss_budget >= 0.0):
        return f"rss_budget must be a non-negative finite number, got {float_text(rss_budget)}"
    row = first_non_finite_row(path)
    if row is not None:
        return f"path contains non-finite coordinate at row {row}"
    if total_chord_length_unchecked(path) == 0.0:
        return (
            "path must contain at least two distinct vertices for chord-length "
            "parameterization"
        )
    return None


def _fit_with_degree(path: np.ndarray, rss_budget: float, degree: int) -> ParametricSplineFit | None:
    if adaptive_spline_input_error(path, rss_budget, degree) is not None:
        return None
    u = chord_length_parameterization(path)
    selected = search_open_control_count(u, path[:, 1], path[:, 0], degree, rss_budget)
    if selected is None:
        return None
    knots, coeffs_x, coeffs_y = selected
    return ParametricSplineFit(knots, coeffs_x, coeffs_y, u, degree)


def fit_parametric_spline(path: np.ndarray, rss_budget: float) -> ParametricSplineFit | None:
    """Fit an open parametric cubic B-spline to an ``(N, 2)`` path.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` path in pixels.
    rss_budget : float
        Upper bound on the residual sum of squares summed over both
        coordinates, in square pixels (the Reinsch-Dierckx value is given in
        the module Notes).

    Returns
    -------
    ParametricSplineFit or None
        The fit; ``None`` on fewer than four vertices, a wrong column count,
        a negative or non-finite budget, a non-finite coordinate, coincident
        vertices, or when no candidate solves.
    """
    return _fit_with_degree(path, float(rss_budget), 3)


def fit_adaptive_parametric_spline(
    path: np.ndarray, rss_budget: float
) -> ParametricSplineFit | None:
    """Open parametric fit whose degree follows the vertex count, ``min(3, n - 1)``.

    Four or more vertices keep the cubic basis the measurement path uses,
    three fall back to a quadratic, two fit a straight chord. Budget,
    parameterisation, solve and control-count selection are those of
    :func:`fit_parametric_spline`, which this equals bit for bit at four or
    more vertices.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` path in pixels.
    rss_budget : float
        Residual budget in square pixels.

    Returns
    -------
    ParametricSplineFit or None
        The fit, or ``None`` when :func:`adaptive_spline_input_error`
        rejects the input or no candidate solves.
    """
    return _fit_with_degree(path, float(rss_budget), select_open_spline_degree(path.shape[0]))


def sample_adaptive_parametric_spline(
    path: np.ndarray, n_dense: int, rss_budget: float
) -> np.ndarray | None:
    """Fit :func:`fit_adaptive_parametric_spline` and sample it at ``n_dense`` points.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` path in pixels.
    n_dense : int
        Number of samples.
    rss_budget : float
        Residual budget in square pixels.

    Returns
    -------
    numpy.ndarray or None
        ``(n_dense, 2)`` ``(row, col)`` samples at the uniform parameter
        values ``i / (n_dense - 1)`` on ``[0, 1]``; ``None`` when the fit
        rejects the input or ``n_dense < 2``.

    Raises
    ------
    TypeError, ValueError
        If ``n_dense`` is not a non-negative integer.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    if n_dense < 2:
        return None
    fit = fit_adaptive_parametric_spline(path, rss_budget)
    if fit is None:
        return None
    u_eval = np.arange(n_dense, dtype=np.float64) / float(n_dense - 1)
    xs = evaluate_curve_component(fit.knots, fit.coeffs_x, u_eval, fit.degree, 0)
    ys = evaluate_curve_component(fit.knots, fit.coeffs_y, u_eval, fit.degree, 0)
    return np.column_stack((ys, xs))


def non_negative_count(value, name: str) -> int:
    """Validate a sample, point or order count.

    Parameters
    ----------
    value
        Candidate count.
    name : str
        Argument name used in the error message.

    Returns
    -------
    int
        ``value`` as a non-negative int.

    Raises
    ------
    TypeError
        If ``value`` is not an integer.
    ValueError
        If ``value`` is negative; the message names ``name``.
    """
    return _non_negative_integer(value, name)


def fit_open_parametric_spline_adaptive(
    control_points, n_dense: int = 256, rss_budget: float = 0.0
) -> np.ndarray:
    """Densely sampled open spline through annotator control points.

    The spline degree adapts to the number of points, ``min(3, n - 1)``: four
    or more keep the cubic basis the measurement path uses, three fall back
    to a quadratic, two fit a straight chord. This lets a cilium trace be
    stroked as a smooth centerline from as few as two clicks without
    rejecting short straight cilia. Only the degree adapts; interior knots
    stay open-uniform.

    Parameters
    ----------
    control_points
        ``(N, 2)`` ``(row, col)`` points in pixels.
    n_dense : int, optional
        Number of samples, at least 2.
    rss_budget : float, optional
        Residual budget of the control-count search in square pixels;
        ``0.0`` asks for the closest fit the search offers.

    Returns
    -------
    numpy.ndarray
        ``(n_dense, 2)`` float64 ``(row, col)`` samples at uniform parameter
        values on ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``n_dense`` is not an integer.
    ValueError
        When ``n_dense < 2``, the array is not ``(N, 2)``, fewer than two
        points are given, a coordinate is non-finite, all points coincide,
        the budget is negative or non-finite, or the fit has no solution.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    if n_dense < 2:
        raise ValueError(f"n_dense must be at least 2 to define a curve, got {n_dense}")
    points = as_path_array(control_points)
    if points.shape[1] != 2:
        raise ValueError(
            f"control_points must have shape (N, 2), got ({points.shape[0]}, {points.shape[1]})"
        )
    rss_budget = float(rss_budget)
    degree = select_open_spline_degree(points.shape[0])
    message = adaptive_spline_input_error(points, rss_budget, degree)
    if message is not None:
        raise ValueError(message)
    sampled = sample_adaptive_parametric_spline(points, n_dense, rss_budget)
    if sampled is None:
        raise ValueError(
            "adaptive open B-spline fit could not produce a stable solution for this "
            "path; the adaptive basis requires at least two near-distinct anchor points"
        )
    return sampled


def sample_open_parametric_spline(
    path: np.ndarray, n_dense: int, rss_budget: float
) -> np.ndarray | None:
    """Fit :func:`fit_parametric_spline` and sample it at ``n_dense`` points.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` path in pixels.
    n_dense : int
        Number of samples.
    rss_budget : float
        Residual budget in square pixels.

    Returns
    -------
    numpy.ndarray or None
        ``(n_dense, 2)`` ``(row, col)`` samples at the uniform parameter
        values ``i / (n_dense - 1)`` on ``[0, 1]``; ``None`` when the cubic
        fit rejects the input or ``n_dense < 2``.

    Raises
    ------
    TypeError, ValueError
        If ``n_dense`` is not a non-negative integer.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    if n_dense < 2:
        return None
    fit = fit_parametric_spline(path, rss_budget)
    if fit is None:
        return None
    u_eval = np.arange(n_dense, dtype=np.float64) / float(n_dense - 1)
    xs = evaluate_curve_component(fit.knots, fit.coeffs_x, u_eval, _CUBIC, 0)
    ys = evaluate_curve_component(fit.knots, fit.coeffs_y, u_eval, _CUBIC, 0)
    return np.column_stack((ys, xs))


_CUBIC_FIT_FAILURE = (
    "open B-spline fit could not produce a stable solution for this path; "
    "the cubic basis requires at least four near-distinct anchor points"
)


def _two_column_points(points, name: str) -> np.ndarray:
    array = as_path_array(points)
    if array.shape[1] != 2:
        raise ValueError(
            f"{name} must have shape (N, 2), got ({array.shape[0]}, {array.shape[1]})"
        )
    return array


def fit_open_parametric_spline(
    control_points, n_dense: int = 256, rss_budget: float = 0.0
) -> np.ndarray:
    """Densely sampled open cubic spline through a path's control points.

    Parameters
    ----------
    control_points
        ``(N, 2)`` ``(row, col)`` points in pixels, ``N >= 4``.
    n_dense : int, optional
        Number of samples, at least 2.
    rss_budget : float, optional
        Residual budget of the control-count search in square pixels;
        ``0.0`` asks for the closest fit the search offers.

    Returns
    -------
    numpy.ndarray
        ``(n_dense, 2)`` float64 ``(row, col)`` samples at uniform parameter
        values on ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``n_dense`` is not an integer.
    ValueError
        When ``n_dense < 2``, the array is not ``(N, 2)``, fewer than four
        points are given, a coordinate is non-finite, all points coincide,
        the budget is negative or non-finite, or the fit has no solution.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    if n_dense < 2:
        raise ValueError(f"n_dense must be at least 2 to define a curve, got {n_dense}")
    points = _two_column_points(control_points, "control_points")
    rss_budget = float(rss_budget)
    message = adaptive_spline_input_error(points, rss_budget, _CUBIC)
    if message is not None:
        raise ValueError(message)
    sampled = sample_open_parametric_spline(points, n_dense, rss_budget)
    if sampled is None:
        raise ValueError(_CUBIC_FIT_FAILURE)
    return sampled


def fit_open_parametric_spline_components(control_points, rss_budget: float = 0.0):
    """Fit an open cubic spline and return its pieces.

    The pieces let a caller evaluate the fitted basis in parameter space
    with :func:`evaluate_open_spline` without refitting.

    Parameters
    ----------
    control_points
        ``(N, 2)`` ``(row, col)`` points in pixels, ``N >= 4``.
    rss_budget : float, optional
        Residual budget in square pixels.

    Returns
    -------
    tuple of numpy.ndarray
        ``(knots, coeffs_x, coeffs_y, u)``: ``coeffs_x`` is the column
        component (path column 1), ``coeffs_y`` the row component (path
        column 0), and ``u`` the chord-length parameter of each input point
        on ``[0, 1]``.

    Raises
    ------
    ValueError
        On the inputs :func:`fit_open_parametric_spline` rejects.
    """
    points = _two_column_points(control_points, "control_points")
    rss_budget = float(rss_budget)
    message = adaptive_spline_input_error(points, rss_budget, _CUBIC)
    if message is not None:
        raise ValueError(message)
    fit = fit_parametric_spline(points, rss_budget)
    if fit is None:
        raise ValueError(_CUBIC_FIT_FAILURE)
    return fit.knots, fit.coeffs_x, fit.coeffs_y, fit.parameters


# ---------------------------------------------------------------------------
# Checked evaluation of a cubic spline component
# ---------------------------------------------------------------------------


def _float_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype != np.float64:
        raise TypeError(f"{name} must be a float64 numpy.ndarray with shape (N,)")
    return array


def _ensure_finite(name: str, values: np.ndarray) -> None:
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        index = int(bad[0])
        raise ValueError(
            f"{name} contains non-finite value at index {index}: {float_text(values[index])}"
        )


def validate_cubic_spline_component(knots: np.ndarray, coeffs: np.ndarray) -> None:
    """Check that ``knots`` and ``coeffs`` form a cubic B-spline.

    Parameters
    ----------
    knots, coeffs : numpy.ndarray
        Knot vector and coefficients of one component.

    Raises
    ------
    ValueError
        Unless there are at least four coefficients and exactly
        ``len(coeffs) + 4`` nondecreasing knots whose domain
        ``[knots[3], knots[len(coeffs)]]`` has positive length.
    """
    if coeffs.shape[0] < _CUBIC + 1:
        raise ValueError(
            "coeffs must contain at least 4 cubic B-spline coefficients, got "
            f"{coeffs.shape[0]}"
        )
    if knots.shape[0] != coeffs.shape[0] + _CUBIC + 1:
        raise ValueError(
            "knots length must equal coeffs length + 4 for a cubic B-spline; got knots "
            f"length {knots.shape[0]} and coeffs length {coeffs.shape[0]}"
        )
    decreasing = np.flatnonzero(knots[:-1] > knots[1:])
    if decreasing.size:
        i = int(decreasing[0]) + 1
        raise ValueError(
            f"knots must be nondecreasing; knot {i - 1} ({float_text(knots[i - 1])}) is "
            f"greater than knot {i} ({float_text(knots[i])})"
        )
    left = float(knots[_CUBIC])
    right = float(knots[coeffs.shape[0]])
    if left >= right:
        raise ValueError(
            "knots must define a positive cubic B-spline domain; got "
            f"[{float_text(left)}, {float_text(right)}]"
        )


def checked_spline_inputs(knots, coeffs, u_eval, deriv):
    """Marshal and check the inputs the open and periodic evaluators share.

    The knot-coefficient structure is left to each evaluator's validator.

    Parameters
    ----------
    knots, coeffs, u_eval
        1-D float64 arrays.
    deriv
        Derivative order: 0, 1 or 2.

    Returns
    -------
    tuple
        ``(knots, coeffs, u_eval, deriv)``.

    Raises
    ------
    TypeError
        If an array is not a 1-D float64 array, or ``deriv`` is not an
        integer.
    ValueError
        If ``deriv`` is negative or above 2, or a knot, coefficient or
        parameter is non-finite.
    """
    knots = _float_vector(knots, "knots")
    coeffs = _float_vector(coeffs, "coeffs")
    u_eval = _float_vector(u_eval, "u_eval")
    deriv = non_negative_count(deriv, "deriv")
    if deriv > 2:
        raise ValueError(f"deriv must be 0, 1, or 2; got {deriv}")
    _ensure_finite("knots", knots)
    _ensure_finite("coeffs", coeffs)
    _ensure_finite("u_eval", u_eval)
    return knots, coeffs, u_eval, deriv


def evaluate_open_spline(knots, coeffs, u_eval, deriv: int = 0) -> np.ndarray:
    """Values of an open cubic B-spline component, or of its first or second derivative.

    Parameters
    ----------
    knots, coeffs
        1-D float64 knot vector and coefficients of one component.
    u_eval
        1-D float64 parameter values, dimensionless.
    deriv : int, optional
        0 for the position component, 1 for the first and 2 for the second
        derivative with respect to ``u``.

    Returns
    -------
    numpy.ndarray
        Values at ``u_eval``. Positions inherit the coefficient units
        (pixels for fitted paths); derivatives are in pixels per ``u`` or
        ``u^2`` for those paths. The open-uniform basis is supported only on
        its knot domain, so a parameter outside it evaluates to zero; a
        closed contour's spline wraps its parameter instead
        (:func:`ciliascope.numerics.bspline.periodic.evaluate_periodic_spline`).

    Raises
    ------
    TypeError
        If an array is not 1-D float64, or ``deriv`` is not an integer.
    ValueError
        For a derivative order outside 0-2, a non-finite knot, coefficient
        or parameter, or a malformed cubic knot-coefficient pair.
    """
    knots, coeffs, u_eval, deriv = checked_spline_inputs(knots, coeffs, u_eval, deriv)
    validate_cubic_spline_component(knots, coeffs)
    return evaluate_curve_component(knots, coeffs, u_eval, _CUBIC, deriv)
