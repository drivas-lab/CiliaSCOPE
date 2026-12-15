"""Periodic cubic B-spline fit of a closed 2-D contour.

SciPy's ``splprep(per=True)`` first makes the last sample equal to the first,
then FITPACK's periodic path fits the first ``m - 1`` samples: the duplicate
closing sample defines the end of the parameter interval but is not an
independent least-squares row. This module follows the same convention. The
periodic knot vector is anchored to the closed chord-length parameters and
extended by one period on each side. The fit solves a linear system with the
coefficient wrap ``c[i + n] = c[i]`` for ``i = 0, 1, 2`` built in (``n``
independent coefficients of a cubic): the wrapped basis columns are folded
into the independent ones before solving, so continuity of position, first
and second derivative across the seam is structural. The convention is
cross-checked against SciPy 1.17.1 ``splprep(per=True, task=-1, t=t)`` and
Netlib Dierckx ``parcur.f``.

Input coordinates: column 0 is the row (y), column 1 the column (x), in
pixels.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.bspline.fitpack import (
    _basis_values,
    _evaluate_component,
    _givens_least_squares,
    _non_negative_integer,
    _finite_spline_values,
    _finite_vector,
)
from ciliascope.numerics._text import float_text
from ciliascope.numerics.bspline.open_spline import (
    adaptive_spline_input_error,
    checked_spline_inputs,
    non_negative_count,
    validate_cubic_spline_component,
)
from ciliascope.numerics.geometry.path import as_path_array, cumulative_chord_length_unchecked

_DEGREE = 3

# A zero residual budget asks for interpolation, which floating point reaches
# only up to rounding: an RSS at or below 1e-16 square pixels, which bounds
# every residual by 1e-8 px, counts as meeting a zero budget.
# The reference comparison uses an independent SciPy solve on circles of
# radius 5-200 px with 8-64 source vertices. An absolute tolerance
# gives different relative accuracy at different coordinate scales.
_ZERO_RSS_TOLERANCE = 1e-16


@cached_njit
def _periodic_knots_from_parameters(u_closed, independent_count, degree):
    """Periodic knot vector anchored on the closed chord-length parameters.

    The ``independent_count + 1`` central knots are ``u_closed`` at indices
    ``floor(j * m / n)`` (and the closing parameter ``1.0`` last), with
    ``m = len(u_closed) - 1`` unique samples and ``n`` independent
    coefficients; ``degree`` knots on each side repeat the central span
    shifted by one period. Returns ``(knots, ok)``; ``ok`` is false when the
    central knots do not run strictly increasing from 0 to 1.
    """
    unique_count = u_closed.shape[0] - 1
    knots = np.zeros(independent_count + 2 * degree + 1, dtype=np.float64)
    if independent_count < degree + 1 or independent_count > unique_count:
        return knots, False
    central = np.empty(independent_count + 1, dtype=np.float64)
    for j in range(independent_count + 1):
        if j == independent_count:
            idx = unique_count
        else:
            idx = (j * unique_count) // independent_count
        central[j] = u_closed[idx]
    if central[0] != 0.0 or central[independent_count] != 1.0:
        return knots, False
    for j in range(independent_count):
        if central[j] >= central[j + 1]:
            return knots, False
    for i in range(independent_count + 1):
        knots[degree + i] = central[i]
    for j in range(1, degree + 1):
        knots[degree - j] = central[independent_count - j] - 1.0
        knots[degree + independent_count + j] = central[j] + 1.0
    return knots, True


@cached_njit
def _periodic_design_matrix(knots, independent_count, degree, u):
    """Basis matrix with the ``degree`` wrapped columns folded onto the first ones.

    Row ``k`` holds ``N_i(u_k)`` for ``i < n`` with ``N_{n+j}(u_k)`` added to
    column ``j`` for ``j < degree``.
    """
    full_count = independent_count + degree
    out = np.empty((u.shape[0], independent_count), dtype=np.float64)
    work = np.empty(full_count + degree, dtype=np.float64)
    for k in range(u.shape[0]):
        _basis_values(knots, full_count, degree, u[k], work)
        for i in range(independent_count):
            out[k, i] = work[i]
        for j in range(degree):
            out[k, j] += work[independent_count + j]
    return out


@cached_njit
def _wrap_coefficients(independent, degree):
    n = independent.shape[0]
    coeffs = np.empty(n + degree, dtype=np.float64)
    for i in range(n):
        coeffs[i] = independent[i]
    for j in range(degree):
        coeffs[n + j] = independent[j]
    return coeffs


@cached_njit
def _fit_periodic_pair_kernel(u_closed, x_closed, y_closed, independent_count, degree):
    """One periodic candidate fit; ``(knots, coeffs_x, coeffs_y, rss, ok)``.

    The last (closing) sample is excluded from the rows. The RSS evaluates
    the wrapped spline at the fitted rows and sums each component's squared
    residuals from ``-0.0`` in row order, then adds the two.
    """
    fit_rows = u_closed.shape[0] - 1
    u = u_closed[:fit_rows].copy()
    empty = np.zeros(0, dtype=np.float64)
    knots, ok = _periodic_knots_from_parameters(u_closed, independent_count, degree)
    if not ok:
        return knots, empty, empty, 0.0, False
    basis = _periodic_design_matrix(knots, independent_count, degree, u)
    values = np.empty((fit_rows, 2), dtype=np.float64)
    for k in range(fit_rows):
        values[k, 0] = x_closed[k]
        values[k, 1] = y_closed[k]
    independent, solved = _givens_least_squares(basis, values)
    if not solved:
        return knots, empty, empty, 0.0, False
    coeffs_x = _wrap_coefficients(independent[:, 0].copy(), degree)
    coeffs_y = _wrap_coefficients(independent[:, 1].copy(), degree)
    fitted_x = _evaluate_component(knots, coeffs_x, u, degree, 0)
    fitted_y = _evaluate_component(knots, coeffs_y, u, degree, 0)
    rss_x = -0.0
    for k in range(fit_rows):
        d = fitted_x[k] - values[k, 0]
        rss_x += d * d
    rss_y = -0.0
    for k in range(fit_rows):
        d = fitted_y[k] - values[k, 1]
        rss_y += d * d
    rss = rss_x + rss_y
    finite = np.isfinite(rss) and np.isfinite(coeffs_x).all() and np.isfinite(coeffs_y).all()
    return knots, coeffs_x, coeffs_y, rss, finite


@cached_njit
def _rss_within_budget(rss, rss_budget, zero_tolerance):
    return rss <= rss_budget or (rss_budget == 0.0 and rss <= zero_tolerance)


@cached_njit
def _search_periodic_control_count(
    u_closed, x_closed, y_closed, degree, min_controls, max_controls, rss_budget, zero_tolerance
):
    """First candidate, in increasing independent-coefficient count, within budget.

    Unlike the open fit there is no lowest-RSS fallback: a closed contour
    that no candidate fits within budget is rejected. Returns
    ``(count, knots, coeffs_x, coeffs_y)`` with ``count == -1`` on rejection.
    """
    empty = np.zeros(0, dtype=np.float64)
    for count in range(min_controls, max_controls + 1):
        knots, coeffs_x, coeffs_y, rss, ok = _fit_periodic_pair_kernel(
            u_closed, x_closed, y_closed, count, degree
        )
        if ok and _rss_within_budget(rss, rss_budget, zero_tolerance):
            return count, knots, coeffs_x, coeffs_y
    return -1, empty, empty, empty


def _close_path(path: np.ndarray) -> np.ndarray:
    """``path`` with a copy of its first vertex appended, unless already closed."""
    n = path.shape[0]
    if path[0, 0] == path[n - 1, 0] and path[0, 1] == path[n - 1, 1]:
        return path.copy()
    return np.vstack((path, path[0:1]))


def _closed_chord_parameters(closed: np.ndarray) -> np.ndarray | None:
    """Chord-length parameters of a closed path on ``[0, 1]``; ``None`` if degenerate."""
    if closed.shape[0] < 2:
        return None
    cumulative = cumulative_chord_length_unchecked(closed)
    total = float(cumulative[-1])
    if total == 0.0:
        return None
    return cumulative / total


def fit_periodic_spline_components(path: np.ndarray, rss_budget: float):
    """Fit a periodic parametric cubic spline to a closed contour.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` contour in pixels, in traversal order. An
        open contour gets a copy of its first vertex appended for the
        parameterisation; a supplied closing duplicate is kept.
    rss_budget : float
        Residual sum over both coordinates, in square pixels; ``0.0`` asks
        for interpolation.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(knots, coeffs_x, coeffs_y, u)``: coefficients in pixels including
        their three wrapped entries, and the dimensionless closed
        chord-length parameters. ``None`` when the contour has fewer than
        four unique vertices, a non-finite coordinate, a negative or
        non-finite budget, zero total chord length, or no candidate within
        budget.

    Notes
    -----
    Independent coefficient counts run from 4 up to the number of unique
    vertices when ``rss_budget == 0`` (interpolation), otherwise up to
    ``min(unique, 64)``; the first count whose RSS is within budget is
    used. Unlike the open fit there is no lowest-RSS fallback. A zero budget
    is met by an RSS at or below 1e-16 square pixels.
    """
    degree = _DEGREE
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < degree + 1:
        return None
    if not (np.isfinite(rss_budget) and rss_budget >= 0.0):
        return None
    if not np.isfinite(path).all():
        return None
    closed = _close_path(path)
    unique_count = closed.shape[0] - 1
    if unique_count < degree + 1:
        return None
    u = _closed_chord_parameters(closed)
    if u is None:
        return None
    min_controls = degree + 1
    # The reference for this cap is an uncapped SciPy search on rasterized circles.
    max_controls = unique_count if rss_budget == 0.0 else min(max(unique_count, min_controls), 64)
    count, knots, coeffs_x, coeffs_y = _search_periodic_control_count(
        u,
        np.ascontiguousarray(closed[:, 1]),
        np.ascontiguousarray(closed[:, 0]),
        degree,
        min_controls,
        max_controls,
        float(rss_budget),
        _ZERO_RSS_TOLERANCE,
    )
    if count < 0:
        return None
    return knots, coeffs_x, coeffs_y, u


def evaluate_periodic_component(knots, coeffs, u_eval, deriv: int) -> np.ndarray:
    """Periodic spline component (or derivative) at parameters wrapped into ``[0, 1)``.

    Parameters
    ----------
    knots, coeffs
        Finite knot vector and coefficients of a cubic spline.
    u_eval
        Finite, dimensionless parameters. Each is reduced by the Euclidean
        remainder modulo 1, so ``u = 1`` evaluates at the same point as
        ``u = 0``; a remainder that rounds up to exactly 1 is mapped to 0.
    deriv : int
        Derivative order with respect to ``u``.

    Returns
    -------
    numpy.ndarray
        Values in the coefficient units, per ``u`` or ``u^2`` for
        derivatives.

    Raises
    ------
    TypeError
        If ``deriv`` is not an integer.
    ValueError
        On a negative ``deriv``, a non-finite or non-1-D vector, a malformed
        cubic knot-coefficient pair, or a non-finite result.
    """
    deriv = _non_negative_integer(deriv, "deriv")
    knots = _finite_vector(knots, "knots")
    coeffs = _finite_vector(coeffs, "coeffs")
    u = _finite_vector(u_eval, "u_eval")
    validate_cubic_spline_component(knots, coeffs)
    wrapped = np.fmod(u, 1.0)
    wrapped = np.where(wrapped < 0.0, wrapped + 1.0, wrapped)
    # Addition can round a tiny negative remainder to exactly one.
    wrapped = np.where(wrapped == 1.0, 0.0, wrapped)
    wrapped = np.where(np.isfinite(u), wrapped, u)
    return _finite_spline_values(_evaluate_component(
        np.ascontiguousarray(knots, dtype=np.float64),
        np.ascontiguousarray(coeffs, dtype=np.float64),
        np.ascontiguousarray(wrapped),
        _DEGREE,
        deriv,
    ))


def sample_periodic_parametric_spline(
    path: np.ndarray, n_dense: int, rss_budget: float
) -> np.ndarray | None:
    """Fit a closed contour and sample it at ``n_dense`` uniform parameters ``i / n_dense``.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` contour in pixels.
    n_dense : int
        Number of samples.
    rss_budget : float
        Residual budget in square pixels.

    Returns
    -------
    numpy.ndarray or None
        ``(n_dense, 2)`` ``(row, col)`` samples, or ``None`` when the fit
        rejects the contour or ``n_dense < 3``.

    Raises
    ------
    TypeError, ValueError
        If ``n_dense`` is not a non-negative integer.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    if n_dense < 3:
        return None
    fitted = fit_periodic_spline_components(path, rss_budget)
    if fitted is None:
        return None
    knots, coeffs_x, coeffs_y, _ = fitted
    u_eval = np.arange(n_dense, dtype=np.float64) / float(n_dense)
    x = evaluate_periodic_component(knots, coeffs_x, u_eval, 0)
    y = evaluate_periodic_component(knots, coeffs_y, u_eval, 0)
    return np.column_stack((y, x))


def fit_periodic_parametric_spline(
    outline_vertices, n_dense: int = 256, rss_budget: float = 0.0
) -> np.ndarray:
    """Densely sampled closed periodic cubic spline through a contour's vertices.

    Parameters
    ----------
    outline_vertices
        ``(N, 2)`` ``(row, col)`` vertices in pixels, in traversal order.
    n_dense : int, optional
        Number of samples, at least 3. The default 256-point polygon is
        compared with the continuous spline on circles of radius 5 to 200 px.
    rss_budget : float, optional
        Residual budget in square pixels, summed over both coordinates. With
        the default ``0.0`` the spline interpolates every vertex.

    Returns
    -------
    numpy.ndarray
        ``(n_dense, 2)`` float64 ``(row, col)`` samples at parameters
        ``i / n_dense``, so the first sample is not repeated at the end.

    Raises
    ------
    TypeError
        If ``n_dense`` is not an integer.
    ValueError
        When the array is not ``(N, 2)``, or when the fit rejects the
        contour: fewer than four non-coincident finite vertices,
        ``n_dense < 3``, or a negative or non-finite ``rss_budget``.
    """
    n_dense = non_negative_count(n_dense, "n_dense")
    vertices = as_path_array(outline_vertices)
    if vertices.shape[1] != 2:
        raise ValueError(
            "outline_vertices must have shape (N, 2), got "
            f"({vertices.shape[0]}, {vertices.shape[1]})"
        )
    sampled = sample_periodic_parametric_spline(vertices, n_dense, float(rss_budget))
    if sampled is None:
        raise ValueError(
            "periodic B-spline fit rejected the contour; require at least four "
            "finite non-coincident vertices, n_dense >= 3, and a nonnegative finite rss_budget"
        )
    return sampled


def fit_periodic_parametric_spline_components(outline_vertices, rss_budget: float = 0.0):
    """Fit a closed contour and return its pieces.

    The pieces let a caller evaluate the periodic basis without refitting.

    Parameters
    ----------
    outline_vertices
        ``(N, 2)`` ``(row, col)`` vertices in pixels, in traversal order.
    rss_budget : float, optional
        Residual budget in square pixels.

    Returns
    -------
    tuple of numpy.ndarray
        ``(knots, coeffs_x, coeffs_y, u)``. ``coeffs_x`` is the column
        component (column 1) and ``coeffs_y`` the row component (column 0),
        in pixels; both include the three wrapped entries ``c[n + i] = c[i]``
        that :func:`evaluate_periodic_spline` checks, which carry position,
        first and second derivative continuously across the seam. ``u``
        holds the closed chord-length parameters on ``[0, 1]``.

    Raises
    ------
    ValueError
        When the array is not ``(N, 2)``, fewer than four vertices are
        given, a coordinate is non-finite, all vertices coincide, the budget
        is negative or non-finite, or the fit has no solution.
    """
    vertices = as_path_array(outline_vertices)
    if vertices.shape[1] != 2:
        raise ValueError(
            "outline_vertices must have shape (N, 2), got "
            f"({vertices.shape[0]}, {vertices.shape[1]})"
        )
    rss_budget = float(rss_budget)
    message = adaptive_spline_input_error(vertices, rss_budget, _DEGREE)
    if message is not None:
        raise ValueError(message)
    fitted = fit_periodic_spline_components(vertices, rss_budget)
    if fitted is None:
        raise ValueError(
            "periodic B-spline fit could not produce a stable solution; the cubic basis "
            "requires at least four near-distinct anchor points distributed around a "
            "closed contour"
        )
    return fitted


def validate_periodic_cubic_spline_component(knots: np.ndarray, coeffs: np.ndarray) -> None:
    """Check that ``knots`` and ``coeffs`` form a periodic cubic spline.

    Parameters
    ----------
    knots, coeffs : numpy.ndarray
        Knot vector and coefficients of one component.

    Raises
    ------
    ValueError
        Unless, on top of the open cubic structure, there are at least seven
        coefficients whose last three repeat the first three exactly, a
        central knot domain of exactly ``[0, 1]`` with strictly increasing
        central knots, and three knots on each side that extend the central
        ones by exactly one period.
    """
    validate_cubic_spline_component(knots, coeffs)
    degree = _DEGREE
    if coeffs.shape[0] < 2 * degree + 1:
        raise ValueError(
            "periodic cubic B-spline coeffs must contain at least 7 wrapped coefficients, "
            f"got {coeffs.shape[0]}"
        )
    independent = coeffs.shape[0] - degree
    for j in range(degree):
        wrapped = coeffs[independent + j]
        source = coeffs[j]
        if wrapped != source:
            raise ValueError(
                f"periodic coefficient wrap mismatch at coeff {independent + j}: expected "
                f"{float_text(source)}, got {float_text(wrapped)}"
            )
    if knots[degree] != 0.0 or knots[degree + independent] != 1.0:
        raise ValueError("periodic cubic B-spline knots must have central domain [0, 1]")
    for i in range(degree + 1, degree + independent + 1):
        if knots[i - 1] >= knots[i]:
            raise ValueError(
                "periodic cubic B-spline central knots must be strictly increasing; knot "
                f"{i - 1} ({float_text(knots[i - 1])}) is not less than knot {i} "
                f"({float_text(knots[i])})"
            )
    for j in range(1, degree + 1):
        left = knots[degree - j]
        expected_left = knots[degree + independent - j] - 1.0
        if left != expected_left:
            raise ValueError(
                "periodic cubic B-spline left knot extension mismatch at knot "
                f"{degree - j}: expected {float_text(expected_left)}, got {float_text(left)}"
            )
        right = knots[degree + independent + j]
        expected_right = knots[degree + j] + 1.0
        if right != expected_right:
            raise ValueError(
                "periodic cubic B-spline right knot extension mismatch at knot "
                f"{degree + independent + j}: expected {float_text(expected_right)}, got "
                f"{float_text(right)}"
            )


def evaluate_periodic_spline(knots, coeffs, u_eval, deriv: int = 0) -> np.ndarray:
    """Values of a periodic cubic spline component, or of its first or second derivative.

    Parameters
    ----------
    knots, coeffs
        1-D float64 knot vector and coefficients of a periodic cubic.
    u_eval
        1-D float64 parameters, wrapped into ``[0, 1)`` first, so ``u = 1``
        evaluates at the same point as ``u = 0`` and ``u = -0.1`` as
        ``u = 0.9``.
    deriv : int, optional
        0 for the position component, 1 for the first and 2 for the second
        derivative with respect to dimensionless ``u``.

    Returns
    -------
    numpy.ndarray
        Values in the coefficient units (pixels for fitted paths).

    Raises
    ------
    TypeError
        If an array is not 1-D float64, or ``deriv`` is not an integer.
    ValueError
        For a derivative order outside 0-2, a non-finite knot, coefficient
        or parameter, or knots and coefficients that do not form a periodic
        cubic (:func:`validate_periodic_cubic_spline_component`), such as
        the components of an open fit.
    """
    knots, coeffs, u_eval, deriv = checked_spline_inputs(knots, coeffs, u_eval, deriv)
    validate_periodic_cubic_spline_component(knots, coeffs)
    return evaluate_periodic_component(knots, coeffs, u_eval, deriv)
