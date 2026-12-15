"""B-spline primitives: knots, basis, fixed-knot least squares and evaluation.

The least-squares solve is a direct Givens-rotation QR reduction of the
design matrix, following Dierckx's public-domain FITPACK Fortran primitives
``fpgivs``, ``fprota`` and ``fpback`` (Netlib,
https://www.netlib.org/dierckx/). Evaluation uses the Cox-de Boor recursion
and the standard B-spline differentiation formula (de Boor, "A Practical
Guide to Splines", Ch. X).

Notes
-----
Floating-point policy. Every sum is accumulated left to right in the order the formula is written,
starting from ``-0.0`` where it sums a sequence of products (the IEEE neutral
element, so an all-zero sum keeps its sign) and from ``0.0`` where the
recursion adds terms into a running value. No sum is pairwise or vectorised,
and no multiply-add is fused, so the fitted coefficients and every derived
curvature, tangent and length are reproducible to the last bit across
platforms with correctly rounded ``sqrt``.

The exact-zero tests (knot-span denominators, the exact terminal-knot right
boundary, Givens pivots, back-substitution diagonals) are exact on purpose:
open-uniform knots on ``[0, 1]`` differ by either exactly ``0.0`` (the
repeated end knots) or at least ``1 / (n_internal + 1)``, and both the knots
and the chord-length parameters come from integer-indexed arithmetic, so a
fuzzy tolerance could only mask a genuine knot collapse.

The kernels are compiled with numba. The control-count searches fit one
candidate spline per control count, up to one per vertex for the periodic
interpolation the closed-contour editing tool runs while a boundary is being
placed; interpreted, these scalar loops run about a hundred times slower than
compiled.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.geometry.path import cumulative_chord_length_unchecked

_EMPTY_1D = np.zeros(0, dtype=np.float64)
_EMPTY_2D = np.zeros((0, 0), dtype=np.float64)


@dataclass(frozen=True)
class SplineFit:
    """One fixed-knot least-squares fit of both coordinate components.

    Attributes
    ----------
    knots : numpy.ndarray
        Knot vector shared by both components.
    coeffs_x : numpy.ndarray
        Coefficients of the column component.
    coeffs_y : numpy.ndarray
        Coefficients of the row component.
    rss : float
        Residual sum of squares summed over both components, in square
        pixels.
    """

    knots: np.ndarray
    coeffs_x: np.ndarray
    coeffs_y: np.ndarray
    rss: float


# ---------------------------------------------------------------------------
# Compiled kernels
# ---------------------------------------------------------------------------


@cached_njit
def _open_uniform_knots_kernel(control_count, degree):
    """Clamped open-uniform knot vector on ``[0, 1]`` for ``control_count`` controls.

    ``degree + 1`` zeros, ``degree + 1`` ones, and ``control_count - degree - 1``
    interior knots at ``j / (n_internal + 1)``. Length
    ``control_count + degree + 1``.
    """
    knot_count = control_count + degree + 1
    knots = np.zeros(knot_count, dtype=np.float64)
    internal = control_count - (degree + 1)
    if internal < 0:
        internal = 0
    for i in range(degree + 1):
        knots[knot_count - 1 - i] = 1.0
    for j in range(internal):
        knots[degree + 1 + j] = float(j + 1) / float(internal + 1)
    return knots


@cached_njit
def _basis_values(knots, n_basis, degree, u, work):
    """Fill ``work[:n_basis]`` with the basis values ``N_{i,degree}(u)``.

    Cox-de Boor recursion evaluated bottom-up: level 0 is the half-open
    indicator of each knot span, with the last non-degenerate span closed at
    the terminal knot so a clamped basis includes its right endpoint.
    Interior knots retain their half-open convention. Each
    higher level combines two lower-level values exactly as the recursive
    definition does, skipping a term whose knot-span denominator is exactly
    zero (that term's basis function vanishes identically). Every
    ``N_{i,d}(u)`` is a function of ``(i, d, u)`` alone, so the bottom-up
    table equals the recursive evaluation bit for bit. ``work`` must hold at
    least ``n_basis + degree`` entries.
    """
    m = n_basis + degree
    for i in range(m):
        left = knots[i]
        right = knots[i + 1]
        at_right_boundary = u == knots[m] and right == knots[m] and left < knots[m]
        if (left <= u and u < right) or at_right_boundary:
            work[i] = 1.0
        else:
            work[i] = 0.0
    for d in range(1, degree + 1):
        for i in range(m - d):
            value = 0.0
            left_denom = knots[i + d] - knots[i]
            if left_denom != 0.0:
                value += (u - knots[i]) / left_denom * work[i]
            right_denom = knots[i + d + 1] - knots[i + 1]
            if right_denom != 0.0:
                value += (knots[i + d + 1] - u) / right_denom * work[i + 1]
            work[i] = value


@cached_njit
def _design_matrix_kernel(knots, control_count, degree, u):
    """``(len(u), control_count)`` matrix of basis values at each parameter."""
    n = u.shape[0]
    out = np.empty((n, control_count), dtype=np.float64)
    work = np.empty(control_count + degree, dtype=np.float64)
    for k in range(n):
        _basis_values(knots, control_count, degree, u[k], work)
        for i in range(control_count):
            out[k, i] = work[i]
    return out


@cached_njit
def _fpgivs(piv, ww):
    """Givens parameters ``(cos, sin, dd)`` with ``dd = sqrt(piv^2 + ww^2)``.

    Dierckx ``fpgivs.f``: the smaller of ``|piv|`` and ``ww`` is divided by
    the larger before squaring, so neither overflows nor underflows. ``ww``
    is never negative (zero at start, otherwise a previous ``dd``).
    """
    store = abs(piv)
    if store >= ww:
        t = ww / piv
        dd = store * np.sqrt(1.0 + t * t)
    else:
        t = piv / ww
        dd = ww * np.sqrt(1.0 + t * t)
    return ww / dd, piv / dd, dd


@cached_njit
def _givens_least_squares(basis, values):
    """Least-squares coefficients for each column of ``values`` against ``basis``.

    Each data row is absorbed into the accumulating upper-triangular ``R``
    column by column: a Givens rotation (``fpgivs``) zeros the row's entry
    against ``R``'s diagonal and is applied (``fprota``: ``a' = cos*a - sin*b``,
    ``b' = cos*b + sin*a``) to the rest of the row, to ``R``'s row, and to the
    running ``Q^T y``. ``R`` is dense; a zero pivot is skipped exactly, which
    recovers the banded cost on B-spline rows. Back substitution (``fpback``)
    then solves ``R c = Q^T y``. ``R`` depends only on ``basis``, so the
    right-hand sides share one reduction.

    Returns ``(coefficients, ok)``; ``ok`` is false when a diagonal of ``R``
    is exactly zero, i.e. the design matrix is rank deficient and the
    least-squares solution is not unique.
    """
    n_rows = basis.shape[0]
    nc = basis.shape[1]
    n_rhs = values.shape[1]
    r = np.zeros((nc, nc), dtype=np.float64)
    qty = np.zeros((nc, n_rhs), dtype=np.float64)
    h = np.empty(nc, dtype=np.float64)
    yi = np.empty(n_rhs, dtype=np.float64)
    for k in range(n_rows):
        for i in range(nc):
            h[i] = basis[k, i]
        for m in range(n_rhs):
            yi[m] = values[k, m]
        for j in range(nc):
            piv = h[j]
            if piv == 0.0:
                continue
            ww = r[j, j]
            cos, sin, dd = _fpgivs(piv, ww)
            r[j, j] = dd
            for m in range(n_rhs):
                a0 = yi[m]
                b0 = qty[j, m]
                yi[m] = cos * a0 - sin * b0
                qty[j, m] = cos * b0 + sin * a0
            for i in range(j + 1, nc):
                a0 = h[i]
                b0 = r[j, i]
                h[i] = cos * a0 - sin * b0
                r[j, i] = cos * b0 + sin * a0
    coeffs = np.zeros((nc, n_rhs), dtype=np.float64)
    for m in range(n_rhs):
        for i in range(nc - 1, -1, -1):
            diag = r[i, i]
            if diag == 0.0:
                return coeffs, False
            s = qty[i, m]
            for j in range(i + 1, nc):
                s -= r[i, j] * coeffs[j, m]
            coeffs[i, m] = s / diag
    return coeffs, True


@cached_njit
def _evaluate_component(knots, coeffs, u_eval, degree, deriv):
    """Spline component (or its ``deriv``-th derivative) at each ``u_eval``.

    Differentiation transforms the coefficients,
    ``c'_i = k (c_{i+1} - c_i) / (t_{i+k+1} - t_{i+1})``, drops the end knots
    and lowers the degree; a zero knot-span denominator (repeated end knots)
    gives a zero coefficient. Differentiating a degree-0 spline gives zero.
    Each value is ``sum_i c_i N_{i,k}(u)`` summed from ``-0.0`` in index
    order. Parameters outside the span of the knot vector evaluate to zero.
    """
    t = knots
    c = coeffs
    deg = degree
    for _ in range(deriv):
        if deg == 0 or c.shape[0] < 2 or t.shape[0] < 2:
            return np.zeros(u_eval.shape[0], dtype=np.float64)
        derived = np.empty(c.shape[0] - 1, dtype=np.float64)
        for i in range(c.shape[0] - 1):
            denom = t[i + deg + 1] - t[i + 1]
            if denom == 0.0:
                derived[i] = 0.0
            else:
                derived[i] = float(deg) * (c[i + 1] - c[i]) / denom
        c = derived
        t = t[1 : t.shape[0] - 1].copy()
        deg -= 1
    n_coeffs = c.shape[0]
    out = np.empty(u_eval.shape[0], dtype=np.float64)
    work = np.empty(n_coeffs + deg, dtype=np.float64)
    for k in range(u_eval.shape[0]):
        _basis_values(t, n_coeffs, deg, u_eval[k], work)
        s = -0.0
        for i in range(n_coeffs):
            s += c[i] * work[i]
        out[k] = s
    return out


@cached_njit
def _total_order_key(value):
    """Integer key ordering floats as IEEE 754 ``totalOrder`` does.

    ``-NaN < -inf < ... < -0.0 < +0.0 < ... < +inf < +NaN``: the bit pattern
    read as a signed integer, with the magnitude bits flipped for negative
    values.
    """
    holder = np.empty(1, dtype=np.float64)
    holder[0] = value
    bits = holder.view(np.int64)[0]
    return bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)


@cached_njit
def _residual_sum_of_squares(basis, coeffs, values):
    """``sum_k (B c - y)_k^2`` per component, added over components.

    The fitted value at each row is the row-by-coefficient dot product summed
    from ``-0.0`` in column order; each component's squared residuals are
    summed from ``-0.0`` in row order; the two component sums are then added.
    """
    n_rows = basis.shape[0]
    nc = basis.shape[1]
    total = 0.0
    for m in range(values.shape[1]):
        component = -0.0
        for k in range(n_rows):
            fitted = -0.0
            for i in range(nc):
                fitted += basis[k, i] * coeffs[i, m]
            d = fitted - values[k, m]
            component += d * d
        if m == 0:
            total = component
        else:
            total = total + component
    return total


@cached_njit
def _fit_pair_kernel(u, values, control_count, degree):
    knots = _open_uniform_knots_kernel(control_count, degree)
    basis = _design_matrix_kernel(knots, control_count, degree, u)
    coeffs, ok = _givens_least_squares(basis, values)
    if not ok:
        return knots, coeffs, 0.0, False
    rss = _residual_sum_of_squares(basis, coeffs, values)
    return knots, coeffs, rss, np.isfinite(rss) and np.isfinite(coeffs).all()


@cached_njit
def _search_open_control_count(u, values, degree, min_controls, max_controls, rss_budget):
    """Compiled control-count search of :func:`search_open_control_count`.

    The search stops at the first candidate within budget, since later
    candidates cannot change the choice. Returns
    ``(control_count, knots, coeffs)`` with ``control_count == -1`` when no
    candidate solved.
    """
    best_count = -1
    best_key = 0
    best_knots = np.zeros(0, dtype=np.float64)
    best_coeffs = np.zeros((0, 0), dtype=np.float64)
    for control_count in range(min_controls, max_controls + 1):
        knots, coeffs, rss, ok = _fit_pair_kernel(u, values, control_count, degree)
        if not ok:
            continue
        if rss <= rss_budget:
            return control_count, knots, coeffs
        key = _total_order_key(rss)
        if best_count < 0 or key < best_key:
            best_count = control_count
            best_key = key
            best_knots = knots
            best_coeffs = coeffs
    return best_count, best_knots, best_coeffs


# ---------------------------------------------------------------------------
# Python entry points
# ---------------------------------------------------------------------------


def _non_negative_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a non-negative integer, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a non-negative integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {result}")
    return result


def _finite_vector(values, name: str) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _finite_spline_values(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError("spline evaluation produced a non-finite result")
    return values


def open_uniform_knots(control_count, degree):
    """Clamped open-uniform knot vector on ``[0, 1]``.

    Parameters
    ----------
    control_count : int
        Number of controls, at least ``degree + 1``.
    degree : int
        Spline degree, a non-negative integer.

    Returns
    -------
    numpy.ndarray
        ``degree + 1`` zeros, the ``control_count - degree - 1`` interior
        knots ``j / (n_internal + 1)``, and ``degree + 1`` ones; length
        ``control_count + degree + 1``.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        If a count is negative or ``control_count < degree + 1``.
    """
    control_count = _non_negative_integer(control_count, "control_count")
    degree = _non_negative_integer(degree, "degree")
    if control_count < degree + 1:
        raise ValueError("control_count must be at least degree + 1")
    return _open_uniform_knots_kernel(control_count, degree)


def design_matrix(knots, control_count, degree, u):
    """B-spline basis matrix at a set of parameters.

    Parameters
    ----------
    knots
        Finite, nondecreasing knot vector of length
        ``control_count + degree + 1`` with a positive spline domain.
    control_count : int
        Number of basis functions, at least ``degree + 1``.
    degree : int
        Spline degree.
    u
        Finite, dimensionless parameter values.

    Returns
    -------
    numpy.ndarray
        ``(len(u), control_count)`` matrix of basis values ``N_{i,degree}(u)``.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        On a negative count, a non-finite or non-1-D vector, knots that do
        not define the requested degree or a positive domain, or a
        non-finite result.
    """
    control_count = _non_negative_integer(control_count, "control_count")
    degree = _non_negative_integer(degree, "degree")
    knots = _finite_vector(knots, "knots")
    u = _finite_vector(u, "u")
    if control_count < degree + 1 or knots.size != control_count + degree + 1:
        raise ValueError("knots and control_count must define the requested degree")
    if np.any(knots[1:] < knots[:-1]) or knots[degree] >= knots[control_count]:
        raise ValueError("knots must be nondecreasing with a positive spline domain")
    return _finite_spline_values(_design_matrix_kernel(knots, control_count, degree, u))


def chord_length_parameterization(path: np.ndarray) -> np.ndarray:
    """Cumulative chord length of an ``(N, 2)`` path normalised to ``[0, 1]``.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path with finite coordinates.

    Returns
    -------
    numpy.ndarray
        Length-``N`` parameters. When every point coincides (total chord
        length exactly zero, the only way a sum of non-negative steps is
        zero) the parameterisation is uniform, ``i / (N - 1)``; a single
        point gets ``[0.0]``.

    Raises
    ------
    ValueError
        If ``path`` is not ``(N, 2)``, has a non-finite coordinate, or has a
        non-finite total chord length.
    """
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("path must have shape (N, 2)")
    if not np.isfinite(path).all():
        raise ValueError("path must contain only finite coordinates")
    n = path.shape[0]
    cumulative = cumulative_chord_length_unchecked(path)
    total = float(cumulative[-1]) if n else 0.0
    if not np.isfinite(total):
        raise ValueError("path must have finite cumulative chord length")
    if total == 0.0:
        if n > 1:
            return np.arange(n, dtype=np.float64) / float(n - 1)
        return np.zeros(n, dtype=np.float64)
    return cumulative / total


def evaluate_curve_component(knots, coeffs, u_eval, degree: int, deriv: int) -> np.ndarray:
    """Values of one spline component, or of its derivatives.

    Parameters
    ----------
    knots, coeffs
        Finite knot vector and coefficients forming a spline of ``degree``
        with a positive knot domain.
    u_eval
        Finite, dimensionless parameter values.
    degree : int
        Spline degree.
    deriv : int
        0 for the position component, 1 for the first and 2 for the second
        derivative with respect to ``u``; higher orders follow the same
        rule and give zero once the degree is exhausted.

    Returns
    -------
    numpy.ndarray
        Values at ``u_eval``. They inherit the coefficient units;
        derivatives have those units per ``u`` or ``u^2``. Parameters
        outside the knot domain evaluate to zero.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        On a negative count, a non-finite or non-1-D vector, knots and
        coefficients that do not form the spline, or a non-finite result.

    Notes
    -----
    Differentiation transforms the coefficients,
    ``c'_i = k (c_{i+1} - c_i) / (t_{i+k+1} - t_{i+1})``, drops the end
    knots and lowers the degree; a zero knot-span denominator gives a zero
    coefficient. Each value is ``sum_i c_i N_{i,k}(u)`` summed from ``-0.0``
    in index order.
    """
    degree = _non_negative_integer(degree, "degree")
    deriv = _non_negative_integer(deriv, "deriv")
    knots = _finite_vector(knots, "knots")
    coeffs = _finite_vector(coeffs, "coeffs")
    u_eval = _finite_vector(u_eval, "u_eval")
    if coeffs.size < degree + 1 or knots.size != coeffs.size + degree + 1:
        raise ValueError("knots and coeffs must define a spline of the requested degree")
    if np.any(knots[1:] < knots[:-1]) or knots[degree] >= knots[coeffs.size]:
        raise ValueError("knots must be nondecreasing with a positive spline domain")
    return _finite_spline_values(_evaluate_component(knots, coeffs, u_eval, degree, deriv))


def fit_parametric_dimension_pair(u, x, y, control_count: int, degree: int) -> SplineFit | None:
    """Fixed-knot least-squares fit of both components at one control count.

    Open-uniform knots for ``control_count`` controls, the design matrix at
    the parameters ``u``, and the Givens solve for ``x`` and ``y``.

    Parameters
    ----------
    u
        Finite, dimensionless parameters.
    x, y
        Finite column and row coordinates, same length as ``u``.
    control_count : int
        Number of controls.
    degree : int
        Spline degree.

    Returns
    -------
    SplineFit or None
        The fit; ``None`` for a control count below ``degree + 1``, empty or
        mismatched inputs, a rank-deficient system, or a non-finite
        coefficient or residual.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        On a negative count, or a non-finite or non-1-D vector.
    """
    control_count = _non_negative_integer(control_count, "control_count")
    degree = _non_negative_integer(degree, "degree")
    u_arr = _finite_vector(u, "u")
    x_arr = _finite_vector(x, "x")
    y_arr = _finite_vector(y, "y")
    if (
        control_count < degree + 1
        or u_arr.shape[0] == 0
        or x_arr.shape != u_arr.shape
        or y_arr.shape != u_arr.shape
    ):
        return None
    values = np.ascontiguousarray(np.column_stack((x_arr, y_arr)))
    knots, coeffs, rss, ok = _fit_pair_kernel(u_arr, values, control_count, degree)
    if not ok:
        return None
    return SplineFit(knots, coeffs[:, 0].copy(), coeffs[:, 1].copy(), float(rss))


def search_open_control_count(u, x, y, degree: int, rss_budget: float):
    """Select and fit the open-spline control count for one pixel-coordinate path.

    Parameters
    ----------
    u
        Finite, dimensionless parameters.
    x, y
        Finite column and row coordinates in pixels, same length as ``u``.
    degree : int
        Spline degree.
    rss_budget : float
        Bound on the sum of squared residuals over both coordinates, in
        square pixels; non-negative and finite.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(knots, coeffs_x, coeffs_y)``, or ``None`` when no candidate
        solved.

    Raises
    ------
    TypeError
        If ``degree`` is not an integer.
    ValueError
        On a negative degree, a negative or non-finite budget, a non-finite
        or non-1-D vector, or unequal lengths.

    Notes
    -----
    Control counts run from ``degree + 1`` to
    ``min(max(n, degree + 1), 64)`` in increasing order, and a candidate
    whose solve is rank deficient is skipped. The first candidate whose RSS
    is at most ``rss_budget`` is selected. If none is within budget, the
    candidate with the smallest RSS under IEEE total order is selected, the
    first one on a tie.
    """
    degree = _non_negative_integer(degree, "degree")
    if not np.isfinite(rss_budget) or rss_budget < 0:
        raise ValueError("rss_budget must be non-negative and finite")
    u_arr = _finite_vector(u, "u")
    x = _finite_vector(x, "x")
    y = _finite_vector(y, "y")
    if x.shape != u_arr.shape or y.shape != u_arr.shape:
        raise ValueError("x, y and u must have equal lengths")
    n = u_arr.shape[0]
    min_controls = degree + 1
    # An uncapped SciPy candidate search confirms that this cap is not reached
    # on the canonical 5-200 px semicircle grid at the N/6 px^2 budget.
    max_controls = min(max(n, min_controls), 64)
    values = np.ascontiguousarray(
        np.column_stack((np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)))
    )
    count, knots, coeffs = _search_open_control_count(
        u_arr, values, degree, min_controls, max_controls, float(rss_budget)
    )
    if count < 0:
        return None
    return knots, coeffs[:, 0].copy(), coeffs[:, 1].copy()
