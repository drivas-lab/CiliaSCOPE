"""AMLE circle fit: Taubin initialisation, geometric MLE refinement and a
closed-form bias correction, returned as curvature or as a full arc fit with
centre, radius and visible arc angle.

References
----------
cite-id: al-sharadqah-2014-amle
.. [1] Al-Sharadqah 2014, EJS 8:2741-2778.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.curvature.circle import status
from ciliascope.numerics.curvature.circle.geometric_mle import fit_mle
from ciliascope.numerics.curvature.circle.taubin import fit_taubin
from ciliascope.numerics.units import per_px_to_per_um, validate_pixel_size_um

ILL_CONDITION_THRESHOLD: float = 2.220446049250313e-16 ** (4.0 / 3.0)
"""eps^(4/3) is approximately 1.34458e-21: reject when
|det(W^T W)| < this * ||W^T W||_F^3.

This ratio is not an upper bound on the condition number and admission is
not an accuracy certificate. Against 60-digit reference fits of clean
circles of radius 5 to 200 pixels, including very short arcs and translated
points,
some admitted fits on short translated arcs near the threshold miss
the 1e-4 relative accuracy target. The threshold is a numerical rejection
policy, not a statistical bound."""

ARC_COVERAGE_SLACK_DEG: float = 1e-10
"""Absolute slack, in degrees, when the visible arc angle is compared with
the caller's threshold. It covers the rounding of angles computed about one
fixed centre. It does not cover uncertainty in the fitted centre or the loss of the
original coordinates under a large translation."""

_TAU = 2.0 * math.pi
_DEGREES_PER_RADIAN = 180.0 / math.pi


@cached_njit
def apply_eq41_correction(x, y, a_hat: float, b_hat: float, r_hat: float):  # cite-id: al-sharadqah-2014-amle
    """Al-Sharadqah 2014 Eq. 4.1 bias correction of a geometric-MLE circle.

    Compiled with numba; failures are returned as a status code rather than
    raised.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels, at least 5 points.
    a_hat, b_hat, r_hat : float
        Geometric-MLE centre and radius.

    Returns
    -------
    tuple
        ``(a, b, R, sigma_hat^2, code)``: the corrected centre and radius,
        the noise variance, and a :mod:`status` code. On failure the four
        numbers are zero and the code names the reason (non-finite input,
        a non-positive input or corrected radius, fewer than 5 points, or a
        singular or ill-conditioned ``W'W``).

    Notes
    -----
    ::

        theta_tilde = theta_hat - (sigma_hat^2 / (2 R_hat)) (e3 + (W'W)^-1 W' s)

    where ``theta_hat = (a_hat, b_hat, R_hat)`` is the MLE estimate,
    ``sigma_hat^2 = (1/(n-3)) sum (r_i - R_hat)^2`` the noise variance
    (Eq. 4.2), ``e3 = (0, 0, 1)`` selects the radius component, ``W`` the
    n x 3 matrix with rows ``[u_i, v_i, 1]``, ``u_i = (x_i - a_hat)/R_hat``,
    ``v_i = (y_i - b_hat)/R_hat``, and
    ``s_ii = [-v_i, u_i, 0] (W'W)^-1 [-v_i, u_i, 0]'``. The correction
    cancels the O(sigma^2) essential bias, leaving estimates unbiased to
    O(sigma^4).

    ``W'W`` is refused as singular when
    ``|det(W'W)| < ILL_CONDITION_THRESHOLD * ||W'W||_F^3`` or the
    determinant is exactly zero; its inverse is formed by cofactors.
    """
    if not (math.isfinite(a_hat) and math.isfinite(b_hat) and math.isfinite(r_hat)):
        return 0.0, 0.0, 0.0, 0.0, status.NON_FINITE_INPUT
    if r_hat <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, status.INVALID_RADIUS
    n = x.shape[0]
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0, status.INSUFFICIENT_POINTS
    for i in range(n):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            return 0.0, 0.0, 0.0, 0.0, status.NON_FINITE_INPUT

    # Upper triangle of the symmetric W^T W.
    w00 = 0.0
    w01 = 0.0
    w02 = 0.0
    w11 = 0.0
    w12 = 0.0
    w22 = 0.0
    for i in range(n):
        u_i = (x[i] - a_hat) / r_hat
        v_i = (y[i] - b_hat) / r_hat
        w00 += u_i * u_i
        w01 += u_i * v_i
        w02 += u_i
        w11 += v_i * v_i
        w12 += v_i
        w22 += 1.0
    m11, m12, m13 = w00, w01, w02
    m21, m22, m23 = w01, w11, w12
    m31, m32, m33 = w02, w12, w22

    minor_m12_m23 = m22 * m33 - m32 * m23
    minor_m11_m23 = m21 * m33 - m31 * m23
    minor_m11_m22 = m21 * m32 - m31 * m22
    det = m11 * minor_m12_m23 - m12 * minor_m11_m23 + m13 * minor_m11_m22

    # Frobenius norm, accumulated column by column.
    frob_sq = 0.0
    frob_sq += m11 * m11 + m21 * m21 + m31 * m31
    frob_sq += m12 * m12 + m22 * m22 + m32 * m32
    frob_sq += m13 * m13 + m23 * m23 + m33 * m33
    frob = math.sqrt(frob_sq)
    frob_cubed = frob * frob * frob
    if abs(det) < ILL_CONDITION_THRESHOLD * frob_cubed:
        return 0.0, 0.0, 0.0, 0.0, status.SINGULAR_SYSTEM
    if det == 0.0:
        return 0.0, 0.0, 0.0, 0.0, status.SINGULAR_SYSTEM

    i00 = minor_m12_m23 / det
    i01 = (m13 * m32 - m33 * m12) / det
    i02 = (m12 * m23 - m22 * m13) / det
    i10 = -minor_m11_m23 / det
    i11 = (m11 * m33 - m31 * m13) / det
    i12 = (m13 * m21 - m23 * m11) / det
    i20 = minor_m11_m22 / det
    i21 = (m12 * m31 - m32 * m11) / det
    i22 = (m11 * m22 - m21 * m12) / det

    # W^T s accumulated directly, s_ii = g . ((W^T W)^-1 g) with g = (-v_i, u_i, 0).
    t0 = 0.0
    t1 = 0.0
    t2 = 0.0
    for i in range(n):
        u_i = (x[i] - a_hat) / r_hat
        v_i = (y[i] - b_hat) / r_hat
        g0 = -v_i
        g1 = u_i
        g2 = 0.0
        h0 = i00 * g0 + i01 * g1 + i02 * g2
        h1 = i10 * g0 + i11 * g1 + i12 * g2
        h2 = i20 * g0 + i21 * g1 + i22 * g2
        s_ii = g0 * h0 + g1 * h1 + g2 * h2
        t0 += u_i * s_ii
        t1 += v_i * s_ii
        t2 += s_ii
    c0 = i00 * t0 + i01 * t1 + i02 * t2
    c1 = i10 * t0 + i11 * t1 + i12 * t2
    c2 = i20 * t0 + i21 * t1 + i22 * t2

    # Noise variance (Eq. 4.2).
    sum_sq_residual = 0.0
    for i in range(n):
        dx = x[i] - a_hat
        dy = y[i] - b_hat
        residual = math.sqrt(dx * dx + dy * dy) - r_hat
        sum_sq_residual += residual * residual
    sigma_sq = sum_sq_residual / (float(n) - 3.0)

    correction_factor = sigma_sq / (2.0 * r_hat)
    a_amle = a_hat - correction_factor * c0
    b_amle = b_hat - correction_factor * c1
    r_amle = r_hat - correction_factor * (1.0 + c2)
    if r_amle <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, status.INVALID_RADIUS
    return a_amle, b_amle, r_amle, sigma_sq, status.OK


@cached_njit
def fit_amle_parameters(x, y):
    """AMLE-corrected circle of the points ``(x_i, y_i)``.

    Stage 1 is the Taubin algebraic fit, stage 2 the geometric MLE
    refinement, stage 3 the Eq. 4.1 correction (:func:`apply_eq41_correction`).
    Compiled with numba; failures are returned as a status code.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels.

    Returns
    -------
    tuple
        ``(a, b, R, sigma_hat^2, code)``; on failure the four numbers are
        zero and the :mod:`status` code names the reason.

    Notes
    -----
    The correction is derived under the assumption that the MLE has
    converged to a local minimum of ``G(a, b, R)``; at a non-stationary
    point its O(sigma^4) bias guarantee does not hold, so a non-converged
    MLE is an error.

    Usable input range:

    - Lower bound n >= 5. The noise variance estimator divides by
      ``n - 3``, so n = 4 gives df = 1 (high variance) and n = 3 gives
      df = 0 (undefined); n >= 5 ensures df >= 2. The useful working
      minimum is n >= 10, a property of this estimator's noise regime
      rather than a recommendation of the AMLE paper, checked at the
      empirical noise calibration for R = 20 px.
    - No upper bound: the conditioning of ``J^T J`` and ``W^T W`` improves
      with n while ``sigma_hat^2 / (2 R_hat)`` stays meaningful, since
      ``sigma_hat^2`` estimates the measurement noise rather than vanishing
      as more points are sampled.
    - Arc coverage: the clean-circle conditioning calibration covers 30
      through 180 degrees at radii 5 through 200 pixels and translations up
      to a million pixels. Shorter arcs can pass the determinant guard
      despite substantial loss of accuracy. The guard rejects some nearly
      singular geometries but does not certify the accuracy of an accepted
      fit.
    """
    n = x.shape[0]
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0, status.INSUFFICIENT_POINTS
    for i in range(n):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            return 0.0, 0.0, 0.0, 0.0, status.NON_FINITE_INPUT
    a0, b0, r0, code = fit_taubin(x, y)
    if code != status.OK:
        return 0.0, 0.0, 0.0, 0.0, code
    a1, b1, r1, converged = fit_mle(x, y, a0, b0, r0)
    if not converged:
        return 0.0, 0.0, 0.0, 0.0, status.MLE_NOT_CONVERGED
    return apply_eq41_correction(x, y, a1, b1, r1)


def coordinate_columns(points, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The two coordinate columns of an ``(N, 2)`` point array, each contiguous.

    Parameters
    ----------
    points
        ``(N, 2)`` array-like of coordinates.
    name : str
        Argument name used in the error message.

    Returns
    -------
    tuple of numpy.ndarray
        The first and second columns as contiguous float64 arrays.

    Raises
    ------
    ValueError
        Unless ``points`` is two-dimensional with two columns.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        shape = tuple(array.shape) + (0,) * max(0, 2 - array.ndim)
        raise ValueError(f"{name} must have shape (N, 2), got ({shape[0]}, {shape[1]})")
    x = np.ascontiguousarray(array[:, 0])
    y = np.ascontiguousarray(array[:, 1])
    return x, y


def fit_amle_curvature(points, pixel_size_um: float) -> float:
    """AMLE curvature ``1 / R`` of the points, in 1/um.

    The circle is the Taubin, geometric-MLE and Eq. 4.1 bias-corrected fit
    of :func:`fit_amle_parameters`; its radius in pixels is inverted and
    converted to 1/um. The radius is always positive, so the curvature is
    unsigned.

    Parameters
    ----------
    points
        ``(N, 2)`` array of pixel coordinates, N >= 5. The columns may be
        ``(x, y)`` or ``(row, col)``: the fit is rotation- and
        translation-invariant.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.

    Returns
    -------
    float
        Curvature in 1/um.

    Raises
    ------
    ValueError
        When ``points`` is not ``(N, 2)``, the pixel size is not positive
        and finite, or the fit fails (fewer than 5 points, non-finite
        coordinates, collinear points, an unconverged MLE, an
        ill-conditioned correction, a non-positive radius or a non-finite
        curvature).
    """
    x, y = coordinate_columns(points, "points")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _, _, r, _, code = fit_amle_parameters(x, y)
    if code != status.OK:
        raise status.error(code)
    kappa_per_px = 1.0 / r
    if not math.isfinite(kappa_per_px):
        raise status.error(status.INVALID_RADIUS)
    kappa_per_um = per_px_to_per_um(kappa_per_px, pixel_size_um)
    if not math.isfinite(kappa_per_um):
        raise status.error(status.INVALID_RADIUS)
    return kappa_per_um


def visible_arc_angle_deg(x: np.ndarray, y: np.ndarray, center_x: float, center_y: float) -> float:
    """Angular span in degrees of the points as seen from the centre.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels.
    center_x, center_y : float
        Circle centre in pixels.

    Returns
    -------
    float
        ``2 pi`` minus the largest gap between circularly consecutive
        sorted polar angles, in degrees. Each angle is first reduced to
        ``[0, 2 pi)``.

    Raises
    ------
    ValueError
        When the span is not finite.
    """
    angles = np.arctan2(y - center_y, x - center_x)
    remainder = np.fmod(angles, _TAU)
    angles = np.where(remainder < 0.0, remainder + _TAU, remainder)
    angles = np.sort(angles)
    following = np.empty_like(angles)
    following[:-1] = angles[1:]
    following[-1] = angles[0] + _TAU
    largest_gap = 0.0
    for gap in (following - angles).tolist():
        largest_gap = max(largest_gap, gap)
    span = (_TAU - largest_gap) * _DEGREES_PER_RADIAN
    if not math.isfinite(span):
        raise status.error(status.NON_FINITE_INPUT)
    return span


def measure_amle_circle_arc(x: np.ndarray, y: np.ndarray) -> dict:
    """AMLE circle and visible arc of the points ``(x_i, y_i)``.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels.

    Returns
    -------
    dict
        ``{"center_x_px", "center_y_px", "radius_px",
        "visible_arc_angle_deg"}``. The centre coordinates are image
        positions and may lie outside the observed image for truncated
        objects.

    Raises
    ------
    ValueError
        When any stage of the fit fails.
    """
    a, b, r, _, code = fit_amle_parameters(x, y)
    if code != status.OK:
        raise status.error(code)
    if not (math.isfinite(r) and r >= 0.0):
        raise status.error(status.INVALID_RADIUS)
    return {
        "center_x_px": a,
        "center_y_px": b,
        "radius_px": r,
        "visible_arc_angle_deg": visible_arc_angle_deg(x, y, a, b),
    }


def fit_amle_circle_arc(points, min_visible_arc_angle_deg: float) -> dict:
    """AMLE circle fit of an observed arc, with a visible-arc coverage threshold.

    Parameters
    ----------
    points
        ``(N, 2)`` array of ``(x, y)`` pixel coordinates, N >= 5.
    min_visible_arc_angle_deg : float
        Smallest accepted angular span of the points about the fitted
        centre, in degrees; finite and in ``(0, 360]``.

    Returns
    -------
    dict
        ``{"center_x_px": float, "center_y_px": float, "radius_px": float,
        "visible_arc_angle_deg": float}``: the AMLE centre and radius of
        [1]_ in pixels, and the angular span of the points about that
        centre.

    Raises
    ------
    ValueError
        When ``points`` is not ``(N, 2)``; when the threshold is non-finite
        or outside ``(0, 360]``; when the fit fails (fewer than 5 points,
        non-finite coordinates, collinear points, an unconverged MLE, an
        ill-conditioned correction, a non-positive radius); or when the
        visible arc falls short of ``min_visible_arc_angle_deg`` by more
        than :data:`ARC_COVERAGE_SLACK_DEG`.

    References
    ----------
    cite-id: al-sharadqah-2014-amle
    .. [1] Al-Sharadqah 2014, EJS 8:2741-2778.
    """
    x, y = coordinate_columns(points, "points")
    threshold_deg = float(min_visible_arc_angle_deg)
    if not math.isfinite(threshold_deg) or threshold_deg <= 0.0 or threshold_deg > 360.0:
        raise status.error(status.INVALID_ARC_COVERAGE_THRESHOLD)
    fit = measure_amle_circle_arc(x, y)
    if fit["visible_arc_angle_deg"] + ARC_COVERAGE_SLACK_DEG < threshold_deg:
        raise status.error(status.INSUFFICIENT_ARC_COVERAGE)
    return fit
