"""Taubin algebraic circle fit, the non-iterative initialiser for the geometric
MLE stage of the AMLE fit.

The algebraic circle model is ``f(x, y) = A (x^2 + y^2) + B x + C y + D = 0``.
The Taubin fit minimises ``mean(f^2)``
subject to ``mean(|grad f|^2) = 1``. After centering the data
(``x' = x - xbar``, ``y' = y - ybar``) the constraint simplifies to
``4 A^2 mean(z') + B^2 + C^2 = 1`` with ``z' = x'^2 + y'^2``.

The 4x4 generalised eigenvalue problem is reduced to 3x3 by eliminating ``D``
via the Schur complement of the scatter matrix, and the constraint matrix
``N11 = diag(4 mean(z'), 1, 1)`` is absorbed by the diagonal similarity
``L^-1 Mtilde L^-1`` with ``L = sqrt(N11)``, yielding a standard symmetric
eigenvalue problem whose smallest eigenpair gives the circle.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.curvature.circle import status
from ciliascope.numerics.curvature.circle.symmetric_eigen import symmetric_eigen

COLLINEARITY_THRESHOLD: float = 2.220446049250313e-16 ** (2.0 / 3.0)
"""eps^(2/3), approximately 3.66685e-11, is the absolute cutoff on the
normalized algebraic coefficient A. With the eigenvector w of unit norm,
A = w[0] / (2 sqrt(mean(z))). Values below this threshold are treated as a
line rather than a finite-radius circle.

This is an admission policy, not a scale-independent forward-error bound.
The accuracy of the circles it admits is characterized against 60-digit
reference fits on radii of 5 to 200 pixels, including short arcs and
translated points. The cutoff provides no fixed guarantee on the
condition number or coefficient error.
"""


@cached_njit
def fit_taubin(x, y):
    """Taubin circle of the points ``(x_i, y_i)``.

    Compiled with numba; failures are returned as a status code.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels.

    Returns
    -------
    tuple
        ``(center_x, center_y, radius, code)`` in pixels. ``code`` is
        :data:`status.OK`, ``INSUFFICIENT_POINTS`` (fewer than 3 points),
        ``NON_FINITE_INPUT``, ``COLLINEAR`` (all points at the centroid, or
        ``|A|`` below :data:`COLLINEARITY_THRESHOLD`) or ``INVALID_RADIUS``
        (``R^2 <= 0``); on failure the three numbers are zero.

    Notes
    -----
    The circle comes from the eigenvector of the smallest eigenvalue, the
    first one on a tie.
    """
    n = x.shape[0]
    if n < 3:
        return 0.0, 0.0, 0.0, status.INSUFFICIENT_POINTS

    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            return 0.0, 0.0, 0.0, status.NON_FINITE_INPUT
        sum_x += x[i]
        sum_y += y[i]
    cx = sum_x / n
    cy = sum_y / n

    sum_z = 0.0
    sum_zx = 0.0
    sum_zy = 0.0
    sum_x2 = 0.0
    sum_y2 = 0.0
    sum_xy = 0.0
    for i in range(n):
        xc = x[i] - cx
        yc = y[i] - cy
        z = xc * xc + yc * yc
        sum_z += z
        sum_zx += z * xc
        sum_zy += z * yc
        sum_x2 += xc * xc
        sum_y2 += yc * yc
        sum_xy += xc * yc
    n_f = float(n)
    mz = sum_z / n_f
    mzx = sum_zx / n_f
    mzy = sum_zy / n_f
    mx2 = sum_x2 / n_f
    my2 = sum_y2 / n_f
    mxy = sum_xy / n_f

    if mz <= 0.0:
        return 0.0, 0.0, 0.0, status.COLLINEAR

    # Schur complement Mtilde = M11 - m1 m1^T / m0 with m1 = [mz, 0, 0] and
    # m0 = 1. Its (0, 0) entry is the variance of z, computed in the stable
    # form sum((z_i - mz)^2) / n to avoid catastrophic cancellation in
    # E[z^2] - mz^2 when coordinates are large.
    sum_var_z = 0.0
    for i in range(n):
        xc = x[i] - cx
        yc = y[i] - cy
        z = xc * xc + yc * yc
        dz = z - mz
        sum_var_z += dz * dz
    var_z = sum_var_z / n_f

    # Standard eigenproblem A_std = L^-1 Mtilde L^-1, L^-1 = diag(1/(2 sqrt(mz)), 1, 1).
    l_inv_00 = 1.0 / (2.0 * math.sqrt(mz))
    a_std = np.empty((3, 3))
    a_std[0, 0] = l_inv_00 * var_z * l_inv_00
    a_std[0, 1] = l_inv_00 * mzx
    a_std[0, 2] = l_inv_00 * mzy
    a_std[1, 0] = mzx * l_inv_00
    a_std[1, 1] = mx2
    a_std[1, 2] = mxy
    a_std[2, 0] = mzy * l_inv_00
    a_std[2, 1] = mxy
    a_std[2, 2] = my2

    eigenvalues, eigenvectors = symmetric_eigen(a_std)
    min_idx = 0
    min_val = eigenvalues[0]
    for i in range(1, 3):
        if eigenvalues[i] < min_val:
            min_val = eigenvalues[i]
            min_idx = i

    # theta1 = L^-1 w.
    a_coef = l_inv_00 * eigenvectors[0, min_idx]
    b_coef = eigenvectors[1, min_idx]
    c_coef = eigenvectors[2, min_idx]
    if abs(a_coef) < COLLINEARITY_THRESHOLD:
        return 0.0, 0.0, 0.0, status.COLLINEAR

    # D = -m1^T theta1 / m0 = -mz A.
    d_coef = -mz * a_coef
    center_x_centered = -b_coef / (2.0 * a_coef)
    center_y_centered = -c_coef / (2.0 * a_coef)
    discriminant = b_coef * b_coef + c_coef * c_coef - 4.0 * a_coef * d_coef
    r_squared = discriminant / (4.0 * a_coef * a_coef)
    if r_squared <= 0.0:
        return 0.0, 0.0, 0.0, status.INVALID_RADIUS
    return center_x_centered + cx, center_y_centered + cy, math.sqrt(r_squared), status.OK
