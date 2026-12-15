"""Geometric maximum-likelihood circle fit by Levenberg-Marquardt, the
refinement stage between the Taubin initialiser and the AMLE correction.

Minimises the geometric distance objective

    G(a, b, R) = sum_i (r_i - R)^2,   r_i = sqrt((x_i - a)^2 + (y_i - b)^2).

The iteration follows Chernov's archived C++ ``CircleFitByLMFull``
implementation: compute the moment system for the current circle, solve the
damped 3x3 Cholesky system, decrease the damping factor after an improving
step, increase it after a rejected step, and stop when
``(|dR| + |dX| + |dY|) / (1 + R) < epsilon``.
"""

from __future__ import annotations

import math

from ciliascope.numerics._kernel_cache import cached_njit


EPSILON: float = 3.0e-8
"""Relative step size below which the iteration has converged."""
ITER_MAX: int = 99
"""Limit on outer iterations and, separately, on rejected inner steps."""
FACTOR_UP: float = 10.0
"""Damping multiplier after a rejected step."""
FACTOR_DOWN: float = 0.04
"""Damping multiplier after an accepted step."""
PAR_LIMIT: float = 1.0e6
"""Centre coordinates beyond this magnitude abort the iteration."""


@cached_njit
def _sigma(x, y, a: float, b: float, r: float) -> float:
    """RMS geometric residual ``sqrt(mean((r_i - R)^2))``."""
    total = 0.0
    for i in range(x.shape[0]):
        dx = x[i] - a
        dy = y[i] - b
        ri = math.sqrt(dx * dx + dy * dy)
        total += (ri - r) * (ri - r)
    return math.sqrt(total / x.shape[0])


@cached_njit
def _column_sum(values) -> float:
    """Sum of one coordinate column, left to right."""
    total = 0.0
    for i in range(values.shape[0]):
        total = total + values[i]
    return total


@cached_njit
def _moments(x, y, a: float, b: float, r: float, mean_x: float, mean_y: float):
    """Moment system of the LM step at circle ``(a, b, r)``; ``ok`` is False when a point sits on the centre."""
    n = float(x.shape[0])
    mu = 0.0
    mv = 0.0
    muu = 0.0
    mvv = 0.0
    muv = 0.0
    mr = 0.0
    for i in range(x.shape[0]):
        dx = x[i] - a
        dy = y[i] - b
        ri = math.sqrt(dx * dx + dy * dy)
        if ri == 0.0:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        u = dx / ri
        v = dy / ri
        mu += u
        mv += v
        muu += u * u
        mvv += v * v
        muv += u * v
        mr += ri
    mu /= n
    mv /= n
    muu /= n
    mvv /= n
    muv /= n
    mr /= n
    f1 = a + r * mu - mean_x
    f2 = b + r * mv - mean_y
    f3 = r - mr
    return True, mu, mv, muu, mvv, muv, f1, f2, f3


@cached_njit
def _lm_step(mu, mv, muu, mvv, muv, f1, f2, f3, lam):
    """Damped step ``(dx, dy, dr)`` by Cholesky of the 3x3 normal system; ``ok`` False if not positive definite."""
    uu_l = muu + lam
    vv_l = mvv + lam
    n_l = 1.0 + lam
    g11 = math.sqrt(uu_l)
    g12 = muv / g11
    g13 = mu / g11
    g22_arg = vv_l - g12 * g12
    if g22_arg <= 0.0:
        return False, 0.0, 0.0, 0.0
    g22 = math.sqrt(g22_arg)
    g23 = (mv - g12 * g13) / g22
    g33_arg = n_l - g13 * g13 - g23 * g23
    if g33_arg <= 0.0:
        return False, 0.0, 0.0, 0.0
    g33 = math.sqrt(g33_arg)
    d1 = f1 / g11
    d2 = (f2 - g12 * d1) / g22
    d3 = (f3 - g13 * d1 - g23 * d2) / g33
    dr = d3 / g33
    dy = (d2 - g23 * dr) / g22
    dx = (d1 - g12 * dy - g13 * dr) / g11
    if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dr):
        return True, dx, dy, dr
    return False, 0.0, 0.0, 0.0


@cached_njit
def fit_mle(x, y, a0: float, b0: float, r0: float):
    """Geometric MLE circle from the start ``(a0, b0, r0)``.

    Compiled with numba.

    Parameters
    ----------
    x, y : numpy.ndarray
        Point coordinates in pixels.
    a0, b0, r0 : float
        Starting centre and radius in pixels, normally the Taubin fit.

    Returns
    -------
    tuple
        ``(a, b, R, converged)``. ``converged`` is False when a point sits
        exactly on the current centre, the damped system cannot be solved
        or keeps being rejected for more than :data:`ITER_MAX` inner steps
        in total, a centre coordinate leaves ``[-PAR_LIMIT, PAR_LIMIT]``, or
        :data:`ITER_MAX` outer iterations pass without convergence; the
        circle returned is then the last accepted one.

    Notes
    -----
    A trial step is accepted only when it lowers the RMS geometric residual
    and keeps the radius positive. The point centroid that enters every
    moment system is computed once, by sequential left-to-right sums.
    """
    new_a = a0
    new_b = b0
    new_r = r0
    new_sigma = _sigma(x, y, a0, b0, r0)
    lam = 1.0
    inner = 0
    n = float(x.shape[0])
    # The point centroid enters every moment system and does not move.
    mean_x = _column_sum(x) / n
    mean_y = _column_sum(y) / n
    for _ in range(ITER_MAX):
        old_a = new_a
        old_b = new_b
        old_r = new_r
        old_sigma = new_sigma
        ok, mu, mv, muu, mvv, muv, f1, f2, f3 = _moments(x, y, old_a, old_b, old_r, mean_x, mean_y)
        if not ok:
            return old_a, old_b, old_r, False
        while True:
            ok, dx, dy, dr = _lm_step(mu, mv, muu, mvv, muv, f1, f2, f3, lam)
            if not ok:
                inner += 1
                if inner > ITER_MAX:
                    return old_a, old_b, old_r, False
                lam *= FACTOR_UP
                continue
            if (abs(dr) + abs(dx) + abs(dy)) / (1.0 + old_r) < EPSILON:
                return old_a, old_b, old_r, True
            trial_a = old_a - dx
            trial_b = old_b - dy
            trial_r = old_r - dr
            if abs(trial_a) > PAR_LIMIT or abs(trial_b) > PAR_LIMIT:
                return old_a, old_b, old_r, False
            if trial_r <= 0.0:
                inner += 1
                if inner > ITER_MAX:
                    return old_a, old_b, old_r, False
                lam *= FACTOR_UP
                continue
            trial_sigma = _sigma(x, y, trial_a, trial_b, trial_r)
            if trial_sigma < old_sigma:
                lam *= FACTOR_DOWN
                new_a = trial_a
                new_b = trial_b
                new_r = trial_r
                new_sigma = trial_sigma
                break
            inner += 1
            if inner > ITER_MAX:
                return old_a, old_b, old_r, False
            lam *= FACTOR_UP
    return new_a, new_b, new_r, False
