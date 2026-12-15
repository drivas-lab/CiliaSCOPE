"""Split-half cross-validation choice of the Whittaker-Henderson smoothing
parameter lambda over a fixed log grid, smoothing at the chosen lambda, and
the closed-form conversion between lambda and the smoother's half-power
bandwidth.

Notes
-----
The grid is ``log10(lambda)`` from -2 to 10 in steps of 0.25 (49 values).
For order-d smoothing on n equally spaced points the eigenvalues of
``D_d^T D_d`` (the d-th order difference penalty matrix) span from
``mu_1 ~ (pi/n)^(2d)`` to ``mu_{n-1} ~ (2 sin(pi(n-1)/(2n)))^(2d)``; at the
curvature order d = 3 that is ``mu_min ~ (pi/n)^6`` (lowest non-trivial
frequency) to ``mu_max ~ (2*1)^6 = 64``. The filter gain at frequency k is
``h_k = 1 / (1 + lambda * mu_k)``.

- Lower bound, lambda = 0.01: the highest frequency keeps gain
  ``1 / (1 + 0.01 * 64) ~ 0.61``. The noisiest component is still
  substantially present, so the cross-validation can detect that lambda is
  too small.
- Upper bound, lambda = 1e10: on the longest calibrated path (n = 800, the
  rasterized semicircle at R = 200 px) the half-power mode solves
  ``lambda * (pi k / n)^6 ~ 1``, giving k ~ 5.5. The first few global modes
  survive while higher ones are strongly attenuated, so the grid reaches
  the over-smoothed regime without forcing the path all the way to a
  polynomial of degree < d.
- Step 0.25: adjacent candidates differ by a factor ``10^0.25 ~ 1.78``. The
  cross-validation minimum is typically 2-3 decades wide on the log scale,
  so at least 8 candidates fall in the valley, enough to resolve it; the
  bias-variance balance changes slowly near the optimum, so this
  resolution makes a negligible change in the smoothed output.

The lambda-to-bandwidth inverse (:func:`lambda_to_bandwidth`) turns a
selected lambda into a smoother bandwidth in samples, ``h_eff = 1 / f``,
the input to the per-cell noise-transmission bound derived from the
standard kernel-smoother variance result. The forward map
(:func:`bandwidth_to_lambda`) is checked against Schmid's Java reference
values.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.curvature.whittaker import errors
from ciliascope.numerics.curvature.whittaker.smoother import (
    SmootherSolveError,
    smooth,
    smooth_many,
)

LOG_LAMBDA_MIN: float = -2.0
"""Lower bound of the log10(lambda) grid."""

LOG_LAMBDA_MAX: float = 10.0
"""Upper bound of the log10(lambda) grid."""

LOG_LAMBDA_STEP: float = 0.25
"""Step size of the log10(lambda) grid."""

N_GRID: int = int((LOG_LAMBDA_MAX - LOG_LAMBDA_MIN) / LOG_LAMBDA_STEP) + 1
"""Number of grid points in the log10(lambda) grid."""


def powi(base: float, exponent: int) -> float:
    """``base ** exponent`` for a non-negative integer exponent by binary powering.

    Parameters
    ----------
    base : float
        Value to raise.
    exponent : int
        Non-negative integer exponent; ``bool`` is rejected.

    Returns
    -------
    float
        ``base ** exponent``; 1.0 for exponent 0.

    Raises
    ------
    TypeError
        If ``exponent`` is not an integer, or is a bool.
    ValueError
        If ``exponent`` is negative.

    Notes
    -----
    Square-and-multiply from the low bit up: the result is multiplied by the
    current base when the low bit is set, then the base is squared. This
    fixed evaluation order makes the bandwidth and lambda conversions
    reproducible to the last bit; for exponents above 2 the result can
    differ in the last bit from ``math.pow``.
    """
    if isinstance(exponent, (bool, np.bool_)) or not isinstance(exponent, (int, np.integer)):
        raise TypeError(f"exponent must be a non-negative integer, got {exponent!r}")
    if exponent < 0:
        raise ValueError(f"exponent must be a non-negative integer, got {exponent}")
    result = 1.0
    while True:
        if exponent & 1:
            result *= base
        exponent //= 2
        if exponent == 0:
            return result
        base *= base


def lambda_grid() -> np.ndarray:
    """The candidate lambdas of the cross-validation grid.

    Returns
    -------
    numpy.ndarray
        Float64 array of the ``N_GRID`` = 49 values
        ``10 ** (LOG_LAMBDA_MIN + i * LOG_LAMBDA_STEP)``, ascending, each
        computed as a scalar power.
    """
    return np.array(
        [10.0 ** (LOG_LAMBDA_MIN + i * LOG_LAMBDA_STEP) for i in range(N_GRID)],
        dtype=np.float64,
    )


def _validate_finite_signal(y: np.ndarray) -> None:
    bad = np.flatnonzero(~np.isfinite(y))
    if bad.size:
        raise errors.non_finite_input(int(bad[0]))


def select_lambda_split_half_cv(y, order: int) -> float:
    """Select the smoothing parameter lambda* by deterministic even/odd
    split-half cross-validation.

    Standard 2-fold cross-validation adapted to Whittaker-Henderson
    smoothing. For each candidate lambda of :func:`lambda_grid`:

    1. Fold A: fit with unit weights on the even indices {0, 2, 4, ...} and
       zero weights on the odd ones (the penalty term interpolates the
       zero-weight points), and take the mean squared prediction error at
       the held-out odd indices.
    2. Fold B: the same with even and odd swapped.
    3. Average the two mean squared errors.

    Parameters
    ----------
    y
        One coordinate component (row or column values) of the uniformly
        resampled path, 1-D, length ``n``.
    order : int
        Difference penalty order: 3 for curvature estimation (the reason is
        given in
        :func:`~ciliascope.numerics.curvature.whittaker.curvature.curvature_whittaker`),
        2 for general signal smoothing.

    Returns
    -------
    float
        The grid lambda that minimises the averaged mean squared error; on a
        tie, the first (smallest) such lambda.

    Raises
    ------
    TypeError
        If ``order`` is not an integer.
    ValueError
        If ``order`` is negative, ``y`` is not 1-D, a sample is non-finite,
        there are fewer than ``2 * order + 2`` samples (the minimum that
        leaves each half of the split at least ``order + 1`` points for a
        well-posed penalty), or a smoothing solve fails.

    Notes
    -----
    No explicit noise estimate is needed: each fold is scored on samples its
    fit never saw, so the noise level is learned from the data. Each fold's
    sum of squared held-out residuals is accumulated in index order.

    This is a direct grid search over one scalar lambda, and every
    candidate is evaluated independently, so no preconditioning is needed.
    It is not the per-point weight optimisation of [1]_, which fits a
    spatially varying weight function through cubic spline knots and needs
    preconditioning for the convergence of a multivariate minimiser; that
    addresses a different problem.

    References
    ----------
    cite-id: mulder-lagendijk-vos-2025-weight-optimization
    .. [1] Mulder et al. 2025, arXiv 2509.22077, Eq. 22.
    """
    order = validate_difference_order(order)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"y must be a 1-D array, got shape {y.shape}")
    _validate_finite_signal(y)
    n = y.shape[0]
    min_required = 2 * order + 2
    if n < min_required:
        raise errors.too_few_points(n, min_required)

    weights_a = np.zeros(n)
    weights_a[0::2] = 1.0
    weights_b = 1.0 - weights_a
    held_a = weights_a == 0.0
    held_b = weights_b == 0.0
    n_held_a = int(held_a.sum())
    n_held_b = int(held_b.sum())

    grid = lambda_grid()
    lambdas = np.concatenate([grid, grid])
    weights = np.concatenate(
        [np.repeat(weights_a[:, None], N_GRID, axis=1), np.repeat(weights_b[:, None], N_GRID, axis=1)],
        axis=1,
    )
    try:
        smoothed = smooth_many(y, order, lambdas, weights)
    except SmootherSolveError as exc:
        raise errors.smoother_failed(str(exc)) from exc

    residual = y[:, None] - smoothed
    squared = residual * residual
    # Sum of squared held-out residuals, accumulated in index order.
    sse_a = np.cumsum(squared[held_a, :N_GRID], axis=0)[-1]
    sse_b = np.cumsum(squared[held_b, N_GRID:], axis=0)[-1]
    mse_a = sse_a / float(n_held_a)
    mse_b = sse_b / float(n_held_b)
    average = 0.5 * (mse_a + mse_b)

    best_lambda = float(grid[0])
    best_cv = math.inf
    for index in range(N_GRID):
        value = float(average[index])
        if value < best_cv:
            best_cv = value
            best_lambda = float(grid[index])
    return best_lambda


def smooth_whittaker_cv(y, order: int) -> tuple[np.ndarray, float]:
    """Smooth a signal by Whittaker-Henderson at its cross-validated lambda.

    Runs :func:`select_lambda_split_half_cv` to find lambda*, then smooths
    the full signal with unit weights at that lambda.

    Parameters
    ----------
    y
        1-D signal, uniformly spaced in the independent coordinate: the
        penalty is formed from index differences, with no abscissa argument
        or correction for non-uniform spacing.
    order : int
        Difference penalty order.

    Returns
    -------
    smoothed : numpy.ndarray
        The smoothed signal, same length as ``y``.
    lambda_ : float
        The selected lambda*.

    Raises
    ------
    TypeError, ValueError
        As :func:`select_lambda_split_half_cv`; ``ValueError`` also when the
        final smoothing solve fails.
    """
    y = np.asarray(y, dtype=np.float64)
    lambda_ = select_lambda_split_half_cv(y, order)
    try:
        smoothed = smooth(y, order, lambda_)
    except SmootherSolveError as exc:
        raise errors.smoother_failed(str(exc)) from exc
    return smoothed, lambda_


def bandwidth_to_lambda(order: int, bandwidth: float) -> float | None:
    """Map a smoother bandwidth to the Whittaker-Henderson lambda.

    Parameters
    ----------
    order : int
        Difference penalty order ``p``.
    bandwidth : float
        Half-power cutoff frequency ``f`` in cycles per sample
        (Nyquist-normalised); valid range ``(0, 0.5]``.

    Returns
    -------
    float or None
        ``lambda = (sqrt(2) - 1) / (2 - 2 cos(2 pi f))^p``; ``None`` when
        ``order == 0`` or ``bandwidth`` is non-finite, ``<= 0`` or
        ``> 0.5``.

    Raises
    ------
    TypeError
        If ``order`` is not an integer.
    ValueError
        If ``order`` is negative, or the lambda is not representable as a
        positive finite float.

    Notes
    -----
    The closed form is Eq. 12 of [1]_. The half-power cutoff is the
    frequency at which the filter gain drops to ``1/sqrt(2)``. The map is
    monotonically decreasing in ``f``, analytically invertible
    (:func:`lambda_to_bandwidth`), and has a well-defined limit at the
    Nyquist frequency ``f = 0.5``.

    The denominator is evaluated as ``(4 sin(pi f)^2)^p``, which avoids the
    cancellation of ``2 - 2 cos`` near zero, with the power taken by
    :func:`powi`. When that power overflows although lambda itself would be
    a finite subnormal, lambda is evaluated in logarithms instead.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    .. [1] Schmid et al. 2022, ACS Meas. Sci. Au 2:185, Eq. 12.
    """
    order = validate_difference_order(order)
    if order == 0 or not math.isfinite(bandwidth) or bandwidth <= 0.0 or bandwidth > 0.5:
        return None
    sine = math.sin(math.pi * bandwidth)
    penalty = 4.0 * sine * sine
    power = powi(penalty, order)
    if power == 0.0:
        raise ValueError("lambda is not representable as a finite float for this bandwidth and order")
    if math.isinf(power):
        # A finite subnormal lambda can have an unrepresentable denominator.
        result = math.exp(math.log(math.sqrt(2.0) - 1.0) - order * math.log(penalty))
    else:
        result = (math.sqrt(2.0) - 1.0) / power
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("lambda is not representable as a positive finite float for this bandwidth and order")
    return result


def lambda_to_bandwidth(order: int, lambda_: float) -> float | None:
    """Closed-form inverse of :func:`bandwidth_to_lambda`.

    Parameters
    ----------
    order : int
        Difference penalty order ``p``.
    lambda_ : float
        Whittaker-Henderson lambda, typically the cross-validated one.

    Returns
    -------
    float or None
        The half-power cutoff frequency in cycles per sample,
        ``f = arccos(1 - ((sqrt(2) - 1) / lambda)^(1/p) / 2) / (2 pi)``.
        ``None`` when ``order == 0``; when lambda is non-finite or
        non-positive; when lambda is below the Nyquist value
        ``(sqrt(2) - 1) / 4^p``, which would imply a bandwidth above 0.5;
        or when the computed sine falls outside ``[0, 1]`` at the very
        edges of the valid range.

    Raises
    ------
    TypeError
        If ``order`` is not an integer.
    ValueError
        If ``order`` is negative, or the frequency is not representable as
        a positive finite float.

    Notes
    -----
    With ``ratio = (sqrt(2) - 1) / lambda`` the frequency is evaluated as
    ``asin(sqrt(ratio^(1/p)) / 2) / pi``, which avoids subtracting a small
    value from one. When ``ratio`` overflows (subnormal lambda), the
    logarithms are divided before exponentiating.
    """
    order = validate_difference_order(order)
    if order == 0 or not math.isfinite(lambda_) or lambda_ <= 0.0:
        return None
    sqrt2_minus_1 = math.sqrt(2.0) - 1.0
    nyquist_lambda = sqrt2_minus_1 / powi(4.0, order)
    if lambda_ < nyquist_lambda:
        return None
    ratio = sqrt2_minus_1 / lambda_
    if math.isinf(ratio):
        # Divide logarithms before exponentiating when lambda is subnormal.
        cos_term = math.exp((math.log(sqrt2_minus_1) - math.log(lambda_)) / order)
    else:
        cos_term = ratio ** (1.0 / float(order))
    sine = math.sqrt(cos_term) / 2.0
    if not 0.0 <= sine <= 1.0:
        return None
    result = math.asin(sine) / math.pi
    if result <= 0.0 or not math.isfinite(result):
        raise ValueError("bandwidth is not representable as a positive finite float for this lambda and order")
    return result


def whittaker_select_lambda(signal, order: int) -> float:
    """The split-half cross-validated lambda* of one 1-D signal.

    The curvature estimator runs the selector once per coordinate (rows and
    columns); this entry point lets a caller read the realised lambda* of
    each coordinate separately.

    Parameters
    ----------
    signal
        1-D signal.
    order : int
        Difference penalty order.

    Returns
    -------
    float
        lambda* from :func:`select_lambda_split_half_cv`.

    Raises
    ------
    TypeError, ValueError
        If ``signal`` is not 1-D, and on every input
        :func:`select_lambda_split_half_cv` rejects.
    """
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"signal must be a 1-D array, got shape {array.shape}")
    return select_lambda_split_half_cv(array, validate_difference_order(order))


def whittaker_lambda_to_bandwidth(order: int, lambda_: float) -> float:
    """Half-power cutoff frequency ``f`` (cycles per sample) of a realised lambda.

    The closed-form inverse :func:`lambda_to_bandwidth`, with every
    ``None`` outcome raised as an error. The effective bandwidth in samples
    is ``1 / f``.

    Parameters
    ----------
    order : int
        Difference penalty order, at least 1.
    lambda_ : float
        Whittaker-Henderson lambda.

    Returns
    -------
    float
        The cutoff frequency in cycles per sample.

    Raises
    ------
    TypeError
        If ``order`` is not an integer.
    ValueError
        If ``order`` is below 1; if lambda is non-finite, non-positive, or
        below the Nyquist floor ``(sqrt(2) - 1) / 4^order`` (which would
        imply a bandwidth above 0.5); if the inverse's sine falls outside
        ``[0, 1]`` at the edges of the valid range; or if the frequency is
        too small to represent.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    .. [1] Schmid et al. 2022, ACS Meas. Sci. Au 2:185, Eq. 12.
    """
    order = validate_difference_order(order)
    lambda_ = float(lambda_)
    result = lambda_to_bandwidth(order, lambda_)
    if result is None:
        raise ValueError(
            f"whittaker_lambda_to_bandwidth: invalid (order={order}, "
            f"lambda={float_text(lambda_)}); order must be >= 1, lambda must be "
            "finite and >= (sqrt(2)-1)/4^order"
        )
    return result


def validate_difference_order(order) -> int:
    """Validate a difference penalty order.

    The order counts differences, so it is a whole number and cannot be
    negative.

    Parameters
    ----------
    order
        Candidate order.

    Returns
    -------
    int
        ``order`` as a Python int.

    Raises
    ------
    TypeError
        If ``order`` is not an integer, or is a bool.
    ValueError
        If ``order`` is negative.
    """
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise TypeError(f"order must be a non-negative integer, got {order!r}")
    if order < 0:
        raise ValueError(f"order must be a non-negative integer, got {order}")
    return int(order)
