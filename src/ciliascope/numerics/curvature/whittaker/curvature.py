"""Signed pointwise curvature from the Whittaker-Henderson smoothed
coordinates of a uniformly resampled path.

Notes
-----
Two kinds of check hold this estimator. Its accuracy is established by
closed-form ground truth: exactness on a parametric parabola within the
smoother's polynomial passband, and the analytical curvature of a sinusoid.
Its
per-point tolerance on rasterized semicircles after uniform resampling is a
Monte Carlo envelope of the estimator's *own* output, so that tolerance pins
reproducibility and catches drift; it does not prove accuracy.

The calibration draws 500 sub-pixel centre perturbations per
cell, splits them 400/100 into calibration and holdout pools, and records
three per-cell p99.5 envelopes of the per-point error against
kappa = 1 / R: full-output rel_l_inf, interior rel_rms, and interior
rel_l_inf. Each is scaled by one grid-wide holdout safety factor, the
smallest hundredth that lets every cell's bound cover every holdout draw of
every cell.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.curvature.whittaker import errors
from ciliascope.numerics.curvature.whittaker.lambda_selection import validate_difference_order, smooth_whittaker_cv
from ciliascope.numerics.curvature.whittaker.uniform import check_uniform_spacing
from ciliascope.numerics.geometry import euclidean_sq
from ciliascope.numerics.geometry.path import as_path_array, first_non_finite_row
from ciliascope.numerics.units import per_px_to_per_um, validate_pixel_size_um

_STATIONARY_TANGENT_CUBE = np.finfo(np.float64).eps ** 3
"""``eps^3``: a tangent-norm cube at or below this means the smoothed path is stationary."""


def validated_uniform_path(path, order: int) -> np.ndarray:
    """Validate a path for the Whittaker curvature and tangent estimators.

    Parameters
    ----------
    path : array_like
        ``(N, 2)`` ``(row, col)`` path in pixels.
    order : int
        Difference penalty order, already validated.

    Returns
    -------
    numpy.ndarray
        The path as a float64 ``(N, 2)`` array.

    Raises
    ------
    ValueError
        Checked in this order: not two columns; fewer than
        ``2 * order + 2`` points (so each half of the split-half
        cross-validation holds ``order + 1`` points); non-uniform spacing
        (:func:`~ciliascope.numerics.curvature.whittaker.uniform.check_uniform_spacing`);
        a non-finite coordinate, which would otherwise propagate silently
        through the smoother into meaningless output.
    """
    array = as_path_array(path)
    if array.shape[1] != 2:
        raise errors.wrong_column_count(array.shape[1])
    n = array.shape[0]
    min_required = 2 * order + 2
    if n < min_required:
        raise errors.too_few_points(n, min_required)
    check_uniform_spacing(array)
    row = first_non_finite_row(array)
    if row is not None:
        raise errors.non_finite_input(row)
    return array


def curvature_whittaker(path, pixel_size_um: float, order: int) -> np.ndarray:
    """Signed pointwise curvature in 1/um by Whittaker-Henderson smoothing
    with cross-validated lambda.

    Smooths both coordinate components of a uniformly resampled 2-D path,
    each with its own split-half cross-validated lambda, then computes
    curvature from the smoothed coordinates by central finite differences.

    Parameters
    ----------
    path
        Uniformly resampled ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    order : int
        Difference penalty order. Use 3 for curvature estimation; see Notes.

    Returns
    -------
    numpy.ndarray
        Float64 array of length ``n - 2``: the curvature in 1/um at the
        interior points ``i = 1..n-2``. The two endpoints are trimmed
        because central differences are not defined there.

    Raises
    ------
    TypeError
        If ``order`` is not an integer, or is a bool.
    ValueError
        On a negative ``order``, a non-positive or non-finite pixel size, a
        wrong column count,
        too few points, non-uniform spacing, a non-finite coordinate, a
        smoothed path that is stationary at an interior point (curvature is
        undefined there and is never rewritten to zero), or a non-finite
        curvature.

    Notes
    -----
    With ``y`` the row and ``x`` the column coordinate (Frenet curvature
    convention)::

        x'_i  = (x_{i+1} - x_{i-1}) / 2
        x''_i = x_{i+1} - 2 x_i + x_{i-1}
        kappa_i = (x'_i y''_i - y'_i x''_i) / (x'_i^2 + y'_i^2)^{3/2}

    The differences are taken in the sample index. The uniform spacing
    ``h = L / (n - 1)`` cancels identically in the curvature formula (the
    numerator carries h^3 from a first times a second derivative, the
    denominator h^3 from the tangent-norm term), so the result does not
    depend on the spacing value. The curvature in 1/px is converted to
    1/um once, by
    :func:`~ciliascope.numerics.units.per_px_to_per_um`.

    The smoothed path is stationary at a point whose cubed tangent norm
    ``(x'^2 + y'^2)^{3/2}`` is at or below ``eps^3`` (float64 machine
    epsilon cubed).

    Difference order. Order ``p = 3`` follows Eq. 13 of [1]_,
    ``p = 1 + n/2`` for Savitzky-Golay polynomial degree ``n = 4``, which
    gives the same low-frequency passband shape as a quartic polynomial
    fit. The third-order penalty leaves coordinate variation up to
    quadratic unpenalised and penalises changes in curvature (the third
    derivative), so constant and slowly varying curvature is preserved
    while noise is smoothed. Order 2 penalises the curvature signal itself
    and biases estimates toward zero. Section 3.2 of [1]_ finds no benefit
    beyond ``p = 3`` for derivative estimation at 90% peak-height fidelity,
    and higher orders increase near-boundary noise. This is the one
    statement of that rationale; the tangent and length estimators and the
    lambda selector use the same order for the same reason.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    .. [1] Schmid et al. 2022, ACS Meas. Sci. Au 2:185 (Eq. 13; Section 3.2).
    """
    pixel_size = validate_pixel_size_um(pixel_size_um)
    order = validate_difference_order(order)
    array = validated_uniform_path(path, order)

    sx, _ = smooth_whittaker_cv(array[:, 1], order)
    sy, _ = smooth_whittaker_cv(array[:, 0], order)

    dx = (sx[2:] - sx[:-2]) / 2.0
    dy = (sy[2:] - sy[:-2]) / 2.0
    d2x = sx[2:] - 2.0 * sx[1:-1] + sx[:-2]
    d2y = sy[2:] - 2.0 * sy[1:-1] + sy[:-2]
    numerator = dx * d2y - dy * d2x
    denom_sq = euclidean_sq(dx, dy)
    denominator = denom_sq * np.sqrt(denom_sq)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kappa_px = numerator / denominator
        kappa_um = per_px_to_per_um(kappa_px, pixel_size)
    stationary = denominator <= _STATIONARY_TANGENT_CUBE
    non_finite = ~np.isfinite(kappa_px) | ~np.isfinite(kappa_um)
    bad = np.flatnonzero(stationary | non_finite)
    if bad.size:
        first = int(bad[0])
        if stationary[first]:
            raise errors.stationary_path(first + 1)
        raise errors.non_finite_curvature(first + 1)
    return kappa_um
