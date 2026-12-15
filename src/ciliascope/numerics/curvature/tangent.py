"""B-spline unit tangent paired with the B-spline curvature estimator.

The tangent definition is the Frenet unit tangent ``T(s) = g'(s) / |g'(s)|``
on the smoothed centerline. :func:`tangent_bspline` fits the same parametric
cubic B-spline :func:`~ciliascope.numerics.curvature.bspline.curvature_bspline`
uses, with the same trim, minimum length, non-finite and chord-length
guards, so the tangent and curvature profiles align sample by sample on the
same input. The Whittaker-Henderson counterpart is
:func:`ciliascope.numerics.curvature.whittaker.tangent.tangent_whittaker`;
both normalise through the one noise-floor-aware routine
:func:`~ciliascope.numerics.curvature.whittaker.tangent.unit_tangents_from_differences`.

Output rows are ``(tangent_row, tangent_col)``, the coordinate convention of
the input path.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.bspline.fitpack import evaluate_curve_component
from ciliascope.numerics.curvature.bspline import (
    fitted_curvature_spline,
    trimmed_bounds,
    validate_trim,
)
from ciliascope.numerics.curvature.whittaker.tangent import unit_tangents_from_differences
from ciliascope.numerics.geometry.path import as_path_array
from ciliascope.numerics.units import validate_finite_um, validate_pixel_size_um

_SPLINE_DEGREE = 3


def tangent_bspline(
    path, pixel_size_um: float, trim_k: int, noise_sigma_floor_um: float
) -> np.ndarray:
    """Unit tangent at each retained sample of the fitted cubic B-spline.

    The spline is the one
    :func:`~ciliascope.numerics.curvature.bspline.curvature_bspline` fits
    (budget ``N / 6``); its first derivative at each vertex's chord-length
    parameter is normalised to unit length.

    Parameters
    ----------
    path
        Raw ``(N, 2)`` ``(row, col)`` rasterized path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    trim_k : int
        Samples dropped from each end.
    noise_sigma_floor_um : float
        Noise floor in micrometres; finite and non-negative. The tangent is
        dimensionless, but a derivative vector whose physical magnitude
        ``|g'| * pixel_size_um`` is at or below this floor is rejected
        instead of being normalised into an arbitrary direction.

    Returns
    -------
    numpy.ndarray
        ``(N - 2 * trim_k, 2)`` float64 array of
        ``(tangent_row, tangent_col)``.

    Raises
    ------
    TypeError, ValueError
        On a non-positive or non-finite pixel size, a non-finite or negative
        noise floor, every input ``curvature_bspline`` rejects, or a sample
        whose derivative is at or below the noise floor.
    """
    array = as_path_array(path)
    trim = validate_trim(trim_k)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    floor_um = validate_finite_um(noise_sigma_floor_um, "noise_sigma_floor_um")
    if not math.isfinite(floor_um) or floor_um < 0.0:
        raise ValueError(
            f"noise_sigma_floor_um must be non-negative, got {noise_sigma_floor_um!r}"
        )
    fit = fitted_curvature_spline(array)
    # The fit stores the column coordinate in coeffs_x and the row
    # coordinate in coeffs_y, so the derivatives are read back in that order
    # to line up with the path's (row, col) columns.
    d_col = evaluate_curve_component(fit.knots, fit.coeffs_x, fit.parameters, _SPLINE_DEGREE, 1)
    d_row = evaluate_curve_component(fit.knots, fit.coeffs_y, fit.parameters, _SPLINE_DEGREE, 1)
    start, end = trimmed_bounds(array.shape[0], trim)
    tangents, first_bad = unit_tangents_from_differences(
        d_row[start:end], d_col[start:end], pixel_size, floor_um
    )
    if first_bad is not None:
        raise ValueError(
            f"tangent at output index {first_bad} has no direction: the fitted derivative "
            f"there is at or below the noise floor of {floor_um} um"
        )
    return tangents
