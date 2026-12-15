"""Unit tangent of the Whittaker-Henderson smoothed centerline.

The tangent is the Frenet unit tangent ``T(s) = g'(s) / |g'(s)|`` on the
smoothed centerline, computed from central differences of the same smoothing
pass :func:`~ciliascope.numerics.curvature.whittaker.curvature.curvature_whittaker`
uses, so the tangent profile aligns sample-by-sample with the curvature
profile.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.curvature.whittaker import errors
from ciliascope.numerics.curvature.whittaker.curvature import validated_uniform_path
from ciliascope.numerics.curvature.whittaker.lambda_selection import validate_difference_order, smooth_whittaker_cv
from ciliascope.numerics.geometry import euclidean_sq
from ciliascope.numerics.units import px_to_um, validate_finite_um, validate_pixel_size_um


def unit_tangents_from_differences(
    d_row: np.ndarray, d_col: np.ndarray, pixel_size_um: float, noise_sigma_floor_um: float
) -> tuple[np.ndarray, int | None]:
    """Normalise per-sample derivative vectors ``(d_row, d_col)`` in pixels to unit tangents.

    A vector whose physical magnitude ``|d| * pixel_size_um`` is at or below
    ``noise_sigma_floor_um``, or whose norm or normalised components are
    non-finite, has no reliable direction and is rejected rather than
    normalised into an arbitrary one.

    Parameters
    ----------
    d_row, d_col : numpy.ndarray
        Derivative components in pixels, one per sample.
    pixel_size_um : float
        Pixel size in micrometres, already validated.
    noise_sigma_floor_um : float
        Noise floor in micrometres, already validated.

    Returns
    -------
    tangents : numpy.ndarray
        ``(N, 2)`` ``(row, col)`` unit tangents; rows of rejected samples
        are not meaningful.
    first_bad : int or None
        Index of the first rejected sample, or ``None`` when all pass.
    """
    norm_sq = euclidean_sq(d_row, d_col)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        norm = np.sqrt(norm_sq)
        norm_um = px_to_um(norm, pixel_size_um)
        row = d_row / norm
        col = d_col / norm
    ok = (
        np.isfinite(norm_sq)
        & np.isfinite(norm_um)
        & (norm_um > noise_sigma_floor_um)
        & np.isfinite(row)
        & np.isfinite(col)
    )
    bad = np.flatnonzero(~ok)
    first_bad = int(bad[0]) if bad.size else None
    return np.column_stack((row, col)), first_bad


def tangent_whittaker(path, pixel_size_um: float, order: int, noise_sigma_floor_um: float) -> np.ndarray:
    """Unit tangent at each interior sample of the Whittaker-Henderson smoothed centerline.

    Smooths the row and column coordinates with the split-half
    cross-validated lambda, as :func:`curvature_whittaker
    <ciliascope.numerics.curvature.whittaker.curvature.curvature_whittaker>`
    does, and takes central differences ``(z_{i+1} - z_{i-1}) / 2`` at each
    interior sample ``i = 1..n-2``.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels, uniformly resampled in arc
        length. The smoother's frequency-domain characterisation holds only
        for uniform spacing, so non-uniform input is rejected.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    order : int
        Difference penalty order.
    noise_sigma_floor_um : float
        Noise floor in micrometres; finite and non-negative. The tangent is
        dimensionless, but a central-difference vector whose physical
        magnitude is at or below this floor is rejected instead of being
        normalised into an arbitrary direction.

    Returns
    -------
    numpy.ndarray
        ``(n - 2, 2)`` float64 array of ``(tangent_row, tangent_col)``. The
        two endpoints are trimmed because central differences are not
        defined there.

    Raises
    ------
    TypeError
        If ``order`` is not an integer, or is a bool.
    ValueError
        On a negative ``order``, a non-positive or non-finite pixel size, a
        non-finite or negative noise floor, a wrong column count, too few points, non-uniform
        spacing, a non-finite coordinate, or a sample whose difference
        vector is at or below the noise floor (a stationary path).
    """
    pixel_size = validate_pixel_size_um(pixel_size_um)
    floor_um = validate_finite_um(noise_sigma_floor_um, "noise_sigma_floor_um")
    if not math.isfinite(floor_um) or floor_um < 0.0:
        raise ValueError(
            f"noise_sigma_floor_um must be non-negative, got {noise_sigma_floor_um!r}"
        )
    order = validate_difference_order(order)
    array = validated_uniform_path(path, order)

    sx, _ = smooth_whittaker_cv(array[:, 1], order)
    sy, _ = smooth_whittaker_cv(array[:, 0], order)

    d_row = (sy[2:] - sy[:-2]) / 2.0
    d_col = (sx[2:] - sx[:-2]) / 2.0
    tangents, first_bad = unit_tangents_from_differences(d_row, d_col, pixel_size, floor_um)
    if first_bad is not None:
        raise errors.stationary_path(first_bad + 1)
    return tangents
