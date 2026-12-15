"""Whittaker-Henderson smoothed chord-sum length: the smoother policy of the
Whittaker curvature estimator (order 3, split-half cross-validated lambda)
applied to arclength.

The estimator smooths the row and column coordinates of a 2-D path
independently, sums Euclidean chord lengths on the smoothed path and
converts the total to micrometres.

Notes
-----
The smoother agrees with Schmid's Java reference implementation to about
1e-14; the chord sum and unit conversion are checked against analytical
ground truth. The per-radius length tolerance on rasterized arcs decomposes
into an endpoint term plus a CLT-scaled interior-residual term.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.curvature.whittaker.lambda_selection import validate_difference_order, smooth_whittaker_cv
from ciliascope.numerics.geometry.path import (
    as_path_array,
    cumulative_chord_length,
    first_non_finite_row,
    total_chord_length_unchecked,
)
from ciliascope.numerics.length.chord import endpoint_chord_px, length_px_to_um, length_scalars
from ciliascope.numerics.units import validate_pixel_size_um


def length_whittaker_cv_with_endpoint_chord(
    path, pixel_size_um: float, order: int
) -> tuple[float, float]:
    """Whittaker-smoothed chord-sum arclength and the endpoint chord of the
    *smoothed* path, both in micrometres.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    order : int
        Difference penalty order.

    Returns
    -------
    arclength_um : float
        Chord-sum length of the smoothed path.
    chord_um : float
        Distance between the smoothed path's endpoints.

    Raises
    ------
    TypeError
        If ``order`` is not an integer.
    ValueError
        On a non-positive or non-finite pixel size, a negative order, a
        wrong column count, an empty or single-point path, a non-finite
        coordinate, a geometrically degenerate path (total chord length
        below one pixel, the B-spline length estimator's threshold, almost
        always a construction error by the caller), fewer than
        ``2 * order + 2`` points for split-half cross-validation, or a
        failed smoothing solve.

    Notes
    -----
    The chord is taken on the smoothed polyline rather than the raw input
    because that is the curve whose arclength is reported. Smoothing moves
    the endpoints, so a raw-path chord against a smoothed arclength can
    exceed the arclength on a nearly straight path and push the
    straightness ratio above 1.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    order = validate_difference_order(order)
    array = as_path_array(path)
    if array.shape[1] != 2:
        raise ValueError(f"path must have exactly 2 columns, got {array.shape[1]}")
    n = array.shape[0]
    if n == 0:
        raise ValueError("path has zero rows")
    if n < 2:
        raise ValueError("whittaker length requires at least two points")
    row = first_non_finite_row(array)
    if row is not None:
        raise ValueError(f"path contains a non-finite coordinate at row {row}")
    if total_chord_length_unchecked(array) < 1.0:
        raise ValueError(
            "path is geometrically degenerate (total chord length below one pixel)"
        )

    smoothed_rows, _ = smooth_whittaker_cv(array[:, 0], order)
    smoothed_cols, _ = smooth_whittaker_cv(array[:, 1], order)
    smoothed = np.column_stack((smoothed_rows, smoothed_cols))

    cl = cumulative_chord_length(smoothed)
    arclength_um = length_px_to_um(float(cl[-1]), pixel_size_um)
    chord_um = length_px_to_um(endpoint_chord_px(smoothed), pixel_size_um)
    return arclength_um, chord_um


def length_whittaker(path, pixel_size_um: float, order: int) -> dict:
    """Whittaker-Henderson smoothed chord-sum length of an ``(N, 2)`` ``(row, col)`` path.

    Smooths the row and column coordinates independently, sums Euclidean
    chord lengths on the smoothed path, and converts to micrometres.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    order : int
        Difference penalty order. Use 3 for cilia paths, the curvature
        estimator's derivative-preserving order (Section 3.2 of [1]_; the
        full rationale is in
        :func:`~ciliascope.numerics.curvature.whittaker.curvature.curvature_whittaker`).

    Returns
    -------
    dict
        ``{"length_um": float, "straightness_dimensionless": float}``,
        straightness being the smoothed path's endpoint chord over its
        arclength.

    Raises
    ------
    TypeError, ValueError
        On a non-positive or non-finite pixel size and on every input
        :func:`length_whittaker_cv_with_endpoint_chord` rejects.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    .. [1] Schmid et al. 2022, ACS Meas. Sci. Au 2:185.
    """
    pixel_size = validate_pixel_size_um(pixel_size_um)
    arclength_um, chord_um = length_whittaker_cv_with_endpoint_chord(
        path, pixel_size, validate_difference_order(order)
    )
    return length_scalars(arclength_um, chord_um)
