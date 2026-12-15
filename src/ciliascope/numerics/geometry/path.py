"""Polyline primitives on ``(row, col)`` pixel coordinates.

Cumulative arc length and uniform arc-length resampling of ``(N, 2)`` paths,
a windowed profile mean, and a closed-polygon simplicity test.

Checked cumulative-length and resampling functions reject wrong column
counts, empty paths, non-finite coordinates and non-finite computed lengths.
Resampling additionally requires two input points and an integer output
count of at least two. The explicitly unchecked chord helpers leave
validation to their callers.

Notes
-----
Zero-length segments. A caller may pass a path with two consecutive
coincident points, and :func:`resample_uniform` must not divide by zero
there. The guard is the exact test ``seg_len == 0.0``, with no tolerance:
two finite coincident points are ``sqrt(0 + 0) = 0`` apart exactly, and
adding that zero to a finite running total is exact under IEEE 754.

Summation order. The running chord sum is accumulated left to right
(``np.cumsum`` is a sequential scan), never pairwise, so the totals carry
the forward-error bound of the naive recursive sum that the length
estimators' tolerances are derived from.
"""

from __future__ import annotations

import operator
import math
from fractions import Fraction

import numpy as np

from ciliascope.numerics.units import px_to_um, validate_pixel_size_um


def as_path_array(path) -> np.ndarray:
    """``path`` as a 2-D float64 array, without a column check.

    Parameters
    ----------
    path
        Array-like path.

    Returns
    -------
    numpy.ndarray
        Float64 array.

    Raises
    ------
    ValueError
        If the array is not 2-D.
    """
    array = np.asarray(path, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"path must be a 2-D (N, 2) array, got shape {array.shape}")
    return array


def validate_path_columns(path: np.ndarray) -> None:
    """Check that ``path`` has exactly two columns ``(row, col)``.

    Parameters
    ----------
    path : numpy.ndarray
        2-D path array.

    Raises
    ------
    ValueError
        If the column count is not two.
    """
    if path.shape[1] != 2:
        raise ValueError(f"path must have exactly 2 columns, got {path.shape[1]}")


def first_non_finite_row(path: np.ndarray) -> int | None:
    """Index of the first row holding a NaN or infinite coordinate.

    Parameters
    ----------
    path : numpy.ndarray
        2-D path array.

    Returns
    -------
    int or None
        The row index, or ``None`` when every coordinate is finite.
    """
    bad = np.flatnonzero(~np.isfinite(path).all(axis=1))
    return int(bad[0]) if bad.size else None


def _non_finite_error(row: int) -> ValueError:
    return ValueError(f"path contains a non-finite coordinate at row {row}")


def chord_lengths_unchecked(path: np.ndarray) -> np.ndarray:
    """Segment lengths of an ``(N, 2)`` path, without validation.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path; shape and finiteness are the caller's
        responsibility.

    Returns
    -------
    numpy.ndarray
        Float64 lengths ``sqrt(dr*dr + dc*dc)``, length ``N - 1``.
        Coordinates are promoted to float64 before subtraction; arithmetic
        overflow propagates unchanged.
    """
    path = np.asarray(path, dtype=np.float64)
    dr = path[1:, 0] - path[:-1, 0]
    dc = path[1:, 1] - path[:-1, 1]
    return np.sqrt(dr * dr + dc * dc)


def cumulative_chord_length_unchecked(path: np.ndarray) -> np.ndarray:
    """Running Euclidean chord sum along an ``(N, 2)`` path, without validation.

    The B-spline chord-length parameterisations call this directly because
    they validate their inputs themselves and keep their own degenerate-path
    handling.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path.

    Returns
    -------
    numpy.ndarray
        Float64 array of length ``N`` summed left to right; element ``0`` is
        ``0.0``. An empty path gives an empty array, and a non-finite
        coordinate propagates into every later element.
    """
    n = path.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if n > 1:
        out[1:] = np.cumsum(chord_lengths_unchecked(path))
    return out


def total_chord_length_unchecked(path: np.ndarray) -> float:
    """Total Euclidean chord length of an ``(N, 2)`` path in pixels, summed left to right.

    Estimators compare it against a one-pixel floor to reject paths whose
    points are all (or nearly all) coincident.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path in pixels, not validated.

    Returns
    -------
    float
        Total chord length; ``0.0`` for fewer than two points.
    """
    if path.shape[0] < 2:
        return 0.0
    return float(np.cumsum(chord_lengths_unchecked(path))[-1])


def cumulative_chord_length(path) -> np.ndarray:
    """Cumulative chord length in pixels along a 2-D path.

    Parameters
    ----------
    path
        ``(N, 2)`` array of ``(row, col)`` coordinates in pixels.

    Returns
    -------
    numpy.ndarray
        Float64 array of length ``N`` whose element ``i`` is the distance
        from ``path[0]`` to ``path[i]`` along the piecewise-linear
        interpolant of the points. Element ``0`` is exactly ``0.0``.

    Raises
    ------
    ValueError
        On an array that is not 2-D, a wrong column count, a zero-row path,
        any NaN or infinite coordinate, or an accumulation that overflows.
    """
    array = as_path_array(path)
    validate_path_columns(array)
    if array.shape[0] == 0:
        raise ValueError("path has zero rows")
    row = first_non_finite_row(array)
    if row is not None:
        raise _non_finite_error(row)
    result = cumulative_chord_length_unchecked(array)
    if not np.all(np.isfinite(result)):
        raise ValueError("path chord accumulation produced a non-finite length")
    return result


def cumulative_chord_length_um(path, pixel_size_um: float) -> np.ndarray:
    """Cumulative chord length in micrometres: :func:`cumulative_chord_length` times pixel size.

    Parameters
    ----------
    path
        ``(N, 2)`` array of ``(row, col)`` coordinates in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.

    Returns
    -------
    numpy.ndarray
        Float64 array of length ``N`` in micrometres.

    Raises
    ------
    ValueError
        On a non-positive or non-finite pixel size, a non-finite conversion
        result, and every input :func:`cumulative_chord_length` rejects.
    """
    array = as_path_array(path)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    result = px_to_um(cumulative_chord_length(array), pixel_size)
    if not np.all(np.isfinite(result)):
        raise ValueError("path length in micrometres must remain finite")
    return result


def resample_uniform(path, n_out: int) -> np.ndarray:
    """Resample a 2-D path to uniform arc-length spacing by piecewise-linear interpolation.

    Parameters
    ----------
    path
        ``(N, 2)`` array of ``(row, col)`` coordinates in pixels, ``N >= 2``.
    n_out : int
        Number of output points, at least 2.

    Returns
    -------
    numpy.ndarray
        ``(n_out, 2)`` array whose rows lie on the input's piecewise-linear
        interpolant at arc-length positions ``s_i = total * i / (n_out - 1)``.
        On a segment of zero chord length (two consecutive coincident points)
        the interpolation parameter is ``0.0``, so the resampled point lands
        at the segment start.

    Raises
    ------
    TypeError
        If ``n_out`` is not an integer, or is a bool.
    ValueError
        On a wrong column count, fewer than two input points, ``n_out < 2``,
        or a non-finite coordinate.
    """
    array = as_path_array(path)
    validate_path_columns(array)
    n_in = array.shape[0]
    if n_in == 0:
        raise ValueError("path has zero rows")
    if n_in < 2:
        raise ValueError("resampling requires at least two input points")
    if isinstance(n_out, (bool, np.bool_)):
        raise TypeError("n_out must be an integer count, not a boolean value")
    try:
        n_out = operator.index(n_out)
    except TypeError as error:
        raise TypeError("n_out must be an integer count") from error
    if n_out < 2:
        raise ValueError(f"resample output size {n_out} is less than the minimum 2")
    cl_array = cumulative_chord_length(array)

    cl = cl_array.tolist()
    rows = array[:, 0].tolist()
    cols = array[:, 1].tolist()
    total = cl[n_in - 1]
    denominator = float(n_out - 1)
    out = np.empty((n_out, 2), dtype=np.float64)
    j = 0
    for i in range(n_out):
        target_s = total * float(i) / denominator
        while j + 1 < n_in - 1 and cl[j + 1] < target_s:
            j += 1
        seg_len = cl[j + 1] - cl[j]
        t = 0.0 if seg_len == 0.0 else (target_s - cl[j]) / seg_len
        out[i, 0] = rows[j] + t * (rows[j + 1] - rows[j])
        out[i, 1] = cols[j] + t * (cols[j + 1] - cols[j])
    return out


def trapezoid_mean_over_window(values, arclength, start: float, end: float) -> float:
    """Arclength-weighted mean of a piecewise-linear profile over ``[start, end]``.

    Parameters
    ----------
    values
        Profile values.
    arclength
        Arclength of each value, same length as ``values``; the caller
        guarantees at least two samples.
    start, end : float
        Window ends, in the units of ``arclength``; the caller guarantees
        ``end > start``.

    Returns
    -------
    float
        The window mean.

    Notes
    -----
    Each segment ``[arclength[i], arclength[i + 1]]`` is clipped to the
    window, the profile is linearly interpolated at the clipped ends, and the
    trapezoid areas are summed left to right and divided by the window
    length. Zero-length segments carry no area and are skipped, so coincident
    arclength samples never divide by zero.
    """
    v = [float(x) for x in values]
    s = [float(x) for x in arclength]
    integral = 0.0
    for i in range(len(v) - 1):
        seg_start = s[i]
        seg_end = s[i + 1]
        overlap_start = seg_start if seg_start >= start else start
        overlap_end = seg_end if seg_end <= end else end
        if overlap_end <= overlap_start or seg_end == seg_start:
            continue
        seg_span = seg_end - seg_start
        value_start = v[i] + (v[i + 1] - v[i]) * ((overlap_start - seg_start) / seg_span)
        value_end = v[i] + (v[i + 1] - v[i]) * ((overlap_end - seg_start) / seg_span)
        integral += 0.5 * (value_start + value_end) * (overlap_end - overlap_start)
    return integral / (end - start)


def _orient(p, q, r) -> int:
    a, b = q[0] - p[0], r[1] - p[1]
    c, d = q[1] - p[1], r[0] - p[0]
    left, right = a * b, c * d
    cross = left - right
    if (
        not math.isfinite(cross)
        or (abs(left) < 2.0**-1022 and a != 0.0 and b != 0.0)
        or (abs(right) < 2.0**-1022 and c != 0.0 and d != 0.0)
    ):
        # Exact binary-rational coordinates retain orientation when products
        # overflow or fall below binary64's minimum normal value, 2**-1022.
        # Ordinary determinants keep their float64 order.
        px, py = map(Fraction, p)
        qx, qy = map(Fraction, q)
        rx, ry = map(Fraction, r)
        cross = (qx - px) * (ry - py) - (qy - py) * (rx - px)
    if cross > 0.0:
        return 1
    if cross < 0.0:
        return -1
    return 0


def _on_segment(p, q, r) -> bool:
    return (
        min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    )


def _segments_intersect(a1, a2, b1, b2) -> bool:
    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)
    if o1 != o2 and o3 != o4:
        return True
    # A collinear endpoint of one segment lying on the other is still a
    # crossing for the simple-ring predicate.
    if o1 == 0 and _on_segment(a1, b1, a2):
        return True
    if o2 == 0 and _on_segment(a1, b2, a2):
        return True
    if o3 == 0 and _on_segment(b1, a1, b2):
        return True
    if o4 == 0 and _on_segment(b1, a2, b2):
        return True
    return False


def polygon_is_simple(vertices) -> bool:
    """True when the closed polygon through ``vertices`` has no self-intersection.

    Parameters
    ----------
    vertices
        ``(N, 2)`` array, read as a closed ring: the last vertex connects
        back to the first, and a repeated closing vertex is dropped.

    Returns
    -------
    bool
        Whether no two non-adjacent edges intersect. Polygons with fewer
        than four vertices are simple because no two non-adjacent edges
        exist.

    Raises
    ------
    ValueError
        On a shape other than ``(N, 2)``, or a non-finite coordinate,
        because every orientation comparison against NaN is false and a
        non-simple polygon could otherwise pass.

    Notes
    -----
    The test is the O(n^2) scan over non-adjacent edge pairs with early
    exit, using the orientation predicate plus the collinear-overlap cases;
    adjacent edges and the closing wrap pair share an endpoint and are
    excluded. The orientation is computed in float64, and in exact rational
    arithmetic when a product overflows or falls below the smallest normal
    float64, 2**-1022. Boundary editing calls this once when a boundary is
    confirmed, so the quadratic scan stays off interactive paths.

    The general intersection-counting problem is Bentley and Ottmann (IEEE
    Trans. Computers C-28, 1979); the predicate-only variant is Shamos and
    Hoey (FOCS 1976). Their sweep line only pays off past roughly a thousand
    vertices.
    """
    arr = np.asarray(vertices, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        shape = arr.shape if arr.ndim == 2 else arr.shape + (1,) * (2 - arr.ndim)
        raise ValueError(f"vertices must be (N, 2), got ({shape[0]}, {shape[1]})")
    pts = [(float(r), float(c)) for r, c in arr.tolist()]
    for index, (x, y) in enumerate(pts):
        if not (np.isfinite(x) and np.isfinite(y)):
            raise _non_finite_error(index)
    n = len(pts)
    if n > 1 and pts[0] == pts[n - 1]:
        n -= 1
    if n < 4:
        return True
    for i in range(n):
        a1 = pts[i]
        a2 = pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(a1, a2, pts[j], pts[(j + 1) % n]):
                return False
    return True
