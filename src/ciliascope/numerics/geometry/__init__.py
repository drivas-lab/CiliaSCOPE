"""Two-dimensional pixel-surface geometry: points, segments, exposed faces and
the distance reductions over them.

Coordinates are ``(row, col)`` in pixels, image convention (row increases
downward).

Notes
-----
One kernel. :func:`euclidean_sq` and :func:`euclidean` hold the only copy of
the Euclidean distance arithmetic. The norm is
``sqrt(d_row*d_row + d_col*d_col)``, not ``math.hypot``: the spline, length
and curvature estimators have forward-error bounds keyed to this exact
operation order, and ``hypot`` rounds differently. The vectorised reductions
evaluate the same two products and one sum per element, so they produce the
same bits.

No single "distance". Three metric models share the same raster:
point-centre (a pixel is a point at its lattice centre), square-union (a
pixel is a closed unit square, so touching pixels are distance 0), and
geodesic (along a skeleton, not in this module). A polymorphic
``distance(a, b)`` would have to pick one silently, so there is none.
Point-centre reductions take ``(N, 2)`` arrays of pixel centres
(:func:`min_distance`, :func:`nearest_pixel_distance`,
:func:`nearest_neighbor_distances`); square-union reductions take the
:class:`SquareUnionFaces` of a mask (:func:`square_union_distance`,
:func:`points_to_faces_distance_sq`).

Every minimum is taken over squared distances and square-rooted once, which
is bit-identical to the minimum over per-pair square roots because ``sqrt``
is correctly rounded and monotone. The minimum of a set does not depend on
the order the set is visited, so vectorised reductions agree with a
sequential scan.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ciliascope.numerics.mask._validation import bool_mask


def euclidean_sq(d_row, d_col):
    """Squared Euclidean length of a row/col delta: ``d_row*d_row + d_col*d_col``.

    The comparison currency of the distance reductions: they minimise over
    squares so ties resolve without a square root.

    Parameters
    ----------
    d_row, d_col
        Row and column differences, scalars or arrays (elementwise);
        promoted to float64 before arithmetic.

    Returns
    -------
    float or numpy.ndarray
        The squared length. It can overflow; measured-distance callers check
        finiteness.
    """
    d_row = np.asarray(d_row, dtype=np.float64) if np.ndim(d_row) else float(d_row)
    d_col = np.asarray(d_col, dtype=np.float64) if np.ndim(d_col) else float(d_col)
    return d_row * d_row + d_col * d_col


def euclidean(d_row, d_col):
    """Euclidean length of a row/col delta, ``sqrt(d_row*d_row + d_col*d_col)``.

    Parameters
    ----------
    d_row, d_col
        Row and column differences, scalars or arrays.

    Returns
    -------
    float or numpy.ndarray
        Scalars give a Python float (``math.sqrt``), arrays an array
        (``np.sqrt``). Both are correctly rounded, so the two agree bit for
        bit.
    """
    sq = euclidean_sq(d_row, d_col)
    if isinstance(sq, np.ndarray):
        return np.sqrt(sq)
    return math.sqrt(sq)


def point_to_segment_sq(
    p_row: float, p_col: float, s_row: float, s_col: float, e_row: float, e_col: float
) -> float:
    """Squared distance from a point to the finite segment from ``s`` to ``e``.

    Projects the point onto the segment's supporting line, clamps the
    projection parameter to ``[0, 1]`` so the foot stays on the finite
    segment, and returns the squared distance to that foot. A zero-length
    segment (``s == e``, caught by the exact ``len_sq == 0.0`` test)
    degenerates to the squared point-to-``s`` distance.

    Parameters
    ----------
    p_row, p_col : float
        The point, finite.
    s_row, s_col, e_row, e_col : float
        Segment start and end, finite.

    Returns
    -------
    float
        The squared distance; it can overflow.

    Raises
    ------
    ValueError
        On a non-finite coordinate, a non-finite squared segment length, or
        an unrepresentable projection parameter.
    """
    p_row, p_col, s_row, s_col, e_row, e_col = map(
        float, (p_row, p_col, s_row, s_col, e_row, e_col)
    )
    for name, value in zip(
        ("p_row", "p_col", "s_row", "s_col", "e_row", "e_col"),
        (p_row, p_col, s_row, s_col, e_row, e_col),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite coordinate")
    d_row = e_row - s_row
    d_col = e_col - s_col
    len_sq = d_row * d_row + d_col * d_col
    if not math.isfinite(len_sq):
        raise ValueError("segment squared length must remain finite for projection")
    if len_sq == 0.0:
        a = p_row - s_row
        b = p_col - s_col
        return a * a + b * b
    t = ((p_row - s_row) * d_row + (p_col - s_col) * d_col) / len_sq
    if not math.isfinite(t):
        raise ValueError("segment projection parameter must remain finite")
    # Clamp the projection to the finite segment's endpoints.
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    closest_row = s_row + t * d_row
    closest_col = s_col + t * d_col
    a = p_row - closest_row
    b = p_col - closest_col
    return a * a + b * b


def point_to_polyline_distance(point_yx, points_yx) -> float:
    """Minimum Euclidean distance in pixels from a ``(row, col)`` point to a polyline.

    Parameters
    ----------
    point_yx
        ``(row, col)`` point.
    points_yx
        ``(N, 2)`` row/col vertices; the polyline is the chain of segments
        through them.

    Returns
    -------
    float
        The smallest point-to-segment distance over the segments. Each
        projection is clamped to its segment's endpoints, so the two free
        ends behave as round caps. A single-vertex polyline gives the
        point-to-vertex distance. An empty polyline, or a non-finite
        minimum, gives ``inf``: no nearest vertex is defined.

    Raises
    ------
    ValueError
        When ``point_yx`` does not hold exactly two values or a non-empty
        ``points_yx`` is not ``(N, 2)``, when a coordinate is non-finite, or
        when a segment projection is not representable.
    """
    point = np.asarray(point_yx, dtype=np.float64).reshape(-1)
    if point.size != 2:
        raise ValueError(f"point_yx must have exactly 2 elements, got {point.size}")
    if not np.all(np.isfinite(point)):
        raise ValueError("point_yx must contain only finite coordinates")
    polyline = np.asarray(points_yx, dtype=np.float64)
    if polyline.ndim != 2:
        raise ValueError(f"points_yx must be an (N, 2) array, got shape {list(polyline.shape)}")
    if polyline.shape[0] != 0 and polyline.shape[1] != 2:
        raise ValueError(f"points_yx must be an (N, 2) array, got shape {list(polyline.shape)}")
    if not np.all(np.isfinite(polyline)):
        raise ValueError("points_yx must contain only finite coordinates")
    p_row = float(point[0])
    p_col = float(point[1])
    count = polyline.shape[0]
    if count == 0:
        return math.inf
    if count == 1:
        distance = math.sqrt(
            euclidean_sq(p_row - float(polyline[0, 0]), p_col - float(polyline[0, 1]))
        )
        return distance if math.isfinite(distance) else math.inf
    best_sq = math.inf
    rows = polyline[:, 0].tolist()
    cols = polyline[:, 1].tolist()
    for index in range(count - 1):
        sq = point_to_segment_sq(
            p_row, p_col, rows[index], cols[index], rows[index + 1], cols[index + 1]
        )
        if sq < best_sq:
            best_sq = sq
    distance = math.sqrt(best_sq)
    return distance if math.isfinite(distance) else math.inf


# ----------------------------------------------------------------------------
# Point-centre model
# ----------------------------------------------------------------------------


def _points(points, name: str) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.size == 0:
        return array.reshape(0, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must be an (N, 2) array of (row, col), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


_PAIR_CHUNK = 4_000_000


def min_squared_distance(a, b) -> float:
    """Minimum squared point-centre distance between two ``(N, 2)`` point clouds.

    Parameters
    ----------
    a, b
        ``(N, 2)`` arrays of ``(row, col)`` points, finite.

    Returns
    -------
    float
        The minimum squared distance; ``inf`` when either cloud is empty.

    Raises
    ------
    ValueError
        On a non-empty array that is not ``(N, 2)``, or a non-finite
        coordinate.
    """
    pa = _points(a, "a")
    pb = _points(b, "b")
    if pa.shape[0] == 0 or pb.shape[0] == 0:
        return math.inf
    best = math.inf
    step = max(1, _PAIR_CHUNK // pb.shape[0])
    for start in range(0, pa.shape[0], step):
        block = pa[start : start + step]
        sq = euclidean_sq(block[:, 0:1] - pb[None, :, 0], block[:, 1:2] - pb[None, :, 1])
        value = float(sq.min())
        if value < best:
            best = value
    return best


def min_distance(a, b) -> float | None:
    """Minimum Euclidean distance (point-centre model) between two point clouds.

    Parameters
    ----------
    a, b
        ``(N, 2)`` arrays of ``(row, col)`` points, finite.

    Returns
    -------
    float or None
        The distance in pixels; ``None`` when either cloud is empty or the
        minimum is not finite.

    Raises
    ------
    ValueError
        As :func:`min_squared_distance`.
    """
    best_sq = min_squared_distance(a, b)
    if not math.isfinite(best_sq):
        return None
    distance = math.sqrt(best_sq)
    return distance if math.isfinite(distance) else None


def nearest_pixel_distance(query_row: float, query_col: float, pixels) -> float | None:
    """Minimum point-centre distance from one query point to a set of pixel centres.

    Parameters
    ----------
    query_row, query_col : float
        The query point.
    pixels
        ``(N, 2)`` array of ``(row, col)`` centres, for example the
        foreground or inner-boundary pixels of a mask in another channel.

    Returns
    -------
    float or None
        The distance in pixels; ``None`` when the set is empty or the
        minimum is not finite.

    Raises
    ------
    ValueError
        As :func:`min_squared_distance`.
    """
    return min_distance(np.array([[query_row, query_col]], dtype=np.float64), pixels)


def nearest_neighbor_distances(points) -> np.ndarray | None:
    """Per-point nearest-neighbour distance within one ``(N, 2)`` point cloud.

    Parameters
    ----------
    points
        ``(N, 2)`` array of ``(row, col)`` points, finite.

    Returns
    -------
    numpy.ndarray or None
        Distance in pixels from each point to its nearest other point;
        ``None`` when fewer than two points exist (no neighbour is defined)
        or any per-point minimum is not finite.

    Raises
    ------
    ValueError
        On a non-empty array that is not ``(N, 2)``, or a non-finite
        coordinate.
    """
    p = _points(points, "points")
    n = p.shape[0]
    if n < 2:
        return None
    out = np.empty(n, dtype=np.float64)
    step = max(1, _PAIR_CHUNK // n)
    for start in range(0, n, step):
        block = p[start : start + step]
        sq = euclidean_sq(block[:, 0:1] - p[None, :, 0], block[:, 1:2] - p[None, :, 1])
        idx = np.arange(block.shape[0])
        sq[idx, start + idx] = math.inf
        out[start : start + block.shape[0]] = np.sqrt(sq.min(axis=1))
    if not np.all(np.isfinite(out)):
        return None
    return out


def mean_nearest_neighbor(points) -> float | None:
    """Mean of the per-point nearest-neighbour distances, summed in point order.

    Parameters
    ----------
    points
        ``(N, 2)`` array of ``(row, col)`` points, finite.

    Returns
    -------
    float or None
        The mean in pixels; ``None`` when fewer than two points exist or the
        mean is not finite.

    Raises
    ------
    ValueError
        As :func:`nearest_neighbor_distances`.
    """
    nn = nearest_neighbor_distances(points)
    if nn is None:
        return None
    total = 0.0
    for value in nn.tolist():
        total += value
    mean = total / nn.size
    return mean if math.isfinite(mean) else None


# ----------------------------------------------------------------------------
# Square-union model
# ----------------------------------------------------------------------------


class SquareUnionFaces(NamedTuple):
    """Exposed unit-square faces of a pixel set, square-union model.

    Coordinates are half-integers for faces of a pixel mask.

    Attributes
    ----------
    horizontal : numpy.ndarray
        ``(H, 3)`` with columns ``(row, col_start, col_end)``: a face at
        constant ``row`` spanning ``[col_start, col_end]``.
    vertical : numpy.ndarray
        ``(V, 3)`` with columns ``(col, row_start, row_end)``.
    """

    horizontal: np.ndarray
    vertical: np.ndarray

    @property
    def count(self) -> int:
        """Total number of faces."""
        return int(self.horizontal.shape[0] + self.vertical.shape[0])


def boundary_faces(mask) -> SquareUnionFaces:
    """Exposed faces of the closed unit squares of a 2-D boolean mask.

    Each foreground pixel ``(r, c)`` is the closed square
    ``[r - 0.5, r + 0.5] x [c - 0.5, c + 0.5]``. A face is emitted where the
    neighbouring pixel across it is background or outside the image (the
    image edge counts as background). The face set is the boundary of the
    union of squares under the square-union metric.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    SquareUnionFaces
        The exposed faces; both arrays are empty for an empty mask.

    Notes
    -----
    The work is confined to the mask's foreground bounding box padded by one
    background pixel; a padded neighbour is background exactly where the
    image edge would be, so the face set is the same as a full-frame scan.
    """
    m = bool_mask(mask)
    empty = np.empty((0, 3), dtype=np.float64)
    rows_any = np.flatnonzero(m.any(axis=1))
    if rows_any.size == 0:
        return SquareUnionFaces(empty, empty.copy())
    cols_any = np.flatnonzero(m.any(axis=0))
    r0 = int(rows_any[0])
    c0 = int(cols_any[0])
    crop = np.pad(m[r0 : int(rows_any[-1]) + 1, c0 : int(cols_any[-1]) + 1], 1)
    r0 -= 1
    c0 -= 1
    inner = crop[1:-1, 1:-1]
    up = inner & ~crop[:-2, 1:-1]
    down = inner & ~crop[2:, 1:-1]
    left = inner & ~crop[1:-1, :-2]
    right = inner & ~crop[1:-1, 2:]
    # Offsets: `inner` index (i, j) is image pixel (i + r0 + 1, j + c0 + 1).
    h_parts = []
    for flags, d_row in ((up, -0.5), (down, 0.5)):
        rr, cc = np.nonzero(flags)
        row = (rr + (r0 + 1)).astype(np.float64)
        col = (cc + (c0 + 1)).astype(np.float64)
        h_parts.append(np.column_stack((row + d_row, col - 0.5, col + 0.5)))
    v_parts = []
    for flags, d_col in ((left, -0.5), (right, 0.5)):
        rr, cc = np.nonzero(flags)
        row = (rr + (r0 + 1)).astype(np.float64)
        col = (cc + (c0 + 1)).astype(np.float64)
        v_parts.append(np.column_stack((col + d_col, row - 0.5, row + 0.5)))
    return SquareUnionFaces(np.concatenate(h_parts), np.concatenate(v_parts))


def _interval_gap(a_start, a_end, b_start, b_end):
    """Separation between two inclusive intervals; zero when they overlap."""
    return np.where(
        a_end < b_start, b_start - a_end, np.where(b_end < a_start, a_start - b_end, 0.0)
    )


def _point_interval_gap(value, start, end):
    """Distance from a scalar to an inclusive interval; zero when inside."""
    return np.where(value < start, start - value, np.where(value > end, value - end, 0.0))


def _validated_faces(faces: SquareUnionFaces) -> SquareUnionFaces:
    arrays = []
    for name, values in (("horizontal", faces.horizontal), ("vertical", faces.vertical)):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(f"{name} faces must have shape (N, 3)")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} faces must contain only finite coordinates")
        if np.any(array[:, 1] > array[:, 2]):
            raise ValueError(f"{name} face interval starts must not exceed their ends")
        arrays.append(array)
    return SquareUnionFaces(*arrays)


def _min_sq_face_kind(a: np.ndarray, b: np.ndarray, kind: str) -> float:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return math.inf
    best = math.inf
    step = max(1, _PAIR_CHUNK // b.shape[0])
    for start in range(0, a.shape[0], step):
        x = a[start : start + step]
        x0, x1, x2 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y0, y1, y2 = b[None, :, 0], b[None, :, 1], b[None, :, 2]
        if kind == "HH":
            d_row = x0 - y0
            d_col = _interval_gap(x1, x2, y1, y2)
        elif kind == "VV":
            d_row = _interval_gap(x1, x2, y1, y2)
            d_col = x0 - y0
        else:  # "HV": x horizontal (row, c0, c1), y vertical (col, r0, r1)
            d_row = _point_interval_gap(x0, y1, y2)
            d_col = _point_interval_gap(y0, x1, x2)
        value = float(euclidean_sq(d_row, d_col).min())
        if value < best:
            best = value
    return best


def square_union_distance_sq(a: SquareUnionFaces, b: SquareUnionFaces) -> float:
    """Minimum squared face-to-face distance between two face sets.

    Parameters
    ----------
    a, b : SquareUnionFaces
        Face sets with finite coordinates and ordered intervals.

    Returns
    -------
    float
        The minimum squared distance; ``inf`` if either set is empty.

    Raises
    ------
    ValueError
        On a face array that is not ``(N, 3)``, a non-finite coordinate, or
        an interval whose start exceeds its end.

    Notes
    -----
    Each face pair's distance is the axis-aligned closed form: a signed
    difference on each face's constant axis, an interval gap for parallel
    faces, a point-to-interval clamp for perpendicular faces. On
    half-integer faces every step is exact.
    """
    a = _validated_faces(a)
    b = _validated_faces(b)
    return min(
        _min_sq_face_kind(a.horizontal, b.horizontal, "HH"),
        _min_sq_face_kind(a.vertical, b.vertical, "VV"),
        _min_sq_face_kind(a.horizontal, b.vertical, "HV"),
        _min_sq_face_kind(b.horizontal, a.vertical, "HV"),
    )


def square_union_distance(a: SquareUnionFaces, b: SquareUnionFaces) -> float | None:
    """Minimum boundary-to-boundary distance in pixels between two square unions.

    Parameters
    ----------
    a, b : SquareUnionFaces
        Face sets of the two objects.

    Returns
    -------
    float or None
        The distance. Intersecting boundaries give exactly ``0.0``.
        Containment can give a positive distance even when the object
        supports overlap. ``None`` when either face set is empty or the
        minimum is not finite.

    Raises
    ------
    ValueError
        As :func:`square_union_distance_sq`.
    """
    best_sq = square_union_distance_sq(a, b)
    if not math.isfinite(best_sq):
        return None
    distance = math.sqrt(best_sq)
    return distance if math.isfinite(distance) else None


def points_to_faces_distance_sq(rows, cols, faces: SquareUnionFaces) -> np.ndarray:
    """Per-point minimum squared distance from ``(row, col)`` points to a face set.

    For a horizontal face the separation is the signed row difference and
    the clamped column gap to its span; for a vertical face the clamped row
    gap and the signed column difference.

    Parameters
    ----------
    rows, cols
        Equal-length 1-D arrays of finite point coordinates.
    faces : SquareUnionFaces
        The face set.

    Returns
    -------
    numpy.ndarray
        Squared distance per point; ``inf`` entries when the face set is
        empty.

    Raises
    ------
    ValueError
        On coordinate arrays that are not equal-length and 1-D, a non-finite
        coordinate, or an invalid face set.
    """
    r = np.asarray(rows, dtype=np.float64)
    c = np.asarray(cols, dtype=np.float64)
    if r.ndim != 1 or c.ndim != 1 or r.shape != c.shape:
        raise ValueError("rows and cols must be equal-length 1-D coordinate arrays")
    for name, values in (("rows", r), ("cols", c)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite coordinates")
    faces = _validated_faces(faces)
    out = np.full(r.shape[0], math.inf)
    if r.shape[0] == 0:
        return out
    for face_array, horizontal in ((faces.horizontal, True), (faces.vertical, False)):
        if face_array.shape[0] == 0:
            continue
        step = max(1, _PAIR_CHUNK // face_array.shape[0])
        f0 = face_array[None, :, 0]
        f1 = face_array[None, :, 1]
        f2 = face_array[None, :, 2]
        for start in range(0, r.shape[0], step):
            pr = r[start : start + step, None]
            pc = c[start : start + step, None]
            if horizontal:
                d_row = pr - f0
                d_col = _point_interval_gap(pc, f1, f2)
            else:
                d_row = _point_interval_gap(pr, f1, f2)
                d_col = pc - f0
            block = euclidean_sq(d_row, d_col).min(axis=1)
            np.minimum(out[start : start + step], block, out=out[start : start + step])
    return out
