"""Rasterization of constant-width cilium polyline tubes into a binary mask.

The pixel-centre convention is the one stored cilium polylines use: a mask
pixel ``(row, col)`` is foreground exactly when its integer pixel centre lies
within ``width_px / 2`` of at least one polyline segment. The boundary is
inclusive, segment endcaps are round, and geometry outside the image is
clipped by testing only in-bounds pixel centres.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.mask.connected_components import _nonnegative_integer


def _clip_floor(value: float, length: int) -> int:
    return int(min(max(math.floor(value), 0.0), float(length - 1)))


def _clip_ceil(value: float, length: int) -> int:
    return int(min(max(math.ceil(value), 0.0), float(length - 1)))


def _rasterize_segment(rendered, s_row, s_col, e_row, e_col, radius, radius_sq) -> None:
    """Mark every in-bounds pixel centre within ``radius`` of one segment.

    Evaluates the clipped bounding box of the segment widened by the radius,
    with the same clamped point-to-segment squared distance as
    :func:`ciliascope.numerics.geometry.point_to_segment_sq`, elementwise.
    """
    height, width = rendered.shape
    row_min = _clip_floor(min(s_row, e_row) - radius, height)
    row_max = _clip_ceil(max(s_row, e_row) + radius, height)
    col_min = _clip_floor(min(s_col, e_col) - radius, width)
    col_max = _clip_ceil(max(s_col, e_col) + radius, width)
    if row_min > row_max or col_min > col_max:
        return
    p_row = np.arange(row_min, row_max + 1, dtype=np.float64)[:, None]
    p_col = np.arange(col_min, col_max + 1, dtype=np.float64)[None, :]
    d_row = e_row - s_row
    d_col = e_col - s_col
    len_sq = d_row * d_row + d_col * d_col
    if not math.isfinite(len_sq):
        raise ValueError("segment squared length must remain finite")
    if len_sq == 0.0:
        a = p_row - s_row
        b = p_col - s_col
    else:
        t = np.clip(((p_row - s_row) * d_row + (p_col - s_col) * d_col) / len_sq, 0.0, 1.0)
        a = p_row - (s_row + t * d_row)
        b = p_col - (s_col + t * d_col)
    distance_sq = a * a + b * b
    if not np.all(np.isfinite(distance_sq)):
        raise ValueError("points squared distance to a pixel must remain finite")
    rendered[row_min : row_max + 1, col_min : col_max + 1] |= distance_sq <= radius_sq


def rasterize_polyline_tubes(mask_shape, polylines) -> np.ndarray:
    """Rasterize stored cilium polyline tubes using integer pixel centres.

    Parameters
    ----------
    mask_shape
        ``(height, width)`` tuple of non-negative integers.
    polylines
        Iterable of ``(points, width_px)`` tuples: ``points`` an ``(N, 2)``
        float64 array of ``(row, col)`` vertices, ``width_px`` the full tube
        diameter in pixels.

    Returns
    -------
    numpy.ndarray
        ``(height, width)`` boolean mask, ``True`` where the integer
        ``(row, col)`` pixel centre lies within ``width_px / 2`` of any
        segment, with an inclusive boundary and round endcaps; tubes are
        unioned.

    Raises
    ------
    TypeError
        If ``mask_shape`` is not a 2-tuple of integers, an item is not a
        2-tuple, or ``points`` is not a 2-D float64 array.
    ValueError
        On a zero dimension, a width that is not positive and finite, points
        without two columns, fewer than two points, a non-finite point, or a
        squared length or distance that overflows. Widths are checked for
        every polyline before the shape and the points.
    """
    if not isinstance(mask_shape, tuple) or len(mask_shape) != 2:
        raise TypeError("mask_shape must be a tuple (height, width)")
    height, width = (_nonnegative_integer(v, "mask_shape dimension") for v in mask_shape)
    if height < 0 or width < 0:
        raise ValueError(
            f"mask_shape dimensions must be non-negative, got ({height}, {width})"
        )

    owned = []
    for polyline_index, item in enumerate(polylines):
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("polyline item must be a (points, width_px) tuple")
        points, width_px = item
        if not isinstance(points, np.ndarray) or points.dtype != np.float64 or points.ndim != 2:
            raise TypeError("points must be a float64 numpy.ndarray with ndim 2")
        width_px = float(width_px)
        if not (math.isfinite(width_px) and width_px > 0.0):
            raise ValueError(
                f"polyline {polyline_index} width_px must be positive and finite, got {float_text(width_px)}"
            )
        owned.append((points, width_px))

    if height == 0 or width == 0:
        raise ValueError(f"mask_shape dimensions must be positive, got ({height}, {width})")

    rendered = np.zeros((height, width), dtype=bool)
    for polyline_index, (points, width_px) in enumerate(owned):
        if points.shape[1] != 2:
            raise ValueError(
                f"polyline {polyline_index} points must have shape (N, 2), "
                f"got {points.shape[1]} columns"
            )
        if points.shape[0] < 2:
            raise ValueError(
                f"polyline {polyline_index} needs at least two points, got {points.shape[0]}"
            )
        bad = ~np.isfinite(points).all(axis=1)
        if bad.any():
            raise ValueError(
                f"polyline {polyline_index} point {int(np.argmax(bad))} has non-finite coordinates"
            )
        radius = width_px / 2.0
        radius_sq = radius * radius
        if not math.isfinite(radius_sq):
            raise ValueError(f"polyline {polyline_index} width_px squared radius must remain finite")
        pts = points.tolist()
        for i in range(len(pts) - 1):
            _rasterize_segment(
                rendered, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], radius, radius_sq
            )
    return rendered
