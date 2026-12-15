"""Polyline centerline rasterization.

Converts an ``(N, 2)`` ``(row, col)`` polyline in pixel coordinates into the
integer pixels its centerline passes through, the one definition the
split-line input conversion uses.
"""

from __future__ import annotations

import numpy as np


def rasterize_polyline_centerline(
    points_yx: np.ndarray,
    *,
    thicken: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Rasterize ``(N, 2)`` ``(row, col)`` pixel vertices into sorted integer ``(row,
    col)`` centerline pixels. Rounds vertices with ``numpy.rint`` (half to even) and
    joins consecutive vertices by Bresenham lines (``skimage.draw.line``). With
    ``thicken=True``, adds the 4-connected neighbors of each pixel. Coordinates are
    unclipped.
    """

    from skimage.draw import line as draw_line

    rounded = np.rint(np.asarray(points_yx)).astype(np.int64).reshape(-1, 2)
    centerline: set[tuple[int, int]] = set()
    for start, stop in zip(rounded[:-1], rounded[1:]):
        rr, cc = draw_line(int(start[0]), int(start[1]), int(stop[0]), int(stop[1]))
        centerline.update((int(r), int(c)) for r, c in zip(rr, cc))
    if not thicken:
        return tuple(sorted(centerline))
    pixels: set[tuple[int, int]] = set()
    for row, col in centerline:
        pixels.update(
            (
                (row - 1, col),
                (row, col - 1),
                (row, col),
                (row, col + 1),
                (row + 1, col),
            )
        )
    return tuple(sorted(pixels))
