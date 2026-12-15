"""Distance along a ray from inside a binary mask to where it leaves the mask.

A cilium mask is a set of pixels and has no boundary finer than its pixels'
edges, so the boundary used here is the pixel-edge one: mask pixel
``(i, j)`` covers the closed unit square of side one pixel centred on
``(i, j)``, and a ray leaves the mask where it first enters the interior of a
square that is not in the mask, or leaves the frame. Under this rule a
straight run of ``n`` mask pixels is exactly ``n`` pixels long, the same
pixel set the mask's area counts. A sub-pixel boundary, such as the
half-level contour of an interpolated mask, would add an interpolation the
binary mask does not carry and would cut its corners.

Where the ray passes exactly through a corner it continues if the pixel
diagonally beyond is in the mask, which is how an 8-connected mask is
connected; the two pixels beside the corner are not consulted.

A point on an edge belongs to the squares on both sides of it. A start on an
edge is therefore taken to be in the square the ray heads into, since that
is the square whose interior it enters first. A ray that runs exactly along
an edge enters neither square's interior; it stays in the mask while either
square beside it is in the mask, and leaves where both are outside.

The crossing is found exactly, not by sampling: the ray is followed from
square to square, each step taken to whichever row edge or column edge it
meets first, until it enters a square outside the mask.
"""

from __future__ import annotations

import math

import numpy as np

# How far a direction's length may stray from one before it is refused as not
# a unit vector: a few ulps of the normalisation that produced it.
_UNIT_TOLERANCE = 1.0e-9


def ray_exit_distance_px(start_rc, direction_rc, mask: np.ndarray) -> float:
    """Distance in pixels from ``start_rc`` along ``direction_rc`` to where it leaves ``mask``.

    Parameters
    ----------
    start_rc
        ``(row, col)`` start point in pixel coordinates.
    direction_rc
        Unit ``(row, col)`` direction; its length may differ from one by at
        most 1e-9.
    mask : numpy.ndarray
        2-D mask, read as boolean.

    Returns
    -------
    float
        Exit distance in pixels under the pixel-edge boundary rule of this
        module; ``0.0`` when the square the ray starts in is not a mask pixel
        (the start is already at or beyond the boundary). A start on an edge
        starts in the square the ray heads into.

    Raises
    ------
    ValueError
        On a non-finite start, a direction that is not a finite unit vector,
        or a mask that is not 2-D.
    """

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError(f"mask must be 2-D (row, col), got shape {binary.shape}")
    start_row, start_col = (float(value) for value in start_rc)
    if not (math.isfinite(start_row) and math.isfinite(start_col)):
        raise ValueError(f"start must be finite, got {(start_row, start_col)}")
    d_row, d_col = (float(value) for value in direction_rc)
    if not (math.isfinite(d_row) and math.isfinite(d_col)):
        raise ValueError(f"direction must be finite, got {(d_row, d_col)}")
    if abs(math.hypot(d_row, d_col) - 1.0) > _UNIT_TOLERANCE:
        raise ValueError(f"direction must be a unit vector, got {(d_row, d_col)}")

    rows = _start_indices(start_row, d_row)
    cols = _start_indices(start_col, d_col)
    if len(rows) == 2 or len(cols) == 2:
        return _exit_along_an_edge(binary, start_row, start_col, d_row, d_col, rows, cols)
    row, col = rows[0], cols[0]
    if not _in_mask(binary, row, col):
        return 0.0

    step_row = 1 if d_row > 0.0 else -1
    step_col = 1 if d_col > 0.0 else -1
    # Distance along the ray to the next row edge and column edge, and the
    # distance between successive edges of each kind.
    if d_row != 0.0:
        next_row_edge = (row + 0.5 * step_row - start_row) / d_row
        row_spacing = abs(1.0 / d_row)
    else:
        next_row_edge = math.inf
        row_spacing = math.inf
    if d_col != 0.0:
        next_col_edge = (col + 0.5 * step_col - start_col) / d_col
        col_spacing = abs(1.0 / d_col)
    else:
        next_col_edge = math.inf
        col_spacing = math.inf

    while True:
        if next_row_edge < next_col_edge:
            crossing = next_row_edge
            row += step_row
            next_row_edge += row_spacing
        elif next_col_edge < next_row_edge:
            crossing = next_col_edge
            col += step_col
            next_col_edge += col_spacing
        else:
            # Exactly through a corner: into the diagonal pixel.
            crossing = next_row_edge
            row += step_row
            col += step_col
            next_row_edge += row_spacing
            next_col_edge += col_spacing
        if not _in_mask(binary, row, col):
            return float(crossing)


def _in_mask(binary: np.ndarray, row: int, col: int) -> bool:
    height, width = binary.shape
    return 0 <= row < height and 0 <= col < width and bool(binary[row, col])


def _start_indices(coordinate: float, direction: float) -> tuple[int, ...]:
    """The pixel index, along one axis, of the square the ray starts in.

    Off an edge this is the pixel whose square holds the coordinate. On the
    edge between pixels ``k - 1`` and ``k`` it is the one the ray moves
    toward, and both when the ray does not move along this axis.
    """

    high = math.floor(coordinate + 0.5)
    if coordinate + 0.5 != high:
        return (high,)
    if direction > 0.0:
        return (high,)
    if direction < 0.0:
        return (high - 1,)
    return (high - 1, high)


def _exit_along_an_edge(binary, start_row, start_col, d_row, d_col, rows, cols) -> float:
    """Exit distance of an axis-parallel ray running exactly along a pixel edge.

    The two pixel lines beside the edge are scanned together: the ray is in
    the mask at a step while either square beside it there is in the mask.
    """

    runs_along_rows = len(rows) == 2
    beside = rows if runs_along_rows else cols
    along = cols[0] if runs_along_rows else rows[0]
    start_along = start_col if runs_along_rows else start_row
    d_along = d_col if runs_along_rows else d_row

    def in_mask(index: int) -> bool:
        if runs_along_rows:
            return any(_in_mask(binary, row, index) for row in beside)
        return any(_in_mask(binary, index, col) for col in beside)

    if not in_mask(along):
        return 0.0
    step = 1 if d_along > 0.0 else -1
    crossing = (along + 0.5 * step - start_along) / d_along
    spacing = abs(1.0 / d_along)
    while True:
        along += step
        if not in_mask(along):
            return float(crossing)
        crossing += spacing
