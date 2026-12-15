"""Create new instance footprints by polygon-outline fill.

This helper serves the annotator workflow where a missed instance
needs to be added without painting every interior pixel. The function
is pure: it takes the current mask plus parameters and returns a new
array. The caller chooses ``instance_id`` and is responsible for
picking a fresh id past the current maximum.

It rejects overlap with existing non-zero pixels so a misplaced click
cannot silently destroy neighbouring structure. Pixels that fall
outside the mask bounds are clipped; if the trimmed footprint is empty
the call is rejected rather than producing a no-op.
"""

from __future__ import annotations

import numpy as np

from ciliascope.data.labels import foreground_labels, label_ids
from ciliascope.numerics.mask.morphology import binary_fill_holes


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    """Return ``mask`` with every interior hole filled.

    A hole is a background region not connected to the array border
    under 4-connectivity; border-connected background is left open.
    Delegates to the one ``binary_fill_holes`` in the numerics layer so
    the operation is not re-derived at each call site. The result is a
    boolean array; the input is not mutated.
    """

    arr = np.asarray(mask, dtype=bool)
    return binary_fill_holes(arr)


def fill_label_interior_holes(
    mask: np.ndarray,
    *,
    fill_label: int,
) -> np.ndarray:
    """Return the boolean map of zero-valued pixels enclosed by ``fill_label``.

    The selected label forms the only boundary: the returned mask is
    ``True`` exactly where a background (``0``) pixel is enclosed by the
    ``fill_label`` footprint and would be filled. Other non-zero labels
    are never part of the result, so a fill cannot overwrite a
    neighbouring instance. Returns an all-``False`` array when the label
    is absent. The input is not mutated.
    """

    data = np.asarray(mask)
    selected = data == int(fill_label)
    if not np.any(selected):
        return np.zeros(selected.shape, dtype=bool)
    return fill_binary_holes(selected) & (data == 0)



def fill_all_interior_holes_in_array(
    mask: np.ndarray,
    *,
    fill_label: int,
) -> tuple[np.ndarray, int]:
    """Return a copy of ``mask`` with every closed hole inside ``fill_label`` filled.

    Only the selected label forms the boundary; other labels and open
    background are unchanged. Also returns the number of pixels filled.
    """

    updated = np.asarray(mask).copy()
    holes = fill_label_interior_holes(updated, fill_label=fill_label)
    if not np.any(holes):
        return updated, 0
    updated[holes] = fill_label
    return updated, int(np.count_nonzero(holes))


def enclosed_holes_at_point(
    mask: np.ndarray,
    *,
    row: int,
    col: int,
    fill_label: int,
    guard_bbox: tuple[slice, slice] | None = None,
) -> tuple[tuple[slice, slice], np.ndarray] | None:
    """Return the holes a click inside ``fill_label`` would fill.

    The click must land on a zero-valued pixel that binary hole filling
    of the selected instance encloses; otherwise ``None`` is returned so
    open background is never flooded. Once the click is validated, every
    zero-valued pixel the selected instance encloses is part of the
    result, including pixels a rough brush divider severed into separate
    connected components. Pixels carrying any other non-zero label are
    never included. ``guard_bbox`` restricts the search to that region.

    Returns ``(region, holes)``: the row and column slices of the region
    searched and the boolean hole map within it.
    """

    data = np.asarray(mask)
    h, w = data.shape
    if row < 0 or row >= h or col < 0 or col >= w:
        return None

    if guard_bbox is not None:
        r_slice, c_slice = guard_bbox
        region = data[r_slice, c_slice]
        local_row = row - r_slice.start
        local_col = col - c_slice.start
        if local_row < 0 or local_row >= region.shape[0]:
            return None
        if local_col < 0 or local_col >= region.shape[1]:
            return None
    else:
        region = data
        local_row = row
        local_col = col
        r_slice = slice(0, h)
        c_slice = slice(0, w)

    if region[local_row, local_col] != 0:
        return None

    selected = region == int(fill_label)
    if not np.any(selected):
        return None

    # ``fill_binary_holes(selected) & (region == 0)`` gives every
    # zero-valued pixel enclosed by the selected instance. The click
    # check uses the same map so a click on open background or inside a
    # hole that crosses another label still fails.
    holes = fill_binary_holes(selected) & (region == 0)
    if not holes[local_row, local_col]:
        return None
    return (r_slice, c_slice), holes

def polygon_fill_instance(
    mask: np.ndarray,
    *,
    polygon: np.ndarray,
    instance_id: int,
) -> np.ndarray:
    """Fill the interior of the closed polygon described by ``polygon``.

    ``polygon`` is an ``(N, 2)`` array of ``(row, col)`` pairs in pixel
    coordinates with ``N >= 3``. The polygon is treated as closed; the
    last vertex is implicitly connected to the first. The interior is
    rasterized via ``skimage.draw.polygon``, which clips at the mask
    bounds and returns the inclusive interior of the polygon. The input
    array is not mutated.
    """

    from skimage.draw import polygon as skimage_polygon

    instance_id = _validated_new_instance_id(mask, instance_id=instance_id)
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if polygon.shape[0] < 3:
        raise ValueError(
            f"polygon needs at least three vertices, got {polygon.shape[0]}"
        )
    if not np.all(np.isfinite(polygon)):
        raise ValueError("polygon vertices must be finite")

    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape!r}")
    height, width = arr.shape
    rows, cols = skimage_polygon(
        polygon[:, 0], polygon[:, 1], shape=(height, width)
    )
    if rows.size == 0:
        raise ValueError(
            f"polygon interior is empty inside the mask of shape "
            f"{tuple(arr.shape)!r}"
        )

    footprint = np.zeros(arr.shape, dtype=bool)
    footprint[rows, cols] = True
    # Refuse a polygon drawn over an existing instance. The closed-contour
    # annotation flow rasterizes onto a blank canvas and never reaches here;
    # this guards direct callers that pass a populated mask.
    overlap = (arr != 0) & footprint
    if overlap.any():
        clashing = list(label_ids(arr[overlap]))
        raise ValueError(
            f"polygon would overlap existing instance ids {clashing}; "
            "clear them or draw the outline away from existing labels"
        )

    result = arr.copy()
    result[footprint] = instance_id
    return result


def _validated_new_instance_id(
    mask: np.ndarray,
    *,
    instance_id: int,
) -> int:
    new_id = int(instance_id)
    if new_id <= 0:
        raise ValueError(
            f"instance_id must be a positive integer, got {instance_id!r}"
        )
    present = foreground_labels(np.asarray(mask))
    if new_id in present:
        max_present = max(present) if present else 0
        raise ValueError(
            f"instance_id {new_id} already exists in the mask; pass a "
            f"fresh id past max = {max_present}"
        )
    return new_id
