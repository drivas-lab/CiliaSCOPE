"""Split one instance into multiple along a drawn line.

The annotator draws a thin dividing line through an over-segmented
instance. The line pixels are set to background; the remaining connected
components of the instance footprint are relabeled with fresh ids past the
current maximum when the line produces a real split, keeping every other
instance's id stable.

Off-footprint line pixels emitted by the canvas are ignored, but a line
whose footprint intersection does not leave at least two components is
rejected so a missed line cannot silently relabel an unchanged object.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ciliascope.data.labels import foreground_labels
from ciliascope.errors import InputRefusal
from ciliascope.instance_edit._labels import copy_with_fresh_label_capacity


def line_split_instance(
    mask: np.ndarray,
    *,
    instance_id: int,
    line_pixels: Iterable[tuple[int, int]],
    reserved_ids: Iterable[int] = (),
) -> np.ndarray:
    """Set ``line_pixels`` to background inside the instance, then relabel.

    ``reserved_ids`` are ids the fresh split labels must avoid even when they
    are not present in ``mask``. The integer projection is a lossy view: an
    instance that overlaps another and loses lowest-id-wins is hidden from
    ``mask`` but still owns its id in the per-object dict. Allocating fresh ids
    from ``mask.max()`` alone would reuse such a hidden id and collide with it,
    so the caller passes the object-dict ids here.
    """

    from skimage.morphology import label as connected_label

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape!r}")

    instance_id = int(instance_id)
    if instance_id == 0:
        raise ValueError("cannot split the background label 0")
    present = foreground_labels(mask)
    if instance_id not in present:
        raise ValueError(
            f"instance id {instance_id} not present in the mask; "
            f"present ids: {sorted(present)}"
        )

    line_pixels = [(int(r), int(c)) for (r, c) in line_pixels]
    if not line_pixels:
        raise ValueError(
            "line_split_instance needs a non-empty list of line pixels"
        )

    footprint = (mask == instance_id)
    result = np.asarray(mask).copy()
    for (row, col) in line_pixels:
        if row < 0 or col < 0 or row >= footprint.shape[0] or col >= footprint.shape[1]:
            continue
        if not footprint[row, col]:
            # Line pixels outside the instance are ignored rather than
            # raising; in practice the Shapes layer draws pixels across
            # the whole canvas and only the intersection with the
            # instance matters.
            continue
        result[row, col] = 0

    # Relabel the remaining connected components of the original
    # footprint with fresh ids.
    erased_by_line = (result == 0) & footprint
    keep = footprint & ~erased_by_line
    components = connected_label(keep, connectivity=2)
    component_count = int(components.max())
    if component_count == 0:
        # The two refusals an annotator's line can cause are said to them.
        raise InputRefusal("The drawn line covers the whole object, so no piece of it survives.")
    if component_count == 1:
        raise InputRefusal("The drawn line does not cut the object into separate pieces.")
    reserved_max = max((int(value) for value in reserved_ids), default=0)
    next_id = max(int(mask.max()), reserved_max) + 1
    result = copy_with_fresh_label_capacity(
        result,
        fresh_label_count=component_count,
        reserved_max=reserved_max,
    )
    for relative_label in range(1, component_count + 1):
        region = components == relative_label
        if not region.any():
            continue
        result[region] = next_id
        next_id += 1
    return result
