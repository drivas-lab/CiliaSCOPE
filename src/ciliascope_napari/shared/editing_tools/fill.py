"""Click-to-fill tool for edit sessions.

Fill is intentionally conservative: it fills closed holes inside the
active label only. It does not flood arbitrary connected background,
because sparse microscopy masks make full-field background one giant
connected component. The hole geometry is computed by
:mod:`ciliascope.instance_edit.fill`; these functions write the result
into a napari Labels layer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ciliascope.instance_edit.fill import (
    enclosed_holes_at_point,
    fill_label_interior_holes,
)


def fill_all_interior_holes(*, layer: Any, fill_label: int) -> int:
    """Fill every closed hole inside ``fill_label`` in ``layer``.

    Only the selected label forms the boundary. Other labels and open
    background remain unchanged.

    Returns the number of pixels filled.
    """
    holes = fill_label_interior_holes(np.asarray(layer.data), fill_label=fill_label)
    if not np.any(holes):
        return 0

    count = int(np.count_nonzero(holes))
    layer.data[holes] = fill_label
    return count


def fill_at_point(
    *,
    layer: Any,
    row: int,
    col: int,
    fill_label: int,
    guard_bbox: tuple[slice, slice] | None = None,
) -> int:
    """Fill the closed holes of ``fill_label`` enclosing the clicked pixel.

    See :func:`ciliascope.instance_edit.fill.enclosed_holes_at_point` for
    which clicks qualify; a click that does not is a no-op.

    Returns the number of pixels filled.
    """
    found = enclosed_holes_at_point(
        np.asarray(layer.data),
        row=row,
        col=col,
        fill_label=fill_label,
        guard_bbox=guard_bbox,
    )
    if found is None:
        return 0
    (r_slice, c_slice), holes = found
    count = int(np.count_nonzero(holes))
    layer.data[r_slice, c_slice][holes] = fill_label
    return count
