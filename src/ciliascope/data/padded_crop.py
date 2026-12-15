"""A box read from a plane, zero where the box runs past the plane's edges."""

from __future__ import annotations

import numpy as np


def crop_plane_padded(array, rows: tuple[int, int], cols: tuple[int, int], dtype) -> np.ndarray:
    """``array[..., rows, cols]``, zero where the box runs past the plane.

    Parameters
    ----------
    array
        NumPy or lazily read Zarr array; the last two axes are the plane, and
        leading axes are carried through.
    rows, cols : tuple of int
        Half-open ranges that may extend past the array on any side; only
        the in-plane part is read from ``array``.
    dtype
        Output dtype.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(*leading, rows[1] - rows[0], cols[1] - cols[0])``.
    """
    height, width = (int(v) for v in array.shape[-2:])
    (y0, y1), (x0, x1) = rows, cols
    out = np.zeros((*array.shape[:-2], y1 - y0, x1 - x0), dtype=dtype)
    ry0, ry1 = max(y0, 0), min(y1, height)
    rx0, rx1 = max(x0, 0), min(x1, width)
    if ry0 < ry1 and rx0 < rx1:
        out[..., ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = np.asarray(
            array[..., ry0:ry1, rx0:rx1]
        )
    return out
