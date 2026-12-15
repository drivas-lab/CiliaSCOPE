"""Connected-component labelling of a boolean mask.

Foreground pixels (``True``) connected under the chosen neighbourhood receive
a common positive label; background pixels (``False``) are labelled ``0``.
Connectivity ``4`` is the 4-neighbour cross
(``scipy.ndimage.generate_binary_structure(2, 1)``) and connectivity ``8`` the
full 3x3 neighbourhood (``generate_binary_structure(2, 2)``). Neighbours
outside the array are background, so there is no wraparound.

Notes
-----
Final labels are numbered ``1..count`` in the raster order in which each
component is first reached, so the output is deterministic. The labelling is
``scipy.ndimage.label`` with the matching structuring element: its two-pass
equivalence resolution numbers components by their smallest provisional
label, which is the one assigned at the component's first pixel in raster
order (that pixel has no already-visited neighbour in the component, so it
opens a new provisional label, and every later provisional label is larger).
The label image therefore equals the raster-first-appearance numbering pixel
for pixel; the tests check this against an independent flood fill.
"""

from __future__ import annotations

import operator

import numpy as np
from scipy import ndimage

from ciliascope.numerics.mask._validation import bool_mask

_STRUCTURES = {
    4: ndimage.generate_binary_structure(2, 1),
    8: ndimage.generate_binary_structure(2, 2),
}


def label(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    """Label the components of a 2-D boolean array under 4- or 8-connectivity.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.
    connectivity : int
        Foreground connectivity, 4 or 8.

    Returns
    -------
    labels : numpy.ndarray
        ``int64`` label image: ``0`` background, ``1..count`` in raster order
        of first appearance.
    count : int
        Number of components.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean, or ``connectivity`` is a bool or not an
        integer.
    ValueError
        If ``mask`` is not 2-D or ``connectivity`` is not 4 or 8.
    """
    mask = bool_mask(mask)
    connectivity = _connectivity(connectivity)
    rows, cols = mask.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.int64), 0
    labels, count = ndimage.label(mask, structure=_STRUCTURES[connectivity])
    return labels.astype(np.int64, copy=False), int(count)


def _nonnegative_integer(value, name: str) -> int:
    """Integer pixel counts and indices cannot be booleans or truncated floats."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        integer = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if integer < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return integer


def _connectivity(value) -> int:
    connectivity = _nonnegative_integer(value, "connectivity")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {value}")
    return connectivity
