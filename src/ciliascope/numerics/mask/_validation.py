"""The boolean-mask argument check shared by the mask and nucleus numerics."""

from __future__ import annotations

import numpy as np


def bool_mask(mask, name: str = "mask") -> np.ndarray:
    """Return ``mask`` as a 2-D boolean array, refusing any other dtype or rank.

    A label image or an intensity image passed where a boolean mask is
    expected would otherwise be read as "nonzero is foreground", silently
    merging every label into one object. A wrong dtype raises ``TypeError``,
    a wrong number of dimensions ``ValueError``.
    """
    array = np.asarray(mask)
    if array.dtype != np.bool_:
        raise TypeError(f"{name} must be a boolean array, got dtype {array.dtype}")
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {array.shape}")
    return array
