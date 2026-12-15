"""Unsigned integer storage for label images.

A label image only ever holds non-negative ids. Two storage decisions live
here so their consumers cannot drift apart: the narrowest unsigned dtype that
covers the largest id (the memory-minimal in-memory choice), and the
enforcement that a finished mask fits the uint16 contract shared by the
sample-package writers and the in-process predictors.
"""

from __future__ import annotations

import numpy as np


def smallest_unsigned_label_dtype(
    max_label: int, *, fallback_dtype: np.dtype | None = None
) -> np.dtype:
    """Return the narrowest unsigned dtype that can hold ``max_label``.

    Parameters
    ----------
    max_label : int
        The largest label id present, not a count.
    fallback_dtype : numpy.dtype or None
        A dtype the caller already holds. When it is an integer dtype whose
        range covers ``max_label``, it is returned unchanged so the caller's
        label array is not widened unnecessarily.

    Returns
    -------
    numpy.dtype
        ``fallback_dtype`` as above, otherwise the smallest of ``uint16``,
        ``uint32``, ``uint64`` that holds ``max_label``.
    """

    if fallback_dtype is not None:
        fallback = np.dtype(fallback_dtype)
        if np.issubdtype(fallback, np.integer):
            info = np.iinfo(fallback)
            if 0 <= int(max_label) <= int(info.max):
                return fallback
    if int(max_label) <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if int(max_label) <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    return np.dtype(np.uint64)


def ensure_uint16_label_range(
    labels: np.ndarray,
    *,
    source: str,
    require_integer_dtype: bool = False,
    reject_negative: bool = False,
) -> np.ndarray:
    """Cast a label image to ``uint16``, raising if any id is out of range.

    Parameters
    ----------
    labels : numpy.ndarray
        Label image.
    source : str
        Name of the producer, used in the error message.
    require_integer_dtype : bool
        Also reject a non-integer input dtype.
    reject_negative : bool
        Also reject a negative label. Writers that persist to a ``uint16``
        OME-TIFF set both flags, since a float or negative array there is a
        producer bug; the in-process predictors leave both ``False`` because
        they already emit small non-negative integer masks.

    Returns
    -------
    numpy.ndarray
        The labels as ``uint16``; the input itself, without a copy, when the
        dtype already matches.

    Raises
    ------
    ValueError
        Naming ``source``, when the largest label does not fit ``uint16`` or
        a flag's condition is violated.
    """

    arr = np.asarray(labels)
    if require_integer_dtype and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{source} labels must be integer values within the uint16 range; "
            f"got {arr.dtype}"
        )
    if arr.size:
        max_label = int(arr.max())
        min_label = int(arr.min())
        if max_label > np.iinfo(np.uint16).max or (reject_negative and min_label < 0):
            raise ValueError(
                f"{source} produced labels outside the uint16 range: "
                f"min={min_label}, max={max_label}"
            )
    return arr.astype(np.uint16, copy=False)
