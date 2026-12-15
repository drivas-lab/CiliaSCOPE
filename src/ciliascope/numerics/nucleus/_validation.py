"""Lossless conversion of nucleus label images and integer parameters."""

import operator

import numpy as np


def integer_argument(value, name: str, minimum: int, maximum: int) -> int:
    """Require an integer, excluding booleans, in the inclusive storage range."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a boolean")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error
    if not minimum <= integer <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return integer


def int64_label_image(mask, name: str = "mask") -> np.ndarray:
    """Convert an integer label image only when every value fits in int64."""
    array = np.asarray(mask)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must be an integer label image, got dtype {array.dtype}")
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {array.shape}")
    if array.size and np.issubdtype(array.dtype, np.unsignedinteger):
        if operator.index(array.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} labels must be representable as int64")
    return array.astype(np.int64, copy=False)
