"""Dihedral transforms of 2D arrays and pixel coordinates.

Training augmentation that moves instance label maps is limited to the axis-aligned
flips and quarter turns of the square: they permute pixels without resampling, so a
label map stays a valid integer map and targets re-derived from it stay exact.

Convention: arrays are indexed ``(row, col)``; ``rot90`` is ``np.rot90(k=1)``, a
counter-clockwise quarter turn in display orientation, and ``rot270`` is a clockwise
one. Array transforms and point transforms share this convention, so a pixel and a
sub-pixel coordinate that start together end together. The nnU-Net auxiliary-head
dataloader transforms images with its own implementation of the same convention;
changing a transform here would silently misalign its images from their targets.
"""

from __future__ import annotations

import numpy as np

DIHEDRAL_TRANSFORMS: tuple[str, ...] = (
    "identity",
    "hflip",
    "vflip",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "antitranspose",
)

_INVERSE_TRANSFORMS: dict[str, str] = {
    "identity": "identity",
    "hflip": "hflip",
    "vflip": "vflip",
    "rot90": "rot270",
    "rot180": "rot180",
    "rot270": "rot90",
    "transpose": "transpose",
    "antitranspose": "antitranspose",
}


def _unknown_transform(transform: str) -> ValueError:
    return ValueError(f"unknown transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}")


def inverse_dihedral_transform(transform: str) -> str:
    """Return the dihedral transform in D4 that undoes ``transform``.

    Parameters
    ----------
    transform : str
        One of :data:`DIHEDRAL_TRANSFORMS`.

    Returns
    -------
    str
        ``rot90`` and ``rot270`` invert each other; every other transform is
        its own inverse.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    inverse = _INVERSE_TRANSFORMS.get(transform)
    if inverse is None:
        raise _unknown_transform(transform)
    return inverse


def apply_dihedral_2d(array: np.ndarray, transform: str) -> np.ndarray:
    """Apply a dihedral transform to an ``(H, W)`` array, returning a C-contiguous array.

    Parameters
    ----------
    array : np.ndarray
        Array whose first two axes are ``(row, col)``.
    transform : str
        One of :data:`DIHEDRAL_TRANSFORMS`: ``hflip`` reverses columns,
        ``vflip`` rows, ``rot90``/``rot180``/``rot270`` are ``np.rot90`` with
        ``k = 1, 2, 3`` over axes ``(0, 1)``, ``transpose`` swaps rows and
        columns, and ``antitranspose`` is ``transpose`` followed by reversing
        both axes.

    Returns
    -------
    np.ndarray
        The transformed array, C-contiguous; ``(W, H)`` for the transforms
        that swap axes.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    if transform == "identity":
        result = array
    elif transform == "hflip":
        result = np.flip(array, axis=1)
    elif transform == "vflip":
        result = np.flip(array, axis=0)
    elif transform == "rot90":
        result = np.rot90(array, k=1, axes=(0, 1))
    elif transform == "rot180":
        result = np.rot90(array, k=2, axes=(0, 1))
    elif transform == "rot270":
        result = np.rot90(array, k=3, axes=(0, 1))
    elif transform == "transpose":
        result = np.swapaxes(array, 0, 1)
    elif transform == "antitranspose":
        result = np.flip(np.swapaxes(array, 0, 1), axis=(0, 1))
    else:
        raise _unknown_transform(transform)
    return np.ascontiguousarray(result)


def transform_point(
    row: float, col: float, transform: str, height: int, width: int
) -> tuple[float, float]:
    """Map a ``(row, col)`` point through a dihedral transform.

    Parameters
    ----------
    row, col : float
        Point in the untransformed frame, in pixels; sub-pixel values are
        allowed.
    transform : str
        One of :data:`DIHEDRAL_TRANSFORMS`.
    height, width : int
        Array dimensions before the transform.

    Returns
    -------
    tuple[float, float]
        ``(row, col)`` in the transformed frame. An integer point lands on
        the pixel :func:`apply_dihedral_2d` moves the source pixel to; the
        mapping for each transform is in the inline comments.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    if transform == "identity":
        return row, col
    if transform == "hflip":  # c -> W-1-c
        return row, (width - 1) - col
    if transform == "vflip":  # r -> H-1-r
        return (height - 1) - row, col
    if transform == "rot90":  # np.rot90 k=1: (r, c) -> (W-1-c, r)
        return (width - 1) - col, row
    if transform == "rot180":  # (r, c) -> (H-1-r, W-1-c)
        return (height - 1) - row, (width - 1) - col
    if transform == "rot270":  # np.rot90 k=3: (r, c) -> (c, H-1-r)
        return col, (height - 1) - row
    if transform == "transpose":  # (r, c) -> (c, r)
        return col, row
    if transform == "antitranspose":  # (r, c) -> (W-1-c, H-1-r)
        return (width - 1) - col, (height - 1) - row
    raise _unknown_transform(transform)
