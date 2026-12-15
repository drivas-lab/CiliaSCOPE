"""Content digests of image planes, independent of how the array sits in memory.

A trained model's lineage names the images it saw by their pixels, so that a
held-out image can later be checked against a base model's training images.
Package fingerprints cannot serve: they change whenever an image is
re-annotated. A digest per channel plane survives a package that orders its
channels differently or carries extra ones.

A plane's digest covers its dtype (with byte order), its shape and its pixel
values in row-major order, under a version prefix. The same pixels give the
same digest whether they were read from a package, a frozen release or an
export; any change to a value, the dtype or the shape gives a different one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

_PREFIX = b"ciliascope-plane-v1\x00"


def plane_sha256(plane: np.ndarray) -> str:
    """Return the SHA-256 hex digest of a 2-D plane over prefix ``ciliascope-plane-v1``,
    ``dtype.str``, ``x``-joined shape, and C-order bytes.

    Raises ``ValueError`` if ``plane`` is not 2-D.
    """

    array = np.asarray(plane)
    if array.ndim != 2:
        raise ValueError(f"a plane is two-dimensional, got shape {array.shape}")
    shape = "x".join(str(size) for size in array.shape).encode("ascii")
    digest = hashlib.sha256(_PREFIX)
    digest.update(array.dtype.str.encode("ascii") + b"\x00" + shape + b"\x00")
    digest.update(np.ascontiguousarray(array).tobytes(order="C"))
    return digest.hexdigest()


def selected_plane_sha256s(image: np.ndarray, plane_indices: Sequence[int]) -> tuple[str, ...]:
    """Return ``plane_sha256`` digests for ``plane_indices`` of a ``(channel, y, x)``
    stack in requested order.

    Raises ``ValueError`` if ``image`` is not 3-D or any index is out of range.
    """

    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"image must be a (channel, y, x) stack, got shape {array.shape}")
    for index in plane_indices:
        if not 0 <= int(index) < array.shape[0]:
            raise ValueError(f"image has {array.shape[0]} planes; plane {index} does not exist")
    return tuple(plane_sha256(array[int(index)]) for index in plane_indices)


__all__ = ["plane_sha256", "selected_plane_sha256s"]
