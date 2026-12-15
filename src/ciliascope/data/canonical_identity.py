"""Canonical, dtype-independent content digests for decoded numeric arrays and stacks.

Values are hashed through an exact little-endian ``float64`` representation so
identical pixel values stored in different numeric dtypes (for example
``uint16`` and ``float32``) produce the same digest, while any changed pixel,
shape, or channel order produces a different digest.

The versioned digest prefixes read ``ciliaml-canonical-...``; they are part
of every digest, so package image keys equal the digests recorded for the
corpus only while the prefixes stay byte for byte as they are.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from ciliascope.contracts.validators import require_sha256

_SUPPORTED_NUMERIC_KINDS = frozenset({"b", "i", "u", "f"})


def _supported_array(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.dtype.kind not in _SUPPORTED_NUMERIC_KINDS:
        raise ValueError(f"unsupported decoded numerical dtype: {values.dtype}")
    return values


def _hash_array_payload(prefix: bytes, array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(prefix)
    digest.update(str(array.ndim).encode("ascii"))
    digest.update(b":")
    for dimension in array.shape:
        digest.update(str(dimension).encode("ascii"))
        digest.update(b",")
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _hash_digest_sequence(prefix: bytes, digests: Sequence[str]) -> str:
    if not digests:
        raise ValueError("decoded stack identity requires at least one channel")
    result = hashlib.sha256()
    result.update(prefix)
    result.update(str(len(digests)).encode("ascii"))
    result.update(b"\0")
    for index, digest in enumerate(digests):
        require_sha256(digest, f"channel digest {index}")
        result.update(digest.encode("ascii"))
        result.update(b"\n")
    return result.hexdigest()


def canonical_value_array_sha256(array: np.ndarray) -> str:
    """Return a dtype-independent SHA-256 hex digest for a boolean, integer, or float
    array.

    Hashes prefix ``ciliaml-canonical-value-array-v1``, rank, shape, and C-order
    little-endian ``float64`` values with ``-0.0`` normalized to ``0.0``. Raises
    ``ValueError`` for unsupported dtypes, non-finite values, or values not exactly
    representable in ``float64``.
    """

    values = _supported_array(array)
    canonical = values.astype(np.float64)
    if not bool(np.all(np.isfinite(canonical))):
        raise ValueError("canonical decoded values must be finite")
    if values.dtype.kind in {"i", "u"}:
        if not np.array_equal(canonical.astype(values.dtype), values):
            raise ValueError("integer values cannot enter the canonical representation exactly")
    elif values.dtype.kind == "f":
        if not np.array_equal(canonical.astype(values.dtype), values, equal_nan=True):
            raise ValueError("floating values cannot enter the canonical representation exactly")
    canonical[canonical == 0.0] = 0.0
    normalized = np.ascontiguousarray(canonical.astype("<f8", copy=False))
    return _hash_array_payload(b"ciliaml-canonical-value-array-v1\0", normalized)


def canonical_decoded_stack_sha256(channels: Sequence[np.ndarray]) -> str:
    """Hash an ordered sequence of decoded channels by their canonical value digests.

    Hashes prefix ``ciliaml-canonical-decoded-stack-v1``, channel count, and each
    channel's ``canonical_value_array_sha256`` in order. Raises ``ValueError`` if
    ``channels`` is empty or any channel fails value hashing.
    """

    return _hash_digest_sequence(
        b"ciliaml-canonical-decoded-stack-v1\0",
        tuple(canonical_value_array_sha256(channel) for channel in channels),
    )


__all__ = [
    "canonical_decoded_stack_sha256",
    "canonical_value_array_sha256",
]
