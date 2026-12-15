"""Content-derived image identity for sample packages, independent of user-chosen
``sample_id`` labels.

Hashes each channel in order through canonical ``float64`` representation so equal
pixel values across dtypes (e.g. ``uint16`` vs ``float32``) yield one key while any
pixel, shape, or channel-order change yields another.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ciliascope.data.canonical_identity import canonical_decoded_stack_sha256
from ciliascope.io.package.file_record import package_file_record
from ciliascope.io.package.reader import load_sample_payload

# How many package keys are kept. Each is a digest and a list of the
# package's files, so this many is a few megabytes; bounded so that a long
# run over many folders does not grow without limit.
_KEYS_KEPT = 4096
_keys: OrderedDict[Path, tuple[tuple, str]] = OrderedDict()
_keys_lock = threading.Lock()


def image_key_of(image: np.ndarray) -> str:
    """Return the canonical decoded-stack SHA-256 of a 3-D ``(C, Y, X)`` image array in
    channel order. Raises ``ValueError`` if ``image`` is not 3-D.
    """

    stack = np.asarray(image)
    if stack.ndim != 3:
        raise ValueError(f"an image key is taken from a C x Y x X stack, got shape {stack.shape}")
    return canonical_decoded_stack_sha256(tuple(stack[index] for index in range(stack.shape[0])))


def package_image_key(package_dir: str | Path) -> str:
    """Return :func:`image_key_of` for ``package_dir``'s verified image, caching up to
    4096 keys (LRU) while
    :func:`~ciliascope.io.package.file_record.package_file_record` stays unchanged.

    Propagates any read or verification error from
    :func:`~ciliascope.io.package.reader.load_sample_payload`.
    """

    path = Path(package_dir)
    resolved = path.resolve()
    before = package_file_record(path)
    if before is not None:
        with _keys_lock:
            kept = _keys.get(resolved)
            if kept is not None and kept[0] == before:
                _keys.move_to_end(resolved)
                return kept[1]
    key = image_key_of(load_sample_payload(path).image)
    if before is not None and package_file_record(path) == before:
        remember_package_image_key(resolved, before, key)
    return key


def remember_package_image_key(package_dir: str | Path, file_record: tuple, key: str) -> None:
    """Cache ``key`` for resolved ``package_dir`` keyed on ``file_record`` (captured
    before the verified image read), evicting the least recently used entry past
    4096.
    """

    resolved = Path(package_dir).resolve()
    with _keys_lock:
        _keys[resolved] = (file_record, key)
        _keys.move_to_end(resolved)
        while len(_keys) > _KEYS_KEPT:
            _keys.popitem(last=False)
