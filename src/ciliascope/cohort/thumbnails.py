"""Small composite previews of a field’s channels."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

_ROLE_COLOURS = {"nucleus": (0.3, 0.4, 1.0), "cilium": (0.2, 1.0, 0.3)}
_DEFAULT_COLOUR = (1.0, 0.4, 0.2)
_STRETCH_PERCENTILES = (1.0, 99.5)


def _stretch(channel: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(channel, _STRETCH_PERCENTILES)
    if hi <= lo:
        return np.zeros(channel.shape, dtype=np.float32)
    return np.clip((channel.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def _downsample(channel: np.ndarray, size: int) -> np.ndarray:
    """Centre-crop to a square and max-pool to at most ``size`` per side."""

    if channel.ndim != 2:
        raise ValueError(f"a thumbnail channel is 2-D, got shape {channel.shape}")
    h, w = channel.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    crop = channel[top : top + side, left : left + side]
    step = max(side // size, 1)
    pooled_side = side // step
    block = crop[: pooled_side * step, : pooled_side * step]
    pooled = block.reshape(pooled_side, step, pooled_side, step).max(axis=(1, 3))
    return pooled[:size, :size]


def composite_thumbnail(
    channels: dict[str, np.ndarray], *, size: int = 40
) -> np.ndarray:
    """Combine 2-D channel arrays keyed by role into a ``(size, size, 3)`` ``uint8`` RGB
    preview.

    Centre-crops each channel to a square, max-pools to at most ``size`` px,
    stretches between the 1st and 99.5th percentiles (flat channels map to zero),
    pads bottom/right, and takes the componentwise maximum of role tints. Raises
    ``ValueError`` if any channel is not 2-D.
    """

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    for role, channel in channels.items():
        small = _stretch(_downsample(np.asarray(channel), size))
        colour = _ROLE_COLOURS.get(role, _DEFAULT_COLOUR)
        padded = np.zeros((size, size), dtype=np.float32)
        padded[: small.shape[0], : small.shape[1]] = small
        for i, c in enumerate(colour):
            rgb[..., i] = np.maximum(rgb[..., i], padded * c)
    return np.round(rgb * 255).astype(np.uint8)


class ThumbnailCache:
    """Disk-backed ``.npy`` thumbnail cache under ``root``, bounded to ``max_entries``
    by modification time.
    """

    def __init__(self, root: str | Path, *, max_entries: int = 500) -> None:
        self._root = Path(root)
        self._max = max_entries

    def _path(self, key: str) -> Path:
        return self._root / f"{key}.npy"

    def get(self, key: str) -> np.ndarray | None:
        """Load a cached thumbnail and touch its mtime when writable, returning ``None``
        if missing, unreadable or truncated.
        """
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            # Reads refresh the entry's age for eviction; a read-only store
            # still serves the thumbnail.
            path.touch()
        except OSError:
            pass
        try:
            return np.load(path)
        except (OSError, ValueError, EOFError):
            # A truncated, empty or foreign file is a miss; the thumbnail is
            # rebuilt. numpy says an empty file has no data with EOFError.
            return None

    def put(self, key: str, thumb: np.ndarray) -> None:
        """Atomically write a thumbnail via a per-thread temp file and evict the oldest
        ``.npy`` entries beyond ``max_entries``.
        """

        self._root.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        partial = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.partial")
        with partial.open("wb") as handle:
            np.save(handle, np.asarray(thumb))
        os.replace(partial, path)
        files = sorted(self._root.glob("*.npy"), key=lambda f: f.stat().st_mtime_ns)
        for stale in files[: max(len(files) - self._max, 0)]:
            stale.unlink()


__all__ = ["ThumbnailCache", "composite_thumbnail"]
