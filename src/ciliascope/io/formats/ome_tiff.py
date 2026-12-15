"""Atomic writer for calibrated OME-TIFF files carrying ``PhysicalSizeX`` /
``PhysicalSizeY`` in micrometres.

Imports ``tifffile`` lazily inside :func:`write_ome_tiff` so inference child
processes can set CPU thread limits before NumPy initializes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ciliascope.io.atomic import atomic_path


def write_ome_tiff(
    path: str | Path,
    array: Any,
    *,
    pixel_size_um: float,
    axes: str | None = None,
) -> None:
    """Atomically write an OME-TIFF with equal X and Y pitch in µm/px. Supply axes such
    as CYX explicitly. For 2-D arrays tifffile infers YX.
    """

    import tifffile

    metadata: dict[str, object] = {
        "PhysicalSizeX": float(pixel_size_um),
        "PhysicalSizeY": float(pixel_size_um),
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeYUnit": "µm",
    }
    if axes is not None:
        metadata["axes"] = axes
    with atomic_path(path) as temporary:
        tifffile.imwrite(str(temporary), array, ome=True, metadata=metadata)
