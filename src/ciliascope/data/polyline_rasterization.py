"""Rasterize stored cilium polylines into boolean tube masks.

The tube geometry itself is
:func:`ciliascope.numerics.mask.rasterization.rasterize_polyline_tubes`;
these wrappers take a single polyline or the stored
:class:`~ciliascope.contracts.sample_package.CiliumPolyline` records.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ciliascope.contracts.sample_package import CiliumPolyline
from ciliascope.numerics.mask.rasterization import rasterize_polyline_tubes


def rasterize_polyline_tube(
    points_yx: np.ndarray,
    *,
    width_px: float,
    mask_shape: tuple[int, int],
) -> np.ndarray:
    """Return the boolean tube mask for a single ``(N, 2)`` polyline.

    The single-polyline form of :func:`rasterize_polylines_to_binary`.

    Parameters
    ----------
    points_yx : numpy.ndarray
        ``(N, 2)`` array of at least two finite ``(row, col)`` vertices.
    width_px : float
        Full tube diameter in pixels, positive.
    mask_shape : tuple of int
        ``(height, width)``, both positive.

    Returns
    -------
    numpy.ndarray
        ``(height, width)`` boolean mask, ``True`` where the integer pixel
        centre lies within ``width_px / 2`` of any segment, with an inclusive
        boundary and round endcaps.

    Raises
    ------
    ValueError
        For a shape that is not two positive dimensions, and the polyline
        faults
        :func:`ciliascope.numerics.mask.rasterization.rasterize_polyline_tubes`
        refuses.
    """

    if len(mask_shape) != 2:
        raise ValueError(f"mask_shape must be (height, width), got {mask_shape!r}")
    height, width = mask_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"mask_shape dimensions must be positive, got {mask_shape!r}")

    points = np.asarray(points_yx, dtype=np.float64)
    return rasterize_polyline_tubes((height, width), [(points, float(width_px))])


def rasterize_polylines_to_binary(
    polylines: Sequence[CiliumPolyline],
    *,
    mask_shape: tuple[int, int],
) -> np.ndarray:
    """Return pixels whose centres fall inside stored polyline tubes.

    Parameters
    ----------
    polylines : sequence of CiliumPolyline
        Stored polylines; each ``width_px`` is the full tube diameter in
        pixels.
    mask_shape : tuple of int
        ``(height, width)``, both positive.

    Returns
    -------
    numpy.ndarray
        ``(height, width)`` boolean mask, ``True`` where the integer pixel
        centre lies within ``width_px / 2`` of any segment, with an inclusive
        boundary and round endcaps; tubes are unioned. Segments partly
        outside the image are clipped to ``mask_shape``.

    Raises
    ------
    ValueError
        For a shape that is not two positive dimensions, and the polyline
        faults
        :func:`ciliascope.numerics.mask.rasterization.rasterize_polyline_tubes`
        refuses.
    """

    if len(mask_shape) != 2:
        raise ValueError(f"mask_shape must be (height, width), got {mask_shape!r}")
    height, width = mask_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"mask_shape dimensions must be positive, got {mask_shape!r}")

    records = [
        (
            np.asarray(polyline.points, dtype=np.float64),
            float(polyline.width_px),
        )
        for polyline in polylines
    ]
    return rasterize_polyline_tubes((height, width), records)
