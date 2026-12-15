"""Pixel-area ↔ physical-area conversion for object-size filters.

A connected-component area is naturally counted in pixels, but a pixel
threshold means a different physical size at every pixel size, so area
floors are stated in µm² and converted here. The forward conversion
delegates to the common unit arithmetic; the inverse rounds to a
whole-pixel filter threshold and is the conversion
:func:`~ciliascope.inference.postprocess.cilium_instances.cilium_instances_from_binary`
applies to its area floor.
"""

from __future__ import annotations

import math

from ciliascope.contracts.validators import require_non_negative_float, require_positive_float
from ciliascope.numerics.units import px2_to_um2


def pixel_area_to_um2(area_px: float, pixel_size_um: float) -> float:
    """Convert a finite non-negative pixel-count area to finite physical area in µm².

    Parameters
    ----------
    area_px : float
        Area in pixels; finite and non-negative.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    float
        Area in square micrometres.

    Raises
    ------
    TypeError
        If either argument is a bool, a string or another non-real value.
    ValueError
        If either argument is non-finite or out of range, or the product
        is not finite.
    """

    pixel_size_um = require_positive_float(pixel_size_um, "pixel_size_um")
    area_px = require_non_negative_float(area_px, "area_px")
    area_um2 = px2_to_um2(area_px, pixel_size_um)
    if not math.isfinite(area_um2):
        raise ValueError("area_px must produce a finite area in square micrometres")
    return area_um2


def um2_to_pixel_area(area_um2: float, pixel_size_um: float) -> int:
    """Convert a physical area in µm² to the nearest whole-pixel count.

    Parameters
    ----------
    area_um2 : float
        Area in square micrometres; finite and non-negative.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    int
        ``area_um2 / pixel_size_um**2`` rounded by Python's ``round``,
        which sends an exact half to the even integer.

    Raises
    ------
    TypeError
        If either argument is a bool, a string or another non-real value.
    ValueError
        If either argument is non-finite or out of range, the squared
        pixel size overflows or underflows to zero, or the quotient is not
        finite.
    """

    pixel_size_um = require_positive_float(pixel_size_um, "pixel_size_um")
    area_um2 = require_non_negative_float(area_um2, "area_um2")
    try:
        pixel_area_um2 = pixel_size_um**2
    except OverflowError as exc:
        raise ValueError("pixel_size_um squared must be finite and positive") from exc
    if not math.isfinite(pixel_area_um2) or pixel_area_um2 == 0.0:
        raise ValueError("pixel_size_um squared must be finite and positive")
    area_px = area_um2 / pixel_area_um2
    if not math.isfinite(area_px):
        raise ValueError("area_um2 must produce a finite pixel area")
    return int(round(area_px))
