"""Continuous (unrounded) conversion from micrometres to pixels. Preserves fractional
pixels for spatial thresholds. Rounded stroke widths live in
:func:`ciliascope.instance_edit.brush_size_px`.
"""

from __future__ import annotations

from ciliascope.contracts.validators import require_finite_float, require_positive_float
from ciliascope.numerics.units import um_to_px


__all__ = ("micrometers_to_pixels",)


def micrometers_to_pixels(
    value_um: float, pixel_size_um_per_px: float | None
) -> float:
    """Convert ``value_um`` (µm, preserving sign) to continuous pixels via ``value_um /
    pixel_size_um_per_px``.

    Raises ``ValueError`` if ``pixel_size_um_per_px`` is ``None`` or non-positive, if
    either input is non-finite, or on overflow. Raises ``TypeError`` for non-real
    inputs or ``bool``.
    """

    if pixel_size_um_per_px is None:
        raise ValueError(
            "pixel_size_um_per_px is required to convert a length in "
            "micrometres to pixels; set the pixel size first"
        )
    pixel_size_um_per_px = require_positive_float(pixel_size_um_per_px, "pixel_size_um_per_px")
    value_um = require_finite_float(value_um, "value_um")
    result = um_to_px(value_um, pixel_size_um_per_px)
    return require_finite_float(result, "value_um converted to pixels")
