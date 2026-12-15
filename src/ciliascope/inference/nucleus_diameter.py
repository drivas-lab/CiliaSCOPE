"""Shared micrometre-to-pixel nucleus diameter conversion for runners that rescale by
diameter (e.g. Cellpose-SAM).
"""

from __future__ import annotations

import math

from ciliascope.io.calibration.pixel_size_conversions import micrometers_to_pixels
from ciliascope.runtime.runner_contract import get_inference_runner


def runner_consumes_nucleus_diameter(runner_id: str | None) -> bool:
    """Return whether registered ``runner_id`` sets ``consumes_nucleus_diameter``, or
    ``False`` if empty, ``None``, or unknown.
    """

    if not runner_id:
        return False
    try:
        spec = get_inference_runner(runner_id)
    except KeyError:
        return False
    return bool(spec.consumes_nucleus_diameter)


def smaller_image_axis_pixels(image_shape: tuple[int, ...]) -> int | None:
    """Return ``min(height, width)`` in pixels for a positive 2-D ``image_shape``, else
    ``None``.
    """

    if len(image_shape) != 2:
        return None
    height, width = image_shape
    if int(height) <= 0 or int(width) <= 0:
        return None
    return min(int(height), int(width))


def nucleus_diameter_px_for_runner(
    *,
    runner_id: str | None,
    auto_diameter: bool,
    diameter_um: object,
    pixel_size_um: object,
) -> float | None:
    """Convert ``diameter_um`` (µm) at ``pixel_size_um`` (µm/px) to pixels for a
    diameter-consuming runner when ``auto_diameter=False``, else ``None``.

    Applies no image-axis cap and returns ``None`` for non-numeric, non-finite, or
    non-positive values.
    """

    if not runner_consumes_nucleus_diameter(runner_id):
        return None
    if bool(auto_diameter):
        return None
    try:
        diameter = float(diameter_um)
        pixel_um = float(pixel_size_um)
    except (TypeError, ValueError):
        return None
    if not (
        math.isfinite(diameter)
        and diameter > 0.0
        and math.isfinite(pixel_um)
        and pixel_um > 0.0
    ):
        # A non-finite or non-positive diameter or pixel size yields no
        # override; the guard runs before the conversion so None is returned
        # here rather than the conversion raising.
        return None
    diameter_px = micrometers_to_pixels(diameter, pixel_um)
    if not (diameter_px > 0.0):
        return None
    return diameter_px


def nucleus_diameter_env_value(
    *,
    runner_id: str | None,
    auto_diameter: bool,
    diameter_um: object,
    pixel_size_um: object,
    nucleus_image_shape: tuple[int, ...] | None = None,
) -> str | None:
    """Format the nucleus diameter in pixels (``:.6f``) for
    ``CILIASCOPE_NUCLEUS_DIAMETER_PX``, or ``None`` for native resolution.

    Returns ``None`` whenever ``nucleus_diameter_px_for_runner`` is ``None`` or the
    pixel diameter exceeds the smaller axis of ``nucleus_image_shape``.
    """

    diameter_px = nucleus_diameter_px_for_runner(
        runner_id=runner_id,
        auto_diameter=auto_diameter,
        diameter_um=diameter_um,
        pixel_size_um=pixel_size_um,
    )
    if diameter_px is None:
        return None
    if nucleus_image_shape is not None:
        smaller_axis_px = smaller_image_axis_pixels(nucleus_image_shape)
        if smaller_axis_px is not None and diameter_px > smaller_axis_px:
            return None
    return f"{diameter_px:.6f}"


__all__ = [
    "nucleus_diameter_env_value",
    "nucleus_diameter_px_for_runner",
    "runner_consumes_nucleus_diameter",
    "smaller_image_axis_pixels",
]
