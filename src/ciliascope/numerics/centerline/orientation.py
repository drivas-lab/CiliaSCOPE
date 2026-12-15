"""Base-to-tip orientation of a cilium: the angle of the displacement from its
base endpoint to its tip endpoint, in degrees."""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text

# 180 / pi, the correctly rounded double, so the radian-to-degree conversion is
# one multiplication by the nearest double to the exact ratio.
_DEGREES_PER_RADIAN = 57.2957795130823208767981548141051703


def _endpoint(endpoint, name: str) -> tuple[float, float]:
    array = np.asarray(endpoint, dtype=np.float64).reshape(-1)
    if array.size != 2:
        raise ValueError(
            f"{name} endpoint must be a float64 numpy.ndarray with shape (2,), "
            f"got length {array.size}"
        )
    return float(array[0]), float(array[1])


def orientation_deg(base_endpoint, tip_endpoint) -> float | None:
    """Angle in degrees of the base-to-tip displacement, display-up, in ``(-180, 180]``.

    Parameters
    ----------
    base_endpoint, tip_endpoint
        ``(row, col)`` pixel coordinates, two values each.

    Returns
    -------
    float or None
        The angle, measured counter-clockwise from the +col axis with up
        positive. ``-180`` is mapped to ``180`` and ``-0`` to ``0``. ``None``
        when base and tip coincide (no direction is defined).

    Raises
    ------
    ValueError
        When an endpoint does not hold two values, a coordinate is not
        finite, or the displacement or angle is not finite.

    Notes
    -----
    The displacement is in image convention (row increases downward), so the
    vertical component passed to ``atan2`` is the negated row difference;
    without that negation every orientation would come out reflected. The
    conversion to degrees is one multiplication by the correctly rounded
    double nearest ``180 / pi``.
    """
    base = _endpoint(base_endpoint, "base")
    tip = _endpoint(tip_endpoint, "tip")
    for name, point in (("base", base), ("tip", tip)):
        for axis, value in (("row", point[0]), ("col", point[1])):
            if not math.isfinite(value):
                raise ValueError(
                    f"{name} endpoint {axis} coordinate must be finite, got {float_text(value)}"
                )
    d_row = tip[0] - base[0]
    d_col = tip[1] - base[1]
    if not (math.isfinite(d_row) and math.isfinite(d_col)):
        raise ValueError("base-to-tip displacement produced a non-finite value")
    d_display_y = -d_row
    if d_col == 0.0 and d_display_y == 0.0:
        return None
    angle = math.atan2(d_display_y, d_col) * _DEGREES_PER_RADIAN
    if not math.isfinite(angle):
        raise ValueError("base-to-tip orientation produced a non-finite angle")
    if angle <= -180.0:
        angle += 360.0
    elif angle > 180.0:
        angle -= 360.0
    if angle == 0.0:
        angle = 0.0
    return angle
