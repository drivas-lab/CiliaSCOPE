"""The centre line a measurement run stores back onto a sample package."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import Protocol

import numpy as np

from ciliascope.contracts.sample_package import CiliumPolyline


class CiliumPolylineRuntimeInput(Protocol):
    """The fields of one cilium's measurement input that a stored centre line reads."""

    cilium_id: int
    label_id: int
    path: np.ndarray | None
    cilium_mask: np.ndarray
    centerline_mask: np.ndarray
    cilium_label_mask: np.ndarray


def largest_fitting_tube_width_px(
    points: tuple[tuple[float, float], ...],
    component: np.ndarray,
    *,
    max_width_px: float,
) -> float:
    """Return the largest constant tube width in px rasterizing strictly inside
    ``component``.

    Bisects down from ``max_width_px`` (40 iterations) when discrete rasterization
    spills outside ``component``. Returns ``0.0`` if ``max_width_px <= 0`` or no
    positive width fits.
    """

    from ciliascope.data.polyline_rasterization import rasterize_polylines_to_binary

    component_bool = np.asarray(component, dtype=bool)

    def _fits(width_px: float) -> bool:
        candidate = CiliumPolyline(
            cilium_id=1,
            label_id=1,
            points=points,
            width_px=width_px,
        )
        tube = rasterize_polylines_to_binary(
            (candidate,),
            mask_shape=tuple(component_bool.shape),
        )
        return not bool(np.any(tube & ~component_bool))

    if max_width_px <= 0.0:
        return 0.0
    if _fits(max_width_px):
        return max_width_px
    low = 0.0
    high = max_width_px
    for _ in range(40):
        mid = (low + high) / 2.0
        if mid <= 0.0:
            break
        if _fits(mid):
            low = mid
        else:
            high = mid
    return low


def storable_centerline_pixels(runtime_input: CiliumPolylineRuntimeInput) -> np.ndarray:
    """Return the boolean mask of pixels a stored cilium centerline may occupy.

    Includes the cilium's own mask plus filled interior holes of ``centerline_mask``
    that are background (label 0) in ``cilium_label_mask``, preventing overlap with
    other cilia.
    """

    own = np.asarray(runtime_input.cilium_mask, dtype=bool)
    centerline = runtime_input.centerline_mask
    if centerline is runtime_input.cilium_mask:
        return own
    filled = np.asarray(centerline, dtype=bool) & ~own
    storable = own.copy()
    labels = np.asarray(runtime_input.cilium_label_mask)
    storable[filled] = labels[filled] == 0
    return storable


def measurement_derived_polyline(
    runtime_input: CiliumPolylineRuntimeInput,
    row: Mapping[str, object],
    *,
    pixel_size_um: float,
) -> CiliumPolyline | None:
    """Build the persisted ``CiliumPolyline`` from the measured path and minimum width.

    Reuses ``runtime_input.path`` verbatim and caps ``width_px`` at the largest tube
    fitting inside :func:`storable_centerline_pixels` up to ``min_width_um /
    pixel_size_um``. Returns ``None`` if the path is absent or under 2 points,
    ``min_width_um`` is missing/non-positive/non-finite, any rounded path point
    leaves storable pixels, or no positive tube width fits.
    """

    if runtime_input.path is None:
        return None
    measured_min_width_um = row.get("min_width_um")
    if not isinstance(measured_min_width_um, Real) or isinstance(
        measured_min_width_um, bool
    ):
        return None
    min_width_um = float(measured_min_width_um)
    if not np.isfinite(min_width_um) or min_width_um <= 0.0:
        return None
    points = tuple(
        (float(point[0]), float(point[1]))
        for point in np.asarray(runtime_input.path, dtype=np.float64)
    )
    if len(points) < 2:
        return None
    storable = storable_centerline_pixels(runtime_input)
    nearest = np.rint(np.asarray(runtime_input.path, dtype=np.float64)).astype(np.int64)
    height, width = storable.shape
    if (
        np.any(nearest < 0)
        or np.any(nearest[:, 0] >= height)
        or np.any(nearest[:, 1] >= width)
        or not bool(np.all(storable[nearest[:, 0], nearest[:, 1]]))
    ):
        return None
    width_px = largest_fitting_tube_width_px(
        points,
        storable,
        max_width_px=min_width_um / pixel_size_um,
    )
    if width_px <= 0.0:
        return None
    return CiliumPolyline(
        cilium_id=runtime_input.cilium_id,
        label_id=runtime_input.label_id,
        points=points,
        width_px=width_px,
    )


__all__ = (
    "CiliumPolylineRuntimeInput",
    "largest_fitting_tube_width_px",
    "measurement_derived_polyline",
    "storable_centerline_pixels",
)
