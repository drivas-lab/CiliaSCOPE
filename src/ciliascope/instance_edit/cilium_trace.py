"""Rasterize an ordered cilium trace into a candidate cilium mask.

The annotator clicks points along a cilium; the points are fitted with an
open spline
(:func:`ciliascope.numerics.bspline.open_spline.fit_open_parametric_spline_adaptive`)
and the smoothed centerline is stroked as a tube of the requested width. The
result also reports which existing labels the candidate would overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.data.labels import label_ids
from ciliascope.data.polyline_rasterization import rasterize_polyline_tube
from ciliascope.numerics.bspline.open_spline import fit_open_parametric_spline_adaptive

# Density of the smoothed centerline sampled from the open spline. Matches
# the nucleus closed-contour fit so both tools rasterize from a curve of
# comparable resolution.
_CENTERLINE_DENSE_SAMPLES = 256


@dataclass(frozen=True)
class CiliumTraceRasterResult:
    candidate_mask: np.ndarray
    valid: bool
    message: str
    overlaps_existing: bool = False
    overlap_label_ids: tuple[int, ...] = ()


def rasterize_cilium_trace(
    *,
    points_yx: np.ndarray,
    image_shape: tuple[int, int],
    width_px: float,
    current_mask: np.ndarray,
    session_instance_id: int,
) -> CiliumTraceRasterResult:
    """Return candidate cilium pixels for an ordered trace point sequence."""

    empty = np.zeros(_validated_image_shape(image_shape), dtype=bool)
    if width_px <= 0:
        return CiliumTraceRasterResult(
            candidate_mask=empty,
            valid=False,
            message="Trace width must be greater than zero pixels.",
        )

    points = np.asarray(points_yx, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return CiliumTraceRasterResult(
            candidate_mask=empty,
            valid=False,
            message="Trace mask needs at least two ordered points.",
        )

    height, width = empty.shape
    y = points[:, 0]
    x = points[:, 1]
    if np.any(~np.isfinite(points)) or np.any(y < 0) or np.any(x < 0):
        return CiliumTraceRasterResult(
            candidate_mask=empty,
            valid=False,
            message="Trace points must stay inside the image.",
        )
    if np.any(y >= height) or np.any(x >= width):
        return CiliumTraceRasterResult(
            candidate_mask=empty,
            valid=False,
            message="Trace points must stay inside the image.",
        )

    mask = np.asarray(current_mask)
    if mask.shape != empty.shape:
        raise ValueError("current_mask shape must match image_shape")

    centerline = centerline_from_points(points)
    candidate = _trace_candidate_mask(
        points=centerline, image_shape=empty.shape, width_px=width_px
    )
    overlap_mask = candidate & (mask != 0) & (mask != int(session_instance_id))
    overlaps_existing = bool(np.any(overlap_mask))
    overlap_label_ids = (
        label_ids(mask[overlap_mask])
    )
    return CiliumTraceRasterResult(
        candidate_mask=candidate,
        valid=True,
        message="Trace preview ready.",
        overlaps_existing=overlaps_existing,
        overlap_label_ids=overlap_label_ids,
    )


def centerline_from_points(points_yx: np.ndarray) -> np.ndarray:
    """Return the centerline polyline to stroke for an ordered point set.

    A cilium is a smooth, elongated curve, so the stroke should follow a
    smooth centerline rather than the jagged segments between the
    annotator's clicks. The fit degree adapts to how many points the
    annotator placed, following ``min(3, n - 1)``: four or more points fit
    a cubic spline, three a quadratic, and two a straight chord. So any
    ordered set of two or more points yields a smooth densely sampled
    centerline. A degenerate fit (near-duplicate points) falls back to the
    raw points so the stroke is always produced.
    """

    points = np.asarray(points_yx, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return points
    try:
        dense = np.asarray(
            fit_open_parametric_spline_adaptive(
                points, _CENTERLINE_DENSE_SAMPLES, 0.0
            ),
            dtype=float,
        )
    except (ValueError, RuntimeError):
        return points
    if dense.ndim != 2 or dense.shape[1] != 2 or len(dense) < 2:
        return points
    return dense


def _validated_image_shape(image_shape: tuple[int, int]) -> tuple[int, int]:
    if len(image_shape) != 2:
        raise ValueError("image_shape must be a 2-D shape")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_shape dimensions must be positive")
    return height, width


def _trace_candidate_mask(
    *, points: np.ndarray, image_shape: tuple[int, int], width_px: float
) -> np.ndarray:
    return rasterize_polyline_tube(
        points, width_px=float(width_px), mask_shape=image_shape
    )
