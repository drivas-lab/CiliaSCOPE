"""Preconditioning for handle-driven closed-boundary fits.

A periodic spline fit through boundary handles assumes the handles are
traversed in convex (angular) order around their centroid. When a user
clicks handles in a non-monotone sequence, the raw order produces a
self-intersecting curve that, once rasterized, shapes the persisted
object mask wrong. Ordering the handles by their angle about the
centroid before the fit removes that dependence on click order.

Every caller that needs that order uses
:func:`order_boundary_handles_convex` rather than re-deriving the
centroid/``arctan2``/``argsort`` step inline.
"""

from __future__ import annotations

import numpy as np


def order_boundary_handles_convex(vertices: np.ndarray) -> np.ndarray:
    """Return boundary handles sorted into convex order about their centroid.

    ``vertices`` is an ``(N, 2)`` array of ``(row, column)`` handle
    coordinates. Handles are sorted by the angle of each handle relative
    to the centroid, so the closed polyline through them is traversed in
    a single angular sweep and does not self-intersect for a convex
    arrangement. Fewer than three handles cannot enclose an area, so the
    input order is returned unchanged.
    """

    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] < 3:
        return points
    center = points.mean(axis=0)
    angles = np.arctan2(
        points[:, 0] - center[0],
        points[:, 1] - center[1],
    )
    return points[np.argsort(angles)]
