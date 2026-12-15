"""Closed-contour boundary fitting for hand-placed nucleus outlines.

An annotator outlines a nucleus by placing handles around it. The handles are
put into angular order about their centroid, a closed periodic B-spline is
interpolated through them (256 dense samples, zero residual budget, so the
curve passes through every handle), and the curve is filled as one instance
in a label mask. A curve that crosses itself does not bound a single region,
so it is refused rather than filled.

The periodic spline fit is
:func:`ciliascope.numerics.bspline.periodic.fit_periodic_parametric_spline`
and the simplicity test
:func:`ciliascope.numerics.geometry.path.polygon_is_simple`.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ciliascope.errors import InputRefusal
from ciliascope.instance_edit.boundary_handles import order_boundary_handles_convex
from ciliascope.instance_edit.fill import polygon_fill_instance
from ciliascope.numerics.bspline.periodic import fit_periodic_parametric_spline
from ciliascope.numerics.geometry.path import polygon_is_simple


class BoundaryRenderStrategy(Protocol):
    """Fit a handle set and rasterize the fitted boundary."""

    def fit_curve(self, handles: np.ndarray) -> np.ndarray:
        """Return dense curve points for the current handles."""

    def rasterize(
        self,
        curve: np.ndarray,
        *,
        original_handles: np.ndarray,
        image_shape: tuple[int, int],
        instance_id: int,
        clear_existing_pixels_for_id: int | None,
    ) -> np.ndarray:
        """Return an instance mask for the fitted curve."""

    def min_handles(self) -> int:
        """Smallest valid handle count for this boundary type."""


class ClosedContourStrategy:
    """Closed periodic B-spline strategy for nucleus boundaries."""

    n_dense: int = 256

    def fit_curve(self, handles: np.ndarray) -> np.ndarray:
        # Order handles into convex (angular) order about their centroid
        # before fitting so the periodic spline is traversed in a single
        # sweep regardless of click sequence; an out-of-order set would
        # otherwise produce a self-intersecting fit.
        vertices = order_boundary_handles_convex(handles)
        return fit_periodic_parametric_spline(
            vertices,
            n_dense=self.n_dense,
            rss_budget=0.0,
        )

    def rasterize(
        self,
        curve: np.ndarray,
        *,
        original_handles: np.ndarray,
        image_shape: tuple[int, int],
        instance_id: int,
        clear_existing_pixels_for_id: int | None,
    ) -> np.ndarray:
        del original_handles, clear_existing_pixels_for_id
        rows, cols = tuple(int(value) for value in image_shape)
        mask = np.zeros((rows, cols), dtype=np.int32)
        return polygon_fill_instance(
            mask,
            polygon=np.asarray(curve, dtype=np.float64),
            instance_id=int(instance_id),
        )

    def min_handles(self) -> int:
        return 4


def raise_if_self_intersects(curve: np.ndarray) -> None:
    try:
        simple = bool(polygon_is_simple(curve))
    except Exception as err:
        raise ValueError(str(err)) from err
    if not simple:
        raise InputRefusal("Closed contour rejected: boundary self-intersects.")
