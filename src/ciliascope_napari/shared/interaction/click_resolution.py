"""Proximity test for a canvas click against one cilium's pixels.

Resolving a click to the uniquely nearest label lives in the headless core,
``ciliascope.data.object_projection.unique_nearest_label_seed``.
"""

from __future__ import annotations

import numpy as np


def _window_bounds(
    array: np.ndarray, *, row: int, col: int, radius: int
) -> tuple[int, int, int, int]:
    h, w = array.shape[:2]
    r0 = max(0, int(row) - int(radius))
    r1 = min(h, int(row) + int(radius) + 1)
    c0 = max(0, int(col) - int(radius))
    c1 = min(w, int(col) + int(radius) + 1)
    return r0, r1, c0, c1


def _window(
    array: np.ndarray, *, row: int, col: int, radius: int
) -> np.ndarray:
    r0, r1, c0, c1 = _window_bounds(array, row=row, col=col, radius=radius)
    return array[r0:r1, c0:c1]


def is_click_on_or_near_cilium(
    array: np.ndarray, *, row: int, col: int, cilium_id: int, radius: int
) -> bool:
    """Return whether the click is on or near a pixel of ``cilium_id``."""
    nearby = _window(array, row=row, col=col, radius=radius)
    return bool(np.any(nearby == int(cilium_id)))
