"""Shared validation helpers for statistics modules."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def _validate_confidence_level(confidence_level: float) -> None:
    if not isinstance(confidence_level, float | int):
        raise TypeError("confidence_level must be a real number")
    level = float(confidence_level)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be in the open interval (0, 1)")


def _finite_array(values: Sequence[float] | np.ndarray, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} values must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} values must be finite")
    return array


def _require_variation(values: NDArray[np.float64], name: str) -> None:
    if np.max(values) == np.min(values):
        raise ValueError(f"{name} values must have variation")
