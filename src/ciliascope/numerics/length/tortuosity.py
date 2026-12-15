"""Path tortuosity: piecewise-linear arclength divided by endpoint chord.

A descriptor with a self-contained definition that needs no cohort context,
base-region geometry or acquisition metadata.
"""

from __future__ import annotations

import math

from ciliascope.numerics.geometry import euclidean
from ciliascope.numerics.geometry.path import as_path_array, cumulative_chord_length


def compute_tortuosity(path) -> float:
    """Tortuosity of an ``(N, 2)`` ``(row, col)`` path: arclength over endpoint chord.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.

    Returns
    -------
    float
        Piecewise-linear arclength divided by endpoint chord. Dimensionless,
        so the pixel size cancels; a straight non-degenerate path gives
        ``1.0``.

    Raises
    ------
    ValueError
        For fewer than two points, a zero-arclength path, coincident
        endpoints with non-zero arclength (the ratio is undefined), a wrong
        column count, a non-finite coordinate, or a non-finite result.
    """
    array = as_path_array(path)
    if array.shape[0] < 2:
        raise ValueError(f"tortuosity requires at least two path points, got {array.shape[0]}")
    arclength = cumulative_chord_length(array)
    total = float(arclength[-1])
    if total == 0.0:
        raise ValueError("tortuosity is undefined for a zero-arclength path")
    last = array.shape[0] - 1
    d_row = float(array[last, 0]) - float(array[0, 0])
    d_col = float(array[last, 1]) - float(array[0, 1])
    endpoint_chord = euclidean(d_row, d_col)
    if endpoint_chord == 0.0:
        raise ValueError("tortuosity is undefined when endpoint chord length is zero")
    tortuosity = total / endpoint_chord
    if not math.isfinite(tortuosity):
        raise ValueError("tortuosity reduction produced a non-finite result")
    return tortuosity
