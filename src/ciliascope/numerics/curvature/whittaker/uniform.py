"""Check that a path is uniformly resampled before a Whittaker estimator
differentiates it with unit-spaced central differences."""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.curvature.whittaker import errors
from ciliascope.numerics.geometry import euclidean

MAX_RELATIVE_SEGMENT_SPREAD: float = 3.71e-1
"""Maximum allowed relative spread ``max(|s_i - mean(s)|) / mean(s)`` in
consecutive Euclidean segment lengths for input to be considered uniformly
resampled.

There is no closed-form "correct" spacing spread, so this is an empirical
bound on how uniform ``resample_uniform`` makes its output, not an
externally derived accuracy bound. It catches drift in either the resampler
or this guard.

The calibration draws 500 sub-pixel perturbations per cell across the Whittaker
curvature reference curves (rasterized semicircles at
``R in {5, 10, 15, 20, 40, 100, 200}`` px, a sinusoid, and a cubic) and
records the spacing spread of both the raw rasterized input and the
resampled output. The value is the grid-wide worst resampled spread rounded
up to the next thousandth; the resampler's floating-point drift is
``O(n eps)``, twelve orders of magnitude below that rounding step, so the
bound accepts every resampled fixture and still rejects raw rasterized
input wherever its spacing spread is non-trivial.
"""


def check_uniform_spacing(path: np.ndarray) -> None:
    """Refuse a path whose segment lengths are not uniform.

    The spread is ``max(|s_i - mean(s)|) / mean(s)`` over consecutive
    Euclidean segment lengths ``s_i``. Paths with fewer than two points, or
    whose mean segment length is zero, pass: they have no spacing to judge.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` path.

    Raises
    ------
    ValueError
        If the spread exceeds :data:`MAX_RELATIVE_SEGMENT_SPREAD`.

    Notes
    -----
    The mean is the left-to-right sequential sum of segment lengths divided
    by their count. A NaN deviation is skipped and never becomes the worst
    spread.
    """
    n = path.shape[0]
    if n < 2:
        return
    segments = euclidean(path[1:, 0] - path[:-1, 0], path[1:, 1] - path[:-1, 1])
    mean = float(np.cumsum(segments)[-1]) / float(segments.shape[0])
    if mean == 0.0:
        return
    deviations = np.abs(segments - mean) / mean
    # A NaN deviation never replaces the running worst, so it is skipped.
    comparable = deviations[~np.isnan(deviations)]
    worst = float(comparable.max()) if comparable.size else 0.0
    worst = max(worst, 0.0)
    if worst > MAX_RELATIVE_SEGMENT_SPREAD:
        raise errors.non_uniform_input(worst, MAX_RELATIVE_SEGMENT_SPREAD, segments.shape[0])
