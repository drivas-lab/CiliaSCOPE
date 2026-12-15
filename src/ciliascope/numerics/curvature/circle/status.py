"""Outcome codes of the compiled circle-fit stages and their error messages.

The compiled kernels return one of these integers instead of raising, and the
Python entry points turn a non-``OK`` code into ``ValueError`` with the
message in :data:`MESSAGES`.
"""

from __future__ import annotations

OK = 0
INSUFFICIENT_POINTS = 1
"""Fewer than 5 points. The AMLE noise variance estimator
``sigma^2 = sum (r_i - R)^2 / (n - 3)`` needs n >= 4 for a defined value and
n >= 5 for stable variance estimation (df >= 2)."""
COLLINEAR = 2
"""The points are collinear or nearly so: the best-fit circle would have
infinite radius."""
MLE_NOT_CONVERGED = 3
"""The geometric MLE did not converge within the iteration limit. No AMLE
correction is applied, because the correction needs a stationary point for
its O(sigma^4) guarantee."""
SINGULAR_SYSTEM = 4
"""A matrix inversion failed, the system is ill-conditioned, or the point
array is not an ``(N, 2)`` geometry surface."""
INVALID_RADIUS = 5
"""The fitted radius is non-positive, which is geometrically invalid."""
NON_FINITE_INPUT = 6
"""A coordinate is NaN or infinite."""
INVALID_ARC_COVERAGE_THRESHOLD = 7
"""The arc-coverage threshold is non-finite or outside ``(0, 360]``."""
INSUFFICIENT_ARC_COVERAGE = 8
"""The visible arc is shorter than the caller's threshold."""

MESSAGES = {
    INSUFFICIENT_POINTS: "fewer than 5 points provided",
    COLLINEAR: "input points are collinear",
    MLE_NOT_CONVERGED: "MLE solver did not converge",
    SINGULAR_SYSTEM: "singular system (degenerate geometry)",
    INVALID_RADIUS: "fitted radius is non-positive",
    NON_FINITE_INPUT: "input contains non-finite coordinates",
    INVALID_ARC_COVERAGE_THRESHOLD: "arc coverage threshold must be finite and in (0, 360]",
    INSUFFICIENT_ARC_COVERAGE: "visible arc coverage is below the configured threshold",
}


def error(code: int) -> ValueError:
    """The ``ValueError`` a circle fit raises for a non-``OK`` outcome.

    Parameters
    ----------
    code : int
        A non-``OK`` outcome code.

    Returns
    -------
    ValueError
        The error carrying ``MESSAGES[code]``.
    """
    return ValueError(MESSAGES[code])
