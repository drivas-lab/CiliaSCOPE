"""Left-to-right floating-point sum for the reductions whose summation order is fixed.

The intensity sums, the curvature integrals and the surface-distance total
are defined with this order, so their reported values do not depend on which
reduction a call site happens to use.
"""

from __future__ import annotations

import numpy as np


def sequential_sum(values, *, empty_sum: float = -0.0) -> float:
    """Left-to-right sum of a 1-D array.

    Parameters
    ----------
    values
        1-D array-like of terms, converted to float64.
    empty_sum : float, optional
        The value of a sum over no terms. The default ``-0.0`` is the
        additive identity of IEEE 754 addition; the intensity reductions
        written as "the sum of the terms" use it. The curvature integrals
        and the surface-distance total report an empty sum as ``0.0``.

    Returns
    -------
    float
        The sum, or ``empty_sum`` when there are no terms.

    Notes
    -----
    The terms are added one at a time in index order (``np.cumsum`` is a
    sequential scan). ``np.sum`` sums pairwise and Python's built-in ``sum``
    is compensated on the supported Python (3.12); both round differently.
    The first term enters unchanged, so a non-empty sum of negative zeros is
    ``-0.0``.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return empty_sum
    return float(np.cumsum(array)[-1])
