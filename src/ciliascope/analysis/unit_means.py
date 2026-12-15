"""The equal-weight mean of each unit's observations.

A comparison tests one value per randomized unit, usually a biological
replicate, and for an arithmetic endpoint that value is the plain mean of the
unit's admitted objects: every object counts once within its unit, and every
unit counts once in the test however many objects it holds. Which objects are
admitted (eligibility flags, outlier status, an endpoint's own exclusions) is
the caller's rule; this module only forms the means.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable
from typing import TypeVar

UnitKey = TypeVar("UnitKey", bound=Hashable)


def unit_means(observations: Iterable[tuple[UnitKey, float]]) -> dict[UnitKey, float]:
    """Mean of the observations sharing each key, in first-seen key order.

    Parameters
    ----------
    observations : Iterable[tuple[UnitKey, float]]
        ``(unit key, value)`` pairs; each value is converted with ``float``.

    Returns
    -------
    dict[UnitKey, float]
        The equal-weight mean per key, keys in the order first seen. A key
        appears only if it has at least one observation.

    Raises
    ------
    ValueError
        If an observation is not finite.

    Notes
    -----
    Sums are exactly rounded (``math.fsum``), so a mean does not depend on the
    order the rows arrived in. A non-finite observation is refused rather than
    averaged: no admission rule lets one through, so meeting one means the
    caller's filter is wrong.
    """

    grouped: dict[UnitKey, list[float]] = defaultdict(list)
    for key, value in observations:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"unit {key!r} has a non-finite observation {value!r}")
        grouped[key].append(number)
    return {key: math.fsum(values) / len(values) for key, values in grouped.items()}
