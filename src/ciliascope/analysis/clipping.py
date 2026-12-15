"""Which side clipping leaves open on one cilium's detector-unit intensity.

A detector writes every photon count above the largest value it can record
as that value, so a pixel at the channel's clip value has a true value at or
above it. A readout over pixels that include clipped ones is then known only
as a bound. The readout is *right-censored* when its true value can lie above
the recorded one and *left-censored* when it can lie below. Nothing here
assumes how far past the clip the true intensities go; the sides follow from
the order of the pixel values alone. The per-readout rules are in
:func:`censoring_for_cilium`; the bounds they put on unit, group and
difference values are formed by the reducers, :func:`mean_bounds` and
:func:`difference_bounds`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ciliascope.analysis.specification import CENTERLINE_INTENSITY_IDS, WITHIN_MASK_LEVEL_IDS
from ciliascope.contracts.background_subtracted_scalars import (
    PER_UM_ID,
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    SUBTRACTED_TOTAL_ID,
    parse_background_subtracted_column,
)
from ciliascope.contracts.within_mask_scalars import (
    SATURATED_FRACTION_ID,
    SATURATION_LEVEL_ID,
    parse_within_mask_scalar_column,
)

GROWN_REGION_FRACTION_ID = "saturated_pixel_fraction_grown_region"
RING_FRACTION_ID = "saturated_pixel_fraction_background_ring"
BACKGROUND_MEDIAN_ID = "background_median_au"


class ClippingEvidenceError(ValueError):
    """A row's clipping columns are malformed or contradict each other."""


class Censoring(NamedTuple):
    """Directions in which clipping can conceal a cilium's true value.

    Attributes
    ----------
    right : bool
        The true value may exceed the recorded value.
    left : bool
        The true value may lie below the recorded value.
    """

    right: bool
    left: bool


_BOTH = Censoring(True, True)

# How much of a region must sit at the clip value before a reduction over it
# stops being exact.
_ANY = "any"
_HALF = "half"
_ALL = "all"

_MASK_RULES = {
    "min_intensity_within_mask_au": _ALL,
    "max_intensity_within_mask_au": _ANY,
    "mean_intensity_within_mask_au": _ANY,
    "median_intensity_within_mask_au": _HALF,
    "integrated_intensity_au": _ANY,
    "top_10pct_mean_intensity_au": _ANY,
}

_MASK_REGION = SATURATED_FRACTION_ID
_GROWN_REGION = GROWN_REGION_FRACTION_ID
_RING = RING_FRACTION_ID

_SUBTRACTED_RULES = {
    SUBTRACTED_TOTAL_ID: (_GROWN_REGION, _ANY),
    PER_UM_ID: (_GROWN_REGION, _ANY),
    "mean_intensity_within_mask_subtracted_au": (_MASK_REGION, _ANY),
    "median_intensity_within_mask_subtracted_au": (_MASK_REGION, _HALF),
    "max_intensity_within_mask_subtracted_au": (_MASK_REGION, _ANY),
}


def _column(scalar_id: str, marker_id: str | None) -> str:
    return scalar_id if marker_id is None else f"{scalar_id}__{marker_id}"


def _readout(endpoint_id: str) -> tuple[str, str, str | None]:
    """``(kind, scalar_id, marker_id)`` of a detector-unit intensity column."""

    if endpoint_id in CENTERLINE_INTENSITY_IDS:
        return "centerline", endpoint_id, None
    if endpoint_id in WITHIN_MASK_LEVEL_IDS:
        return "mask", endpoint_id, None
    parsed = parse_within_mask_scalar_column(endpoint_id)
    if parsed is not None and parsed[0] in WITHIN_MASK_LEVEL_IDS:
        return "mask", parsed[0], parsed[1]
    if endpoint_id in SUBTRACTED_INTENSITY_IDS:
        return "subtracted", endpoint_id, None
    parsed = parse_background_subtracted_column(endpoint_id)
    if parsed is not None and parsed[0] in SUBTRACTED_INTENSITY_IDS:
        return "subtracted", parsed[0], parsed[1]
    if parsed is not None and parsed[0] == RATIO_ID:
        return "ratio", RATIO_ID, parsed[1]
    raise ValueError(f"{endpoint_id!r} is not a detector-unit intensity readout")


def _number(row: Mapping[str, object], column: str) -> float | None:
    """A finite number, or ``None`` for a blank or absent cell."""

    raw = row.get(column)
    text = raw.strip() if isinstance(raw, str) else raw
    if text is None or text == "":
        return None
    try:
        value = float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ClippingEvidenceError(f"{column} must be a number or blank, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ClippingEvidenceError(f"{column} must be finite, got {raw!r}")
    return value


def _fraction(row: Mapping[str, object], column: str) -> float | None:
    value = _number(row, column)
    if value is not None and not 0.0 <= value <= 1.0:
        raise ClippingEvidenceError(f"{column} must lie in [0, 1], got {value!r}")
    return value


def _channel_clipped(row: Mapping[str, object], marker_id: str | None) -> bool | None:
    """Whether the channel clipped anywhere in the field; ``None`` when not judged.

    Measurement records a clip value only for a channel that clipped, and a
    fraction of zero with no clip value for one that did not. A table with no
    clip-value column, or a channel whose fractions are blank, was not judged.
    """

    level_column = _column(SATURATION_LEVEL_ID, marker_id)
    fractions = tuple(
        _fraction(row, _column(region, marker_id))
        for region in (_MASK_REGION, _GROWN_REGION, _RING)
    )
    level = _number(row, level_column)
    if level is not None:
        return True
    if any(fraction is not None and fraction > 0.0 for fraction in fractions):
        raise ClippingEvidenceError(
            f"{_column(SATURATION_LEVEL_ID, marker_id)} is blank while a clipped fraction "
            "is above zero"
        )
    if level_column not in row or all(fraction is None for fraction in fractions):
        return None
    return False


def ring_median_at_clip(row: Mapping[str, object], marker_id: str | None) -> bool:
    """Whether the ring's median may be clipped, so the background is only a lower bound.

    Parameters
    ----------
    row : Mapping[str, object]
        The cilium's per-cilium row.
    marker_id : str or None
        The marker; ``None`` for the cilium marker.

    Returns
    -------
    bool
        False if the channel did not clip, True if clipping could not be
        judged. For a clipped channel, a recorded ring share takes precedence
        and returns True at or above one half. Only when the share is missing
        does a blank median or a median at the clip value count as clipped.

    Raises
    ------
    ClippingEvidenceError
        For a ring median at the clip value beside a share under half, which
        contradict each other, and for malformed clipping cells.
    """

    clipped = _channel_clipped(row, marker_id)
    if clipped is None:
        return True
    if not clipped:
        return False
    level = _number(row, _column(SATURATION_LEVEL_ID, marker_id))
    ring = _number(row, _column(BACKGROUND_MEDIAN_ID, marker_id))
    share = _fraction(row, _column(_RING, marker_id))
    median_at_clip = ring is not None and level is not None and ring >= level
    if share is not None:
        if median_at_clip and share < 0.5:
            raise ClippingEvidenceError(
                f"{_column(BACKGROUND_MEDIAN_ID, marker_id)} is at the clip value while "
                f"{_column(_RING, marker_id)} is {share!r}, under half"
            )
        return _open(share, _HALF)
    return ring is None or median_at_clip


def _open(fraction: float, rule: str) -> bool:
    if rule == _ALL:
        return fraction >= 1.0
    if rule == _HALF:
        return fraction >= 0.5
    return fraction > 0.0


def _mask(row: Mapping[str, object], scalar_id: str, marker_id: str | None) -> Censoring:
    fraction = _fraction(row, _column(_MASK_REGION, marker_id))
    if fraction is None:
        return Censoring(True, False)
    _channel_clipped(row, marker_id)
    return Censoring(_open(fraction, _MASK_RULES[scalar_id]), False)


def _subtracted(row: Mapping[str, object], scalar_id: str, marker_id: str | None) -> Censoring:
    region, rule = _SUBTRACTED_RULES[scalar_id]
    fraction = _fraction(row, _column(region, marker_id))
    if fraction is None or ring_median_at_clip(row, marker_id):
        return _BOTH
    return Censoring(_open(fraction, rule), False)


def _ratio(row: Mapping[str, object], endpoint_id: str, marker_id: str) -> Censoring:
    ratio = _number(row, endpoint_id)
    if ratio is None:
        raise ValueError(f"{endpoint_id} has no recorded value to judge")
    numerator = _fraction(row, _column(_GROWN_REGION, marker_id))
    denominator = _fraction(row, _GROWN_REGION)
    if numerator is None or ring_median_at_clip(row, marker_id):
        return _BOTH
    if denominator is None or ring_median_at_clip(row, None):
        return _BOTH
    right = numerator > 0.0
    left = False
    if denominator > 0.0:
        # D' >= D > 0 with N fixed puts N / D' between 0 and N / D.
        left = ratio > 0.0
        right = right or ratio < 0.0
    return Censoring(right, left)


def _centerline(row: Mapping[str, object]) -> Censoring:
    return Censoring(_channel_clipped(row, None) is not False, False)


def censoring_for_cilium(row: Mapping[str, object], endpoint_id: str) -> Censoring:
    """Determine open intensity bounds per cilium. For maxima, means and totals any
    clipped pixel can matter. Medians require at least half and minima require all.
    Centerlines need evidence for the whole field.

    A clipped subtracted background can open both bounds. A clipped ratio denominator
    can move the ratio toward zero, so the open side depends on its sign. Treat
    unknown clipping conservatively. Contradictory evidence raises
    ClippingEvidenceError.
    """

    kind, scalar_id, marker_id = _readout(endpoint_id)
    if kind == "mask":
        return _mask(row, scalar_id, marker_id)
    if kind == "subtracted":
        return _subtracted(row, scalar_id, marker_id)
    if kind == "ratio":
        return _ratio(row, endpoint_id, marker_id)  # type: ignore[arg-type]
    return _centerline(row)


def clipped_share(row: Mapping[str, object], column: str) -> float | None:
    """The share of a region at the clip value recorded in ``column``.

    Parameters
    ----------
    row : Mapping[str, object]
        A per-cilium row.
    column : str
        A clipped-fraction column.

    Returns
    -------
    float or None
        The share in ``[0, 1]``; ``None`` when the cell is blank or absent.

    Raises
    ------
    ClippingEvidenceError
        For a cell that is not a finite number or a share outside ``[0, 1]``.
    """

    return _fraction(row, column)


def channel_clipping_judged(row: Mapping[str, object], marker_id: str | None) -> bool:
    """Whether the row records a verdict on the channel's clipping in its field.

    Parameters
    ----------
    row : Mapping[str, object]
        A per-cilium row.
    marker_id : str or None
        The marker; ``None`` for the cilium marker.

    Returns
    -------
    bool
        False when the table has no clip-value column for the channel or
        every clipped share is blank (the channel held too few distinct
        values to judge); True otherwise.

    Raises
    ------
    ClippingEvidenceError
        For malformed clipping cells, or a clipped share above zero beside a
        blank clip value.
    """

    return _channel_clipped(row, marker_id) is not None


def grown_region_clipped(row: Mapping[str, object], marker_id: str | None) -> bool:
    """Whether a channel's grown region holds a clipped pixel, or could not be judged.

    Parameters
    ----------
    row : Mapping[str, object]
        A per-cilium row.
    marker_id : str or None
        The marker; ``None`` for the cilium marker, whose columns are
        unsuffixed.

    Returns
    -------
    bool
        True when the grown-region fraction is above zero, or blank or absent:
        nothing is then known of the values it would have vouched for.

    Raises
    ------
    ClippingEvidenceError
        For a fraction outside ``[0, 1]`` or a cell that is not a finite
        number.
    """

    fraction = _fraction(row, _column(_GROWN_REGION, marker_id))
    return fraction is None or fraction > 0.0


CLIPPING_UNBOUNDED = "clipping_unbounded"
"""Why a test is withheld: clipping leaves some unit entering it unbounded."""


def is_unbounded(low: float | None, high: float | None) -> bool:
    """Check for an infinite clipping limit.

    Parameters
    ----------
    low, high : float | None
        Lower and upper clipping limits when available.

    Returns
    -------
    bool
        True if either limit is infinite. Missing limits do not count.
    """

    return (low is not None and math.isinf(low)) or (high is not None and math.isinf(high))


def mean_bounds(bounds) -> tuple[float, float] | None:
    """The mean of each side of ``(low, high)`` pairs.

    Parameters
    ----------
    bounds : iterable of tuple[float, float] or None
        Each unit's clipping bounds.

    Returns
    -------
    tuple[float, float] or None
        ``(mean of lows, mean of highs)``; ``None`` when there are no pairs or
        any pair or bound is ``None``.

    Notes
    -----
    A group's bounds are the means of its units' bounds, taken with
    ``numpy.mean`` as the statistics take the group's mean of its unit
    values, so a group whose bounds equal its values gets bounds equal to its
    mean. An infinite bound carries through to the mean on its own side.
    """

    pairs = tuple(bounds)
    if not pairs or any(pair is None or pair[0] is None or pair[1] is None for pair in pairs):
        return None
    return (
        float(np.mean([pair[0] for pair in pairs])),
        float(np.mean([pair[1] for pair in pairs])),
    )


def difference_bounds(
    reference: tuple[float, float], condition: tuple[float, float]
) -> tuple[float, float]:
    """The bounds on condition minus reference from each side's bounds.

    Parameters
    ----------
    reference, condition : tuple[float, float]
        Each group's ``(low, high)`` bounds.

    Returns
    -------
    tuple[float, float]
        Lower: the condition's lower bound minus the reference's upper bound;
        upper: the condition's upper bound minus the reference's lower bound.

    Notes
    -----
    Sharp when the two are bounded independently, which they are: their
    cilia are different cilia.
    """

    return condition[0] - reference[1], condition[1] - reference[0]


def unbounded_detail(replicates, withheld: str = "the difference is not tested") -> str:
    """The sentence a test withheld for clipping gives, naming the replicates.

    Parameters
    ----------
    replicates : iterable of str
        The unbounded units, at least one.
    withheld : str
        The sentence's last clause, saying which test is not run.

    Returns
    -------
    str
        The sentence.

    Raises
    ------
    ValueError
        If no replicate is named.
    """

    names = tuple(replicates)
    if not names:
        raise ValueError("an unbounded comparison names at least one replicate")
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    one = len(names) == 1
    return (
        f"Half or more of the cilia of {'replicate' if one else 'replicates'} {listed} are "
        f"clipped or could not be judged for clipping, so clipping leaves "
        f"{'its' if one else 'their'} median without a bound and {withheld}."
    )


__all__ = [
    "CLIPPING_UNBOUNDED",
    "Censoring",
    "ClippingEvidenceError",
    "censoring_for_cilium",
    "channel_clipping_judged",
    "clipped_share",
    "difference_bounds",
    "grown_region_clipped",
    "RING_FRACTION_ID",
    "ring_median_at_clip",
    "is_unbounded",
    "mean_bounds",
    "unbounded_detail",
]
