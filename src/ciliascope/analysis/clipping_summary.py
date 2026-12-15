"""How much of a measurement run's cilia each channel's clipping reaches.

A detector writes every count above the largest it can record as that value,
so a cilium whose mask holds a pixel at its channel's clip value has a true
total, mean and maximum at or above the recorded ones. Measurement writes,
per cilium and channel, the share of the mask at the clip value
(``saturated_pixel_fraction_within_mask``, suffixed ``__<marker_id>`` for a
declared marker) and the share of the grown region the background-subtracted
totals read (``saturated_pixel_fraction_grown_region``). This module reduces
those shares over a run, so the person who measured is told, while they can
still image again, which readouts clipping leaves as bounds. The counting
rules are in :func:`summarize_run_clipping`.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ciliascope.analysis.clipping import (
    channel_clipping_judged,
    censoring_for_cilium,
    clipped_share,
)
from ciliascope.contracts.background_subtracted_scalars import (
    RATIO_ID,
    parse_background_subtracted_column,
)
from ciliascope.contracts.experiment_metadata import ImageMetadata
from ciliascope.contracts.measurement_profile import EXCLUDED_BY_COLUMN
from ciliascope.contracts.within_mask_scalars import (
    SATURATED_FRACTION_ID,
    parse_within_mask_scalar_column,
)

PER_CILIUM_TABLE = "per_cilium.csv"
CILIUM_MARKER_ID_COLUMN = "image_channel_marker_id"
FIELD_COLUMN = "sample_id"
OUTLIER_STATUS_COLUMN = "outlier_status"

SummaryUnit = Literal["field", "replicate"]


@dataclass(frozen=True)
class ChannelClippingSummary:
    """How many of a run's counted cilia one channel's clipping reaches.

    Attributes
    ----------
    marker_id : str or None
        The channel's marker. For the cilium marker, whose columns are
        unsuffixed, it is read from ``image_channel_marker_id`` and is
        ``None`` unless the counted rows name exactly one marker there.
    is_cilium_marker : bool
        Whether this is the cilium marker's channel.
    judged_count : int
        Counted cilia whose mask share was recorded.
    clipped_count : int
        Judged cilia with a mask pixel at the clip value.
    half_clipped_count : int
        Judged cilia with half or more of the mask at the clip value.
    not_judged_count : int
        Counted cilia whose mask share is blank.
    """

    marker_id: str | None
    is_cilium_marker: bool
    judged_count: int
    clipped_count: int
    half_clipped_count: int
    not_judged_count: int


@dataclass(frozen=True)
class UnboundedRatioUnit:
    """A field or replicate whose median ratio clipping leaves without a bound.

    Attributes
    ----------
    name : str
        The field's ``sample_id`` or the replicate's label.
    larger : bool
        True when the true median could be any amount above the recorded one.
    smaller : bool
        True when it could be any amount below.
    judged : bool
        False when no open cilium of the unit had its clipping judged in both
        the marker's and the cilium marker's channel.
    """

    name: str
    larger: bool
    smaller: bool
    judged: bool


@dataclass(frozen=True)
class RatioClippingSummary:
    """Where one marker's ratio to the cilium marker has no bound.

    Attributes
    ----------
    marker_id : str
        The marker.
    unit_count : int
        Fields or replicates holding a counted cilium with a recorded ratio.
    unbounded : tuple[UnboundedRatioUnit, ...]
        Those whose median ratio is open on some side.
    """

    marker_id: str
    unit_count: int
    unbounded: tuple[UnboundedRatioUnit, ...]


@dataclass(frozen=True)
class RunClippingSummary:
    """A run's clipping per channel, and where ratios to the cilium marker have no bound.

    Attributes
    ----------
    channels : tuple[ChannelClippingSummary, ...]
        Every channel the table records a mask share for, the cilium marker
        first.
    unit : {"field", "replicate"}
        ``"replicate"`` when the run assigns replicates to its fields,
        otherwise ``"field"``.
    units : tuple[str, ...]
        Every field or replicate holding a counted cilium, in first-seen
        order.
    ratios : tuple[RatioClippingSummary, ...]
        One entry per marker whose ratio to the cilium marker the table
        records.
    """

    channels: tuple[ChannelClippingSummary, ...]
    unit: SummaryUnit
    units: tuple[str, ...]
    ratios: tuple[RatioClippingSummary, ...]


def replicate_labels(images: Iterable[ImageMetadata]) -> dict[str, str]:
    """Each field's replicate named with its condition, by ``sample_id``.

    Parameters
    ----------
    images : Iterable[ImageMetadata]
        The run's image metadata.

    Returns
    -------
    dict[str, str]
        ``sample_id`` to label. An image with no replicate is left out.

    Notes
    -----
    A replicate label is not unique across conditions: replicate 1 of one
    condition and replicate 1 of another are different cultures. The label
    therefore leads with the image's factor values joined by ``", "``, in the
    order of their keys (``"<value 1>, <value 2> replicate 1"``); an image
    with no factors is named by its replicate alone (``"replicate 1"``).
    """

    labels: dict[str, str] = {}
    for image in images:
        if image.replicate is None:
            continue
        condition = ", ".join(image.factors[key].value for key in sorted(image.factors))
        replicate = f"replicate {image.replicate.value}"
        labels[image.sample_id] = f"{condition} {replicate}" if condition else replicate
    return labels


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _mask_share_columns(columns: Iterable[str]) -> list[tuple[str, str | None]]:
    """``(column, marker_id)`` of each mask-share column, the cilium marker's (``None``) first."""

    found: list[tuple[str, str | None]] = []
    for column in columns:
        if column == SATURATED_FRACTION_ID:
            found.insert(0, (column, None))
            continue
        parsed = parse_within_mask_scalar_column(column)
        if parsed is not None and parsed[0] == SATURATED_FRACTION_ID:
            found.append((column, parsed[1]))
    return found


def _ratio_columns(columns: Iterable[str]) -> list[tuple[str, str]]:
    """``(column, marker_id)`` of each ratio-to-the-cilium-marker column."""

    found: list[tuple[str, str]] = []
    for column in columns:
        parsed = parse_background_subtracted_column(column)
        if parsed is not None and parsed[0] == RATIO_ID and parsed[1] is not None:
            found.append((column, parsed[1]))
    return found


def _cilium_marker_id(rows: list[Mapping[str, object]]) -> str | None:
    named = sorted({str(row.get(CILIUM_MARKER_ID_COLUMN) or "").strip() for row in rows} - {""})
    return named[0] if len(named) == 1 else None


def _ratio_summary(
    rows: list[Mapping[str, object]],
    column: str,
    marker_id: str,
    unit_of: Callable[[Mapping[str, object]], str],
) -> RatioClippingSummary:
    # Per unit: cilia with a recorded ratio, cilia open above, open below,
    # and whether an open cilium's clipping was judged in both channels.
    tallies: dict[str, list[int]] = {}
    judged_open: dict[str, bool] = {}
    for row in rows:
        if _blank(row.get(column)):
            continue
        name = unit_of(row)
        tally = tallies.setdefault(name, [0, 0, 0])
        censoring = censoring_for_cilium(row, column)
        tally[0] += 1
        tally[1] += censoring.right
        tally[2] += censoring.left
        if censoring.right or censoring.left:
            judged = channel_clipping_judged(row, marker_id) and channel_clipping_judged(
                row, None
            )
            judged_open[name] = judged_open.get(name, False) or judged
    unbounded = []
    for name, (count, right, left) in tallies.items():
        larger = 2 * right >= count and right > 0
        smaller = 2 * left >= count and left > 0
        if larger or smaller:
            unbounded.append(
                UnboundedRatioUnit(name, larger, smaller, judged_open.get(name, False))
            )
    return RatioClippingSummary(marker_id, len(tallies), tuple(unbounded))


def summarize_run_clipping(
    rows: Iterable[Mapping[str, object]],
    *,
    replicate_of: Mapping[str, str] | None = None,
) -> RunClippingSummary:
    """Count clipping among eligible cilia by channel. A median ratio is unbounded on a
    side when at least half the recorded ratios are open there. Group by replicate
    where assigned and keep other fields separate.
    """

    all_rows = [row for row in rows]
    outlier_policy_active = any(OUTLIER_STATUS_COLUMN in row for row in all_rows)
    counted = [
        row
        for row in all_rows
        if _blank(row.get(EXCLUDED_BY_COLUMN))
        and (not outlier_policy_active or row.get(OUTLIER_STATUS_COLUMN) == "ok")
    ]
    columns: list[str] = []
    for row in all_rows:
        columns.extend(column for column in row if column not in columns)

    channels = []
    for column, marker_id in _mask_share_columns(columns):
        judged = clipped = half = not_judged = 0
        for row in counted:
            share = clipped_share(row, column)
            if share is None:
                not_judged += 1
                continue
            judged += 1
            clipped += share > 0.0
            half += share >= 0.5
        channels.append(
            ChannelClippingSummary(
                marker_id=_cilium_marker_id(counted) if marker_id is None else marker_id,
                is_cilium_marker=marker_id is None,
                judged_count=judged,
                clipped_count=clipped,
                half_clipped_count=half,
                not_judged_count=not_judged,
            )
        )

    replicates = dict(replicate_of or {})
    unit: SummaryUnit = (
        "replicate"
        if any(replicates.get(str(row.get(FIELD_COLUMN))) for row in counted)
        else "field"
    )

    def unit_of(row: Mapping[str, object]) -> str:
        field = str(row.get(FIELD_COLUMN) or "")
        return (replicates.get(field) or field) if unit == "replicate" else field

    units = tuple(dict.fromkeys(unit_of(row) for row in counted))
    ratios = tuple(
        _ratio_summary(counted, column, marker_id, unit_of)
        for column, marker_id in _ratio_columns(columns)
    )
    return RunClippingSummary(
        channels=tuple(channels),
        unit=unit,
        units=units,
        ratios=ratios,
    )


def run_clipping_summary(
    run_dir: str | Path, *, replicate_of: Mapping[str, str] | None = None
) -> RunClippingSummary | None:
    """The clipping summary of the per-cilium table in ``run_dir``.

    Parameters
    ----------
    run_dir : str or Path
        A measurement run directory.
    replicate_of : Mapping[str, str] or None
        As for :func:`summarize_run_clipping`.

    Returns
    -------
    RunClippingSummary or None
        The summary of ``run_dir/per_cilium.csv``; ``None`` when that file
        does not exist.

    Raises
    ------
    ciliascope.analysis.clipping.ClippingEvidenceError
        As for :func:`summarize_run_clipping`.
    """

    path = Path(run_dir) / PER_CILIUM_TABLE
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return summarize_run_clipping(csv.DictReader(handle), replicate_of=replicate_of)


def _share_text(count: int, total: int) -> str:
    """``count`` of ``total`` as a whole percentage, never rounded to 0% or 100%."""

    percent = 100.0 * count / total
    if 0 < percent < 1:
        return "under 1%"
    if 99 < percent < 100:
        return "over 99%"
    return f"{percent:.0f}%"


def _listed(names: tuple[str, ...]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


MEANING_SENTENCE = (
    "In a clipped cilium the total, mean and maximum intensity are lower bounds; its "
    "mask median stays exact while under half of the mask is clipped."
)
"""What a clipped cilium's readouts are, said once after the channels' counts."""


def _where(unit: SummaryUnit, names: tuple[str, ...], total: int) -> str:
    """Where a ratio has no bound: the fields or replicates by name, or a count of them."""

    if total == 1:
        return "in this image" if unit == "field" else f"in {names[0]}"
    if len(names) > 3:
        return f"in {len(names)} of {total} {unit}s"
    if unit == "replicate":
        # A replicate's label already says "replicate".
        return f"in {_listed(names)}"
    return f"in field {names[0]}" if len(names) == 1 else f"in fields {_listed(names)}"


def _ratio_sentence(
    ratio: RatioClippingSummary, unit: SummaryUnit, name: str, cilium_name: str
) -> str:
    where = _where(unit, tuple(item.name for item in ratio.unbounded), ratio.unit_count)
    lead = f"Ratios of {name} to {cilium_name} cannot be bounded {where}"
    judged = [item for item in ratio.unbounded if item.judged]
    if not judged:
        return f"{lead}: clipping could not be judged in half or more of their cilia."
    # Units grouped by the side they are open on, so a few open both ways do
    # not make every unit read as open both ways.
    by_direction: dict[str, list[str]] = {}
    for item in judged:
        direction = (
            "larger or smaller" if item.larger and item.smaller
            else ("larger" if item.larger else "smaller")
        )
        by_direction.setdefault(direction, []).append(item.name)
    if len(by_direction) == 1:
        (directions,) = by_direction
    else:
        named = len(ratio.unbounded) <= 3
        directions = " and ".join(
            f"{direction} in {_listed(tuple(names)) if named else len(names)}"
            for direction in ("smaller", "larger", "larger or smaller")
            if (names := by_direction.get(direction))
        )
    sentence = (
        f"{lead}: clipping leaves half or more of their cilia's ratios free to be any "
        f"amount {directions}"
    )
    if len(judged) < len(ratio.unbounded):
        sentence += ", or could not be judged"
    return sentence + "."


def clipping_notice_sentences(
    summary: RunClippingSummary, display_name: Callable[[str], str]
) -> tuple[str, ...]:
    """The notices a person reads after the run.

    Parameters
    ----------
    summary : RunClippingSummary
        The run's clipping summary.
    display_name : Callable[[str], str]
        Turns a marker id into the name the person knows the stain by.

    Returns
    -------
    tuple[str, ...]
        One sentence per channel with a clipped or unjudged counted cilium
        (its counts), then :data:`MEANING_SENTENCE` when any cilium is
        clipped, then, per marker with an unbounded ratio, the fields or
        replicates where its ratio to the cilium marker has no bound and
        which way the true ratios could lie.
    """

    sentences: list[str] = []
    cilium_name = "the cilium marker"
    any_clipped = False
    for channel in summary.channels:
        if channel.marker_id is None:
            name = "The cilium marker"
        else:
            name = display_name(channel.marker_id)
            if channel.is_cilium_marker:
                cilium_name = name
                name = f"{name} (the cilium marker)"
        parts: list[str] = []
        if channel.clipped_count:
            any_clipped = True
            judged = channel.judged_count
            sentence = (
                f"{name}: {_share_text(channel.clipped_count, judged)} of cilia "
                f"({channel.clipped_count} of {judged}) reach the detector's clip value"
            )
            if channel.half_clipped_count:
                sentence += (
                    f"; in {_share_text(channel.half_clipped_count, judged)} "
                    f"({channel.half_clipped_count}) half or more of the mask is clipped"
                )
            parts.append(sentence + ".")
        if channel.not_judged_count:
            cilia = "cilium" if channel.not_judged_count == 1 else "cilia"
            lead = "Clipping" if parts else f"{name}: clipping"
            parts.append(
                f"{lead} could not be judged in {channel.not_judged_count} {cilia}, whose "
                "images hold too few distinct values in this channel."
            )
        if parts:
            sentences.append(" ".join(parts))
    if any_clipped:
        sentences.append(MEANING_SENTENCE)
    for ratio in summary.ratios:
        if ratio.unbounded:
            sentences.append(
                _ratio_sentence(ratio, summary.unit, display_name(ratio.marker_id), cilium_name)
            )
    return tuple(sentences)


__all__ = [
    "MEANING_SENTENCE",
    "ChannelClippingSummary",
    "RatioClippingSummary",
    "RunClippingSummary",
    "UnboundedRatioUnit",
    "clipping_notice_sentences",
    "replicate_labels",
    "run_clipping_summary",
    "summarize_run_clipping",
]
