"""Column naming and cell accounting for the within-mask intensity reductions.

The reductions are taken over the pixels of one cilium's mask in one channel.
The segmentation channel's own keep their unsuffixed names
(``mean_intensity_within_mask_au`` and so on). A further marker measured
inside the same mask writes the same columns under ``<column>__<marker_id>``,
the suffix rule the scale-free scalars of a profiled marker already use.

Two of the columns are not reductions of the cilium's intensity but say how
far the others can be trusted: ``saturation_level_au`` is the value the
channel clips at in the field, found as a pile-up of pixels at the channel's
brightest value, and ``saturated_pixel_fraction_within_mask`` the share of
the mask's pixels sitting at it. A clipped pixel's true value is unknown and
at least the clip value, so every mean, sum and maximum over a mask with a
non-zero fraction is a lower bound. A channel that did not clip has no clip
value and a fraction of zero. Both are blank for a channel holding too few
distinct values to judge.

Each marker measured this way also writes one outcome per cilium, in
``within_mask__<marker_id>_status`` and ``within_mask__<marker_id>_reason_code``:
``ok`` when its channel was reduced over the mask, otherwise the input that
was missing (``missing_channel``) or the computation that failed. The mask
reductions need no centerline, so a cilium whose centerline could not be
traced still reports them; that is why they carry their own outcome and do
not share the one a marker profiled along the centerline writes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

WITHIN_MASK_INTENSITY_IDS: tuple[str, ...] = (
    "min_intensity_within_mask_au",
    "max_intensity_within_mask_au",
    "mean_intensity_within_mask_au",
    "median_intensity_within_mask_au",
    "std_intensity_within_mask_au",
    "integrated_intensity_au",
    "top_10pct_mean_intensity_au",
)
"""Reductions of the detector values inside the mask, in detector units."""

SATURATION_LEVEL_ID = "saturation_level_au"
SATURATED_FRACTION_ID = "saturated_pixel_fraction_within_mask"

WITHIN_MASK_SATURATION_IDS: tuple[str, ...] = (
    SATURATION_LEVEL_ID,
    SATURATED_FRACTION_ID,
)
"""The value the channel clips at and the share of the mask sitting at it.

The value is blank for a channel that did not clip, whose fraction is zero;
both are blank for a channel holding too few distinct values to judge.
"""

WITHIN_MASK_SCALAR_IDS: tuple[str, ...] = (
    *WITHIN_MASK_INTENSITY_IDS,
    *WITHIN_MASK_SATURATION_IDS,
)

WITHIN_MASK_SOURCE_QUANTITY = "intensity_within_mask"
"""The per-cilium quantity that reduces the segmentation channel over the mask."""

WITHIN_MASK_ROLE_KIND = "intensity_within_mask"
"""The channel-role kind that reduces a further marker over the mask."""

_SEPARATOR = "__"
_MARKER_OUTCOME_PREFIX = f"within_mask{_SEPARATOR}"


def _require_marker_id(marker_id: str) -> None:
    if not isinstance(marker_id, str) or not marker_id.strip():
        raise ValueError("marker_id must be non-empty text")


def within_mask_scalar_column(scalar_id: str, marker_id: str) -> str:
    """Return the per-cilium column carrying ``scalar_id`` for ``marker_id``."""

    if scalar_id not in WITHIN_MASK_SCALAR_IDS:
        raise ValueError(
            f"{scalar_id!r} is not a within-mask scalar; known: {WITHIN_MASK_SCALAR_IDS}"
        )
    _require_marker_id(marker_id)
    return f"{scalar_id}{_SEPARATOR}{marker_id}"


def parse_within_mask_scalar_column(column: str) -> tuple[str, str] | None:
    """Split a suffixed column into ``(scalar_id, marker_id)``, else ``None``."""

    if _SEPARATOR not in column:
        return None
    scalar_id, marker_id = column.split(_SEPARATOR, 1)
    if scalar_id not in WITHIN_MASK_SCALAR_IDS or not marker_id:
        return None
    return scalar_id, marker_id


def within_mask_status_column(marker_id: str) -> str:
    """Return the per-cilium column recording whether ``marker_id`` was reduced."""

    _require_marker_id(marker_id)
    return f"{_MARKER_OUTCOME_PREFIX}{marker_id}_status"


def within_mask_reason_column(marker_id: str) -> str:
    """Return the per-cilium column carrying why ``marker_id`` was not reduced."""

    _require_marker_id(marker_id)
    return f"{_MARKER_OUTCOME_PREFIX}{marker_id}_reason_code"


def within_mask_outcome_columns(marker_id: str) -> tuple[str, str]:
    """Return ``(status_column, reason_column)`` for one marker measured in the mask."""

    return within_mask_status_column(marker_id), within_mask_reason_column(marker_id)


def parse_within_mask_status_column(column: str) -> str | None:
    """Return the marker id a ``within_mask__<marker_id>_status`` column names."""

    suffix = "_status"
    if not column.startswith(_MARKER_OUTCOME_PREFIX) or not column.endswith(suffix):
        return None
    marker_id = column[len(_MARKER_OUTCOME_PREFIX) : -len(suffix)]
    return marker_id or None


def classify_within_mask_cell(
    cell: object,
    *,
    source_status: object,
    source_reason: object,
    channel_present: bool = True,
) -> tuple[str, str | None]:
    """Say what one marker-suffixed within-mask cell means as ``(status, reason)``.

    A finite number is a measured value. When the marker's channel was not in
    the sample, every cell is a missing channel. Any other blank takes the
    failure the marker's outcome columns record for the cilium. A blank cell
    on a cilium whose outcome is ``ok`` contradicts that outcome and is
    refused, as is a ``NaN``: an undefined reduction is written blank, never
    as a number.

    Accepts in-memory values (``float`` or ``None``) and CSV text alike.
    """

    if not channel_present:
        return "failed_input", "missing_channel"
    text = cell.strip() if isinstance(cell, str) else cell
    if text is not None and text != "":
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"within-mask cell {cell!r} must be a finite number or blank")
        return "ok", None
    status = str(source_status)
    reason = None if source_reason in (None, "") else str(source_reason)
    if status == "failed_input":
        return "failed_input", reason or "missing_required_input"
    if status == "failed_computation":
        return "failed_computation", reason or "estimator_failure"
    raise ValueError(
        f"within-mask cell is blank on a cilium whose marker outcome is {status!r}"
    )


def count_within_mask_outcomes(
    rows: Iterable[Mapping[str, object]],
    column: str,
    *,
    channel_present: bool = True,
) -> tuple[dict[str, int], dict[str, int]]:
    """Tally a marker-suffixed ``column`` over per-cilium rows.

    Returns ``(status_counts, reason_counts)``.
    """

    parsed = parse_within_mask_scalar_column(column)
    if parsed is None:
        raise ValueError(f"{column!r} is not a marker-suffixed within-mask column")
    status_column, reason_column = within_mask_outcome_columns(parsed[1])
    status_counts = {
        "ok": 0,
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
        "ineligible": 0,
    }
    reason_counts: dict[str, int] = {}
    for row in rows:
        status, reason = classify_within_mask_cell(
            row.get(column),
            source_status=row.get(status_column),
            source_reason=row.get(reason_column),
            channel_present=channel_present,
        )
        status_counts[status] += 1
        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return status_counts, reason_counts


__all__ = [
    "SATURATED_FRACTION_ID",
    "SATURATION_LEVEL_ID",
    "WITHIN_MASK_INTENSITY_IDS",
    "WITHIN_MASK_ROLE_KIND",
    "WITHIN_MASK_SATURATION_IDS",
    "WITHIN_MASK_SCALAR_IDS",
    "WITHIN_MASK_SOURCE_QUANTITY",
    "classify_within_mask_cell",
    "count_within_mask_outcomes",
    "parse_within_mask_scalar_column",
    "parse_within_mask_status_column",
    "within_mask_outcome_columns",
    "within_mask_reason_column",
    "within_mask_scalar_column",
    "within_mask_status_column",
]
