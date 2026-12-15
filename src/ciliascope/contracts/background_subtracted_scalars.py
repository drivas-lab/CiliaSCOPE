"""Column naming and cell accounting for the background-subtracted intensities.

For each cilium and each measured channel a local background is taken from
a ring of pixels around the cilium, and the cilium's intensities are
reported with it subtracted
(:mod:`ciliascope.numerics.intensity.local_background` states the regions
and statistics in full). The segmentation channel's columns are unsuffixed;
a declared signal marker writes the same columns under
``<column>__<marker_id>``, the suffix rule the within-mask reductions use.

The columns fall in three groups.

* **Subtracted intensities**, offered for comparison between conditions:
  the grown region's total with the background taken off, that total per
  micrometre of cilium length, and the in-mask mean, median and maximum
  each minus the background. For a signal marker, also the ratio of its
  subtracted total to the segmentation channel's over the same grown
  region, ``total_subtracted_ratio_to_cilium_marker__<marker_id>``, equal
  to the ratio of the two channels' grown-region means.
* **The raw grown-region total**, in detector units with no background
  taken off, written for a reader who wants to subtract a background of
  their own.
* **Quality columns**, which say how far the others can be trusted and are
  not compared: the background median, its MAD and standard error and the
  ring's pixel count, the grown region's pixel count, the share of each
  region lost off the image edge, and the shares of the grown region and of
  the ring at the channel's clip value.

Outcomes. A signal marker records one outcome per cilium for its scalars in
``background__<marker_id>_status`` / ``_reason_code`` and one for its binned
profile in ``binned_profile__<marker_id>_status`` / ``_reason_code``. The
segmentation channel's scalars carry the per-quantity status columns of
``background_subtracted_intensity``; its binned profile, which also needs a
centerline and a base the specimen determined, carries
``binned_profile_status`` / ``binned_profile_reason_code``. An empty ring is
``failed_computation`` with reason ``ring_empty``: the raw total, the counts
and the edge fractions are still written, and every value needing the
background is blank.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

BACKGROUND_SUBTRACTED_QUANTITY = "background_subtracted_intensity"
"""The per-cilium quantity measuring the segmentation channel's local background."""

BACKGROUND_SUBTRACTED_ROLE_KIND = "background_subtracted_intensity"
"""The channel-role kind measuring a declared marker's local background."""

BACKGROUND_PARAMETER_KEYS: tuple[str, ...] = (
    "growth_um",
    "ring_gap_um",
    "ring_width_um",
    "bin_um",
)
"""The four lengths, in micrometres, that fix the grown region, ring and bins."""

PER_UM_ID = "total_intensity_subtracted_per_um_au_per_um"
SUBTRACTED_TOTAL_ID = "total_intensity_grown_region_subtracted_au"
RATIO_ID = "total_subtracted_ratio_to_cilium_marker"

SUBTRACTED_INTENSITY_IDS: tuple[str, ...] = (
    SUBTRACTED_TOTAL_ID,
    PER_UM_ID,
    "mean_intensity_within_mask_subtracted_au",
    "median_intensity_within_mask_subtracted_au",
    "max_intensity_within_mask_subtracted_au",
)
"""The background-subtracted intensities of one channel, offered for comparison."""

GROWN_REGION_TOTAL_ID = "total_intensity_grown_region_au"

BACKGROUND_QUALITY_IDS: tuple[str, ...] = (
    "background_median_au",
    "background_mad_au",
    "background_pixel_count",
    "background_median_standard_error_au",
    "background_ring_edge_lost_fraction",
    "grown_region_pixel_count",
    "grown_region_edge_lost_fraction",
    "saturated_pixel_fraction_grown_region",
    "saturated_pixel_fraction_background_ring",
)
"""The columns saying how far the subtracted intensities can be trusted."""

BACKGROUND_SUBTRACTED_SCALAR_IDS: tuple[str, ...] = (
    "background_median_au",
    "background_mad_au",
    "background_pixel_count",
    "background_median_standard_error_au",
    "background_ring_edge_lost_fraction",
    "grown_region_pixel_count",
    "grown_region_edge_lost_fraction",
    GROWN_REGION_TOTAL_ID,
    SUBTRACTED_TOTAL_ID,
    PER_UM_ID,
    "mean_intensity_within_mask_subtracted_au",
    "median_intensity_within_mask_subtracted_au",
    "max_intensity_within_mask_subtracted_au",
    "saturated_pixel_fraction_grown_region",
    "saturated_pixel_fraction_background_ring",
)
"""Every per-cilium column one channel writes, in table order."""

BINNED_PROFILE_MEASUREMENT_IDS: tuple[str, ...] = (
    "bin_pixel_count",
    "bin_span_um",
    "binned_total_au",
    "binned_total_subtracted_au",
    "binned_mean_au",
    "binned_mean_subtracted_au",
)
"""The ``measurement_id`` values of one bin's long-form profile rows."""

SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS: tuple[str, str] = (
    "binned_profile_status",
    "binned_profile_reason_code",
)
"""Where the segmentation channel's binned profile records its outcome."""

_SEPARATOR = "__"
_BACKGROUND_PREFIX = f"background{_SEPARATOR}"
_BINNED_PREFIX = f"binned_profile{_SEPARATOR}"


def _require_marker_id(marker_id: str) -> None:
    if not isinstance(marker_id, str) or not marker_id.strip():
        raise ValueError("marker_id must be non-empty text")


def background_subtracted_column(scalar_id: str, marker_id: str) -> str:
    """Return the per-cilium column carrying ``scalar_id`` for ``marker_id``."""

    if scalar_id not in BACKGROUND_SUBTRACTED_SCALAR_IDS and scalar_id != RATIO_ID:
        raise ValueError(
            f"{scalar_id!r} is not a background-subtracted scalar; known: "
            f"{(*BACKGROUND_SUBTRACTED_SCALAR_IDS, RATIO_ID)}"
        )
    _require_marker_id(marker_id)
    return f"{scalar_id}{_SEPARATOR}{marker_id}"


def ratio_column(marker_id: str) -> str:
    """Return the column holding ``marker_id``'s subtracted total over the cilium marker's."""

    return background_subtracted_column(RATIO_ID, marker_id)


def parse_background_subtracted_column(column: str) -> tuple[str, str] | None:
    """Split a suffixed column into ``(scalar_id, marker_id)``, else ``None``.

    The ratio column parses to ``(RATIO_ID, marker_id)``.
    """

    if _SEPARATOR not in column:
        return None
    scalar_id, marker_id = column.split(_SEPARATOR, 1)
    if not marker_id:
        return None
    if scalar_id not in BACKGROUND_SUBTRACTED_SCALAR_IDS and scalar_id != RATIO_ID:
        return None
    return scalar_id, marker_id


def is_background_subtracted_endpoint(column: str) -> bool:
    """Whether ``column`` is a subtracted intensity or a ratio offered for comparison."""

    if column in SUBTRACTED_INTENSITY_IDS:
        return True
    parsed = parse_background_subtracted_column(column)
    return parsed is not None and (parsed[0] in SUBTRACTED_INTENSITY_IDS or parsed[0] == RATIO_ID)


def background_outcome_columns(marker_id: str) -> tuple[str, str]:
    """``(status, reason)`` columns of ``marker_id``'s background-subtracted scalars."""

    _require_marker_id(marker_id)
    return (
        f"{_BACKGROUND_PREFIX}{marker_id}_status",
        f"{_BACKGROUND_PREFIX}{marker_id}_reason_code",
    )


def binned_profile_outcome_columns(marker_id: str | None) -> tuple[str, str]:
    """``(status, reason)`` columns of one channel's binned profile.

    ``None`` names the segmentation channel.
    """

    if marker_id is None:
        return SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS
    _require_marker_id(marker_id)
    return (
        f"{_BINNED_PREFIX}{marker_id}_status",
        f"{_BINNED_PREFIX}{marker_id}_reason_code",
    )


def parse_background_outcome_status_column(column: str) -> str | None:
    """The marker a ``background__<m>_status`` or ``binned_profile__<m>_status`` column names."""

    suffix = "_status"
    if not column.endswith(suffix):
        return None
    for prefix in (_BACKGROUND_PREFIX, _BINNED_PREFIX):
        if column.startswith(prefix):
            marker_id = column[len(prefix) : -len(suffix)]
            return marker_id or None
    return None


def source_outcome_columns(column: str) -> tuple[str, str] | None:
    """The ``(status, reason)`` columns whose outcome a blank cell of ``column`` takes.

    The segmentation channel's columns take the quantity's status; a marker's
    take its background outcome, and its ratio its background outcome first.
    """

    if column in BACKGROUND_SUBTRACTED_SCALAR_IDS:
        return (
            f"{BACKGROUND_SUBTRACTED_QUANTITY}_status",
            f"{BACKGROUND_SUBTRACTED_QUANTITY}_reason_code",
        )
    parsed = parse_background_subtracted_column(column)
    if parsed is None:
        return None
    return background_outcome_columns(parsed[1])


def _number(cell: object, column: str) -> float | None:
    text = cell.strip() if isinstance(cell, str) else cell
    if text is None or text == "":
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{column} cell {cell!r} must be a finite number or blank")
    return value


def _failure(status: object, reason: object) -> tuple[str, str] | None:
    """A recorded non-ok outcome as ``(status, reason)``, else ``None``."""

    text = str(status) if status is not None else ""
    reason_text = None if reason in (None, "") else str(reason)
    if text in ("", "ok"):
        return None
    if text == "failed_input":
        return "failed_input", reason_text or "missing_required_input"
    if text == "failed_computation":
        return "failed_computation", reason_text or "estimator_failure"
    if text == "skipped":
        return "skipped", reason_text or "not_requested"
    raise ValueError(f"unknown measurement status {text!r}")


def classify_background_subtracted_cell(
    row: Mapping[str, object],
    column: str,
    *,
    channel_present: bool = True,
) -> tuple[str, str | None]:
    """Say what one cell of a subtracted intensity or ratio means as ``(status, reason)``.

    A finite number is a measured value; a ``NaN`` is refused, since an
    undefined value is written blank. A blank cell takes, in order:

    * ``missing_channel`` when the marker's channel was not in the sample;
    * the failure its channel's background outcome records;
    * for the per-micrometre total, the failure the length records, or
      ``non_positive_denominator`` when the length is not positive;
    * for the ratio, the failure the segmentation channel's background
      records, or ``non_positive_denominator`` when the segmentation
      channel's subtracted total is zero or negative.

    A blank cell no recorded outcome explains contradicts the row and is
    refused. Accepts in-memory values (``float`` or ``None``) and CSV text.
    """

    if column not in BACKGROUND_SUBTRACTED_SCALAR_IDS and parse_background_subtracted_column(
        column
    ) is None:
        raise ValueError(f"{column!r} is not a background-subtracted column")
    if _number(row.get(column), column) is not None:
        return "ok", None
    parsed = parse_background_subtracted_column(column)
    if parsed is not None and not channel_present:
        return "failed_input", "missing_channel"
    status_column, reason_column = source_outcome_columns(column)  # type: ignore[misc]
    failure = _failure(row.get(status_column), row.get(reason_column))
    if failure is not None:
        return failure
    scalar_id = column if parsed is None else parsed[0]
    if scalar_id == PER_UM_ID:
        failure = _failure(row.get("length_status"), row.get("length_reason_code"))
        if failure is not None:
            return failure
        length = _number(row.get("length_um"), "length_um")
        if length is not None and length <= 0.0:
            return "failed_computation", "non_positive_denominator"
    if scalar_id == RATIO_ID:
        status_column, reason_column = source_outcome_columns(SUBTRACTED_TOTAL_ID)  # type: ignore[misc]
        failure = _failure(row.get(status_column), row.get(reason_column))
        if failure is not None:
            return failure
        denominator = _number(row.get(SUBTRACTED_TOTAL_ID), SUBTRACTED_TOTAL_ID)
        if denominator is not None and denominator <= 0.0:
            return "failed_computation", "non_positive_denominator"
    raise ValueError(
        f"{column} cell is blank on a cilium whose recorded outcomes do not explain it"
    )


def count_background_subtracted_outcomes(
    rows: Iterable[Mapping[str, object]],
    column: str,
    *,
    channel_present: bool = True,
) -> tuple[dict[str, int], dict[str, int]]:
    """Tally one subtracted-intensity or ratio column over per-cilium rows.

    Returns ``(status_counts, reason_counts)``.
    """

    status_counts = {
        "ok": 0,
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
        "ineligible": 0,
    }
    reason_counts: dict[str, int] = {}
    for row in rows:
        status, reason = classify_background_subtracted_cell(
            row, column, channel_present=channel_present
        )
        status_counts[status] += 1
        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return status_counts, reason_counts


__all__ = [
    "BACKGROUND_PARAMETER_KEYS",
    "BACKGROUND_QUALITY_IDS",
    "BACKGROUND_SUBTRACTED_QUANTITY",
    "BACKGROUND_SUBTRACTED_ROLE_KIND",
    "BACKGROUND_SUBTRACTED_SCALAR_IDS",
    "BINNED_PROFILE_MEASUREMENT_IDS",
    "GROWN_REGION_TOTAL_ID",
    "PER_UM_ID",
    "RATIO_ID",
    "SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS",
    "SUBTRACTED_INTENSITY_IDS",
    "SUBTRACTED_TOTAL_ID",
    "background_outcome_columns",
    "background_subtracted_column",
    "binned_profile_outcome_columns",
    "classify_background_subtracted_cell",
    "count_background_subtracted_outcomes",
    "is_background_subtracted_endpoint",
    "parse_background_outcome_status_column",
    "parse_background_subtracted_column",
    "ratio_column",
    "source_outcome_columns",
]
