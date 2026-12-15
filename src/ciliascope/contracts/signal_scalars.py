"""Column naming and cell accounting for the scale-free intensity scalars.

The segmentation channel's own scalars keep their unsuffixed names
(``tip_to_base_ratio`` and so on). A further marker profiled along the same
centerline writes the same scalars under ``<scalar>__<marker_id>``.
The separator is a double underscore because marker ids use single hyphens
and single underscores never appear in them.

Five of the six are ratios of intensities with the cilium's local background
subtracted: the tip-to-base ratio, the end disparity, and the three
end-enrichment ratios, which set the tip window and the base window against
the shaft between them and the tip window against the neck window just
proximal to it. Each channel also writes the four region values those three
ratios are built from (:data:`END_ENRICHMENT_REGION_IDS`) and one column,
``end_enrichment_reason_code``, saying why a cilium has no such ratio: no
local background, a base the specimen did not determine, a centerline
shorter than four end windows, a shaft holding no sample, or a region at or
below background. A marker's copies of those five columns carry the same
``__<marker_id>`` suffix.

Each bound marker also writes one outcome per cilium, in
``signal__<marker_id>_status`` and ``signal__<marker_id>_reason_code``, with
the same status and reason vocabulary the per-quantity columns use: ``ok``
when its channel was profiled along the cilium, otherwise the input that was
missing (``missing_channel``, ``missing_path``) or the computation that
failed. A blank marker cell is therefore never ambiguous between an absent
channel, a failed reduction, and a value that is undefined for the cilium.

What a scalar cell means is read from the cell together with the row's base
designation and the status of whatever sampled its centerline: the
``intensity_profile`` quantity for the segmentation channel's own columns,
the marker's outcome columns for a marker-suffixed one. One rule, here,
serves both the summary written with a run and the recount the run manifest
performs on the published table.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from ciliascope.contracts.measurement_profile import FALLBACK_BASE_DESIGNATION_SOURCE

END_ENRICHMENT_RATIO_IDS: tuple[str, ...] = (
    "tip_to_shaft_ratio",
    "base_to_shaft_ratio",
    "tip_to_neck_ratio",
)
"""The tip and base windows over the shaft, and the tip window over the neck."""

END_ENRICHMENT_REGION_IDS: tuple[str, ...] = (
    "base_window_mean_subtracted_au",
    "shaft_median_subtracted_au",
    "neck_window_mean_subtracted_au",
    "tip_window_mean_subtracted_au",
)
"""The background-subtracted region values the end-enrichment ratios divide."""

END_ENRICHMENT_REASON_COLUMN = "end_enrichment_reason_code"
"""The per-cilium column saying why a channel's background-subtracted ratios are blank."""

NO_BACKGROUND_REASON = "local_background_unavailable"
NOT_ABOVE_BACKGROUND_REASON = "signal_not_above_background"
NO_SAMPLED_PATH_REASON = "missing_path"

END_ENRICHMENT_REASON_CODES: tuple[str, ...] = (
    NO_BACKGROUND_REASON,
    "orientation_unavailable",
    "shorter_than_four_end_windows",
    "shaft_not_sampled",
    NOT_ABOVE_BACKGROUND_REASON,
    NO_SAMPLED_PATH_REASON,
)
"""Every value ``end_enrichment_reason_code`` takes.

The first five come from the reducer. ``missing_path`` is written when a
profile arrived without the positions of its samples, so no window could be
placed on it.
"""

BACKGROUND_SUBTRACTED_RATIO_IDS: tuple[str, ...] = (
    "tip_to_base_ratio",
    "intensity_end_disparity_ratio",
    *END_ENRICHMENT_RATIO_IDS,
)
"""The scalars whose numerator and denominator have the local background taken off."""

SIGNAL_SCALAR_IDS: tuple[str, ...] = (
    "tip_to_base_ratio",
    "intensity_end_disparity_ratio",
    "intensity_cv",
    *END_ENRICHMENT_RATIO_IDS,
)
"""Within-cilium intensity descriptors that do not depend on detector gain."""

_END_ENRICHMENT_COMPANION_IDS = (*END_ENRICHMENT_REGION_IDS, END_ENRICHMENT_REASON_COLUMN)

SIGNAL_COLUMN_SEPARATOR = "__"

SIGNAL_SCALAR_SOURCE_QUANTITY = "intensity_profile"
"""The per-cilium quantity whose status columns say whether a centerline was sampled."""

BASE_SOURCE_COLUMN = "base_designation_source"
"""The per-cilium column recording how the cilium's base was designated."""

_MARKER_OUTCOME_PREFIX = f"signal{SIGNAL_COLUMN_SEPARATOR}"


def _require_marker_id(marker_id: str) -> None:
    if not isinstance(marker_id, str) or not marker_id.strip():
        raise ValueError("marker_id must be non-empty text")


def signal_scalar_column(scalar_id: str, marker_id: str) -> str:
    """Return the per-cilium column carrying ``scalar_id`` for ``marker_id``."""

    if scalar_id not in SIGNAL_SCALAR_IDS:
        raise ValueError(f"{scalar_id!r} is not a signal scalar; known: {SIGNAL_SCALAR_IDS}")
    _require_marker_id(marker_id)
    return f"{scalar_id}{SIGNAL_COLUMN_SEPARATOR}{marker_id}"


def end_enrichment_column(column_id: str, marker_id: str) -> str:
    """Return a marker's copy of an end-enrichment region or reason column."""

    if column_id not in _END_ENRICHMENT_COMPANION_IDS:
        raise ValueError(
            f"{column_id!r} is not an end-enrichment region or reason column; "
            f"known: {_END_ENRICHMENT_COMPANION_IDS}"
        )
    _require_marker_id(marker_id)
    return f"{column_id}{SIGNAL_COLUMN_SEPARATOR}{marker_id}"


def end_enrichment_reason_column(column: str) -> str:
    """Return the reason column a scalar cell in ``column`` is read with.

    The segmentation channel's own column for an unsuffixed scalar, the
    marker's for a marker-suffixed one.
    """

    parsed = parse_signal_scalar_column(column)
    if parsed is not None:
        return end_enrichment_column(END_ENRICHMENT_REASON_COLUMN, parsed[1])
    return END_ENRICHMENT_REASON_COLUMN


def signal_status_column(marker_id: str) -> str:
    """Return the per-cilium column recording whether ``marker_id`` was profiled."""

    _require_marker_id(marker_id)
    return f"{_MARKER_OUTCOME_PREFIX}{marker_id}_status"


def signal_reason_column(marker_id: str) -> str:
    """Return the per-cilium column carrying the reason ``marker_id`` was not profiled."""

    _require_marker_id(marker_id)
    return f"{_MARKER_OUTCOME_PREFIX}{marker_id}_reason_code"


def signal_outcome_columns(marker_id: str) -> tuple[str, str]:
    """Return ``(status_column, reason_column)`` for one bound marker."""

    return signal_status_column(marker_id), signal_reason_column(marker_id)


def parse_signal_status_column(column: str) -> str | None:
    """Return the marker id a ``signal__<marker_id>_status`` column names, else ``None``."""

    suffix = "_status"
    if not column.startswith(_MARKER_OUTCOME_PREFIX) or not column.endswith(suffix):
        return None
    marker_id = column[len(_MARKER_OUTCOME_PREFIX) : -len(suffix)]
    return marker_id or None


def parse_signal_scalar_column(column: str) -> tuple[str, str] | None:
    """Split a suffixed column into ``(scalar_id, marker_id)``, else ``None``."""

    if SIGNAL_COLUMN_SEPARATOR not in column:
        return None
    scalar_id, marker_id = column.split(SIGNAL_COLUMN_SEPARATOR, 1)
    if scalar_id not in SIGNAL_SCALAR_IDS or not marker_id:
        return None
    return scalar_id, marker_id


def signal_source_columns(column: str) -> tuple[str, str]:
    """Return the status and reason columns a scalar cell in ``column`` is read against.

    An unsuffixed column was sampled by the ``intensity_profile`` quantity; a
    marker-suffixed one by its marker's own profiling, whose outcome columns
    say whether it ran.
    """

    parsed = parse_signal_scalar_column(column)
    if parsed is not None:
        return signal_outcome_columns(parsed[1])
    return (
        f"{SIGNAL_SCALAR_SOURCE_QUANTITY}_status",
        f"{SIGNAL_SCALAR_SOURCE_QUANTITY}_reason_code",
    )


def classify_signal_scalar_cell(
    cell: object,
    *,
    scalar_id: str,
    base_source: object,
    source_status: object,
    source_reason: object,
    end_enrichment_reason: object = None,
    channel_present: bool = True,
) -> tuple[str, str | None]:
    """Say what one per-cilium signal scalar cell means as ``(status, reason)``.

    A finite number is a measured value. When the marker's channel was not in
    the sample at all, every cell is a missing channel. Otherwise a blank cell
    is read against the row's base designation: the tip-to-base ratio is
    undefined for a cilium whose base was never established, and the
    end-disparity ratio is undefined for one whose base was, so each of those
    is a cilium outside the scalar's scope rather than a failure. A blank cell
    with no such explanation inherits the failure of whatever sampled the
    centerline (``source_status`` and ``source_reason``: the intensity-profile
    quantity for an unsuffixed column, the marker's outcome columns for a
    suffixed one).

    A centerline that was sampled leaves a cell blank only where the scalar
    is undefined for the cilium. The coefficient of variation is undefined
    for a zero-mean profile, recorded as a missing defining input. A ratio of
    background-subtracted intensities is read with ``end_enrichment_reason``,
    the channel's ``end_enrichment_reason_code`` cell: a profile that came
    without its sample positions is a missing path; a cilium with no local
    background is outside every such ratio's scope; an end-enrichment ratio
    is also outside its scope for the reason that cell gives (a base the
    specimen did not determine, a centerline shorter than four end windows, a
    shaft holding no sample); and a blank that none of these explains is a
    ratio whose numerator or denominator is at or below background.

    Accepts in-memory values (``float`` or ``None``) and CSV text alike. A
    ``NaN`` is refused: an undefined scalar is written blank, never as a
    number. An ``end_enrichment_reason`` outside
    :data:`END_ENRICHMENT_REASON_CODES` is refused.
    """

    if scalar_id not in SIGNAL_SCALAR_IDS:
        raise ValueError(f"{scalar_id!r} is not a signal scalar; known: {SIGNAL_SCALAR_IDS}")
    if not channel_present:
        return "failed_input", "missing_channel"
    text = cell.strip() if isinstance(cell, str) else cell
    if text is not None and text != "":
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"signal scalar cell {cell!r} must be a finite number or blank")
        return "ok", None
    base = None if base_source in (None, "") else str(base_source)
    if scalar_id == "tip_to_base_ratio" and base == FALLBACK_BASE_DESIGNATION_SOURCE:
        return "ineligible", "orientation_unavailable"
    if scalar_id == "intensity_end_disparity_ratio" and base not in (
        None,
        FALLBACK_BASE_DESIGNATION_SOURCE,
    ):
        return "ineligible", "orientation_determined"
    status = str(source_status)
    reason = None if source_reason in (None, "") else str(source_reason)
    if status == "failed_input" and reason is not None:
        return "failed_input", reason
    if status == "failed_computation":
        return "failed_computation", reason or "estimator_failure"
    if status != "ok" or scalar_id not in BACKGROUND_SUBTRACTED_RATIO_IDS:
        return "failed_input", "missing_required_input"
    enrichment = None if end_enrichment_reason in (None, "") else str(end_enrichment_reason)
    if enrichment is not None and enrichment not in END_ENRICHMENT_REASON_CODES:
        raise ValueError(
            f"end-enrichment reason {enrichment!r} is not one of {END_ENRICHMENT_REASON_CODES}"
        )
    if enrichment == NO_SAMPLED_PATH_REASON:
        return "failed_input", NO_SAMPLED_PATH_REASON
    if enrichment == NO_BACKGROUND_REASON:
        return "ineligible", NO_BACKGROUND_REASON
    if scalar_id in END_ENRICHMENT_RATIO_IDS and enrichment is not None:
        return "ineligible", enrichment
    return "ineligible", NOT_ABOVE_BACKGROUND_REASON


def count_signal_scalar_outcomes(
    rows: Iterable[Mapping[str, object]],
    column: str,
    *,
    channel_present: bool = True,
) -> tuple[dict[str, int], dict[str, int]]:
    """Tally ``column`` over per-cilium rows as ``(status_counts, reason_counts)``."""

    status_column, reason_column = signal_source_columns(column)
    enrichment_column = end_enrichment_reason_column(column)
    parsed = parse_signal_scalar_column(column)
    scalar_id = column if parsed is None else parsed[0]
    status_counts = {
        "ok": 0,
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
        "ineligible": 0,
    }
    reason_counts: dict[str, int] = {}
    for row in rows:
        status, reason = classify_signal_scalar_cell(
            row.get(column),
            scalar_id=scalar_id,
            base_source=row.get(BASE_SOURCE_COLUMN),
            source_status=row.get(status_column),
            source_reason=row.get(reason_column),
            end_enrichment_reason=row.get(enrichment_column),
            channel_present=channel_present,
        )
        status_counts[status] += 1
        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return status_counts, reason_counts


__all__ = [
    "BACKGROUND_SUBTRACTED_RATIO_IDS",
    "BASE_SOURCE_COLUMN",
    "END_ENRICHMENT_RATIO_IDS",
    "END_ENRICHMENT_REASON_CODES",
    "END_ENRICHMENT_REASON_COLUMN",
    "END_ENRICHMENT_REGION_IDS",
    "NOT_ABOVE_BACKGROUND_REASON",
    "NO_BACKGROUND_REASON",
    "NO_SAMPLED_PATH_REASON",
    "SIGNAL_COLUMN_SEPARATOR",
    "SIGNAL_SCALAR_IDS",
    "SIGNAL_SCALAR_SOURCE_QUANTITY",
    "classify_signal_scalar_cell",
    "count_signal_scalar_outcomes",
    "end_enrichment_column",
    "end_enrichment_reason_column",
    "parse_signal_scalar_column",
    "parse_signal_status_column",
    "signal_outcome_columns",
    "signal_reason_column",
    "signal_scalar_column",
    "signal_source_columns",
    "signal_status_column",
]
