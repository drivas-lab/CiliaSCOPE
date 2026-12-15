"""Headless CSV reader and column-classification policy for measurement output
directories.

Derives column roles from the written CSV header and estimator registry rather than
hardcoded allowlists.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ciliascope.io.folder_run_layout import RUN_RECORD_NAME
from ciliascope.io.yaml_files import read_yaml, read_yaml_mapping_or_none
from ciliascope.name_lists import some_names
from ciliascope.contracts.measurement_output import (
    BASE_DESIGNATION_SOURCE_COLUMN,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
)
from ciliascope.contracts.measurement_run import TableVersionNotRead
from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    BASE_DESIGNATION_SOURCES,
    EXCLUDED_BY_COLUMN,
    OUTLIER_STATUS_COLUMN,
)
from ciliascope.contracts.signal_scalars import (
    parse_signal_scalar_column,
    parse_signal_status_column,
    signal_status_column,
)
from ciliascope.contracts.background_subtracted_scalars import (
    SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS,
    background_outcome_columns,
    parse_background_outcome_status_column,
    parse_background_subtracted_column,
)
from ciliascope.contracts.within_mask_scalars import (
    parse_within_mask_scalar_column,
    parse_within_mask_status_column,
    within_mask_status_column,
)
from ciliascope.errors import InputRefusal
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.output_files import PER_CILIUM_CSV, PER_FIELD_SUMMARY_CSV
from ciliascope.measurement.registry import describe_estimator, iter_registered

# One headline column per morphology measurement, in default table order. The
# core-morphology profile emits many columns per measurement (width alone
# emits a dozen), so showing every value column pushes the number a reader
# checks off a narrow dock; the rest are reached through "Show all columns".
# Length's headline is the cilium's length, tip to tip, where the table
# holds one, and the centerline length otherwise (``_classify``).
TIP_TO_TIP_LENGTH_COLUMN = "tip_to_tip_length_um"
CENTERLINE_LENGTH_COLUMN = "length_um"
_PRIMARY_MEASUREMENT_COLUMNS = (
    TIP_TO_TIP_LENGTH_COLUMN,
    CENTERLINE_LENGTH_COLUMN,
    "mean_width_um",
    "curvature_interior_median_per_um",
    "area_um2",
    "orientation_deg",
)
# The one interpretation flag that leads alongside the measurements: whether
# the cilium has an assigned parent nucleus. The other interpretation and
# provenance columns move behind "Show all columns".
_LEADING_ID_COLUMN = "cilium_id"
_LEADING_PARENTAGE_COLUMN = "is_orphan"
# ``cilium_id`` restarts at 1 in every image, so a result covering several
# images leads with the image each row belongs to.
_LEADING_IMAGE_COLUMN = "sample_id"
_STATUS_SUFFIX = "_status"

_TERMINAL_STATUSES = frozenset({"complete", "partial", "failed", "cancelled"})


@lru_cache(maxsize=1)
def _quantity_status_columns() -> frozenset[str]:
    """The exact per-quantity ``_status`` column names."""

    return frozenset(f"{quantity}{_STATUS_SUFFIX}" for quantity in ALL_QUANTITIES)


@lru_cache(maxsize=1)
def _scalar_column_to_quantities() -> dict[str, tuple[str, ...]]:
    """Map each registered scalar column name to the quantity ID(s) that emit it."""

    ensure_builtin_estimators_registered()
    mapping: dict[str, list[str]] = {}
    for quantity, estimator_id in iter_registered():
        if quantity not in ALL_QUANTITIES:
            continue
        for column in describe_estimator(quantity, estimator_id).scalar_columns:
            quantities = mapping.setdefault(column, [])
            if quantity not in quantities:
                quantities.append(quantity)
    return {column: tuple(quantities) for column, quantities in mapping.items()}


class MeasurementResultsUnavailable(Exception):
    """The expected measurement CSVs are absent or unreadable."""


def record_is_a_prediction_pass(record: Mapping[str, object]) -> bool:
    """Identify prediction runs still awaiting measurement."""

    return record.get("phase") == "predicted"


def load_measurement_run_terminal(output_dir: Path | str) -> tuple[str, str | None]:
    """Read and validate a folder measurement's terminal classification."""

    record_path = Path(output_dir) / RUN_RECORD_NAME
    try:
        record = read_yaml(record_path)
    except Exception as exc:
        raise MeasurementResultsUnavailable(
            f"Could not read {RUN_RECORD_NAME} in {Path(output_dir)}: {exc}"
        ) from exc
    if not isinstance(record, dict):
        raise MeasurementResultsUnavailable(
            f"{RUN_RECORD_NAME} in {Path(output_dir)} is not a mapping"
        )
    if record_is_a_prediction_pass(record):
        raise MeasurementResultsUnavailable(
            f"{RUN_RECORD_NAME} in {Path(output_dir)} records a prediction pass "
            "that has not been measured."
        )
    terminal_status = record.get("terminal_status")
    if terminal_status not in _TERMINAL_STATUSES:
        raise MeasurementResultsUnavailable(
            f"{RUN_RECORD_NAME} has no valid terminal_status"
        )
    run_error = record.get("run_error")
    if run_error is not None and not isinstance(run_error, str):
        raise MeasurementResultsUnavailable(
            f"{RUN_RECORD_NAME} run_error must be text or null"
        )
    return terminal_status, run_error


def measurement_run_stop(output_dir: Path | str) -> tuple[str | None, str | None]:
    """Return ``(message, detail)`` explaining why a folder measurement stopped, or
    ``(None, None)``.

    Returns ``(None, run_error)`` when ``run_error`` is present without
    ``run_error_detail``.
    """

    record = read_yaml_mapping_or_none(Path(output_dir) / RUN_RECORD_NAME)
    if record is None:
        return None, None
    run_error = record.get("run_error")
    if not isinstance(run_error, str) or not run_error.strip():
        return None, None
    if "run_error_detail" not in record:
        return None, run_error
    detail = record.get("run_error_detail")
    return run_error, detail if isinstance(detail, str) else None


_MEASURED_FIELD_STATUSES = frozenset({"measured", "reused"})
# Fields the folder survey set aside before a run started, as the run record
# lists them under each source folder, with the word and reason they get.
_SOURCE_GAP_KEYS = (
    ("fields_missing_a_channel", "skipped", "missing a channel file"),
    ("fields_unreadable", "skipped", "can't be read"),
    ("fields_uncalibrated", "skipped", "no pixel size"),
    (
        "fields_calibration_conflict",
        "skipped",
        "pixel-size sources conflict",
    ),
)


@dataclass(frozen=True)
class UnmeasuredField:
    """A field a folder run planned but did not measure, and why."""

    sample_id: str
    status: str
    """The run record's word for the field: ``failed`` or ``skipped``."""
    reason: str | None


@dataclass(frozen=True)
class RunRecordCoverage:
    """How much of a folder a run measured, from its run record.

    A run that could not measure every image is still a measurement of the
    images it did measure; this carries the gap wherever the run is listed.
    """

    terminal_status: str | None
    planned_count: int
    measured_count: int
    unmeasured: tuple[UnmeasuredField, ...]

    @property
    def images_text(self) -> str:
        """``37 of 40 images`` when the run left a gap, else the plain count."""

        if self.planned_count > self.measured_count:
            return f"{self.measured_count} of {self.planned_count} images"
        noun = "image" if self.measured_count == 1 else "images"
        return f"{self.measured_count} {noun}"

    @property
    def unmeasured_text(self) -> str:
        """``Not measured: A2 (reason); A4 (reason)`` or an empty string."""

        return unmeasured_images_text(self.unmeasured)


def unmeasured_images_text(
    fields: Sequence[UnmeasuredField],
    *,
    labels: Mapping[str, str] | None = None,
    lead: str = "Not measured",
) -> str:
    """Format unmeasured fields grouped by reason in first-seen order, or ``""`` when
    empty.

    Uses ``labels`` to display sample names when supplied and truncates long lists
    via ``some_names``.
    """

    if not fields:
        return ""
    grouped: dict[str | None, list[str]] = {}
    for field in fields:
        name = field.sample_id if labels is None else labels.get(field.sample_id, field.sample_id)
        grouped.setdefault(field.reason, []).append(name)
    parts = [
        some_names(names) if reason is None else f"{some_names(names)} ({reason})"
        for reason, names in grouped.items()
    ]
    return f"{lead}: " + some_names(parts, separator="; ", rest="reasons")


def load_run_record_coverage(output_dir: Path | str) -> RunRecordCoverage | None:
    """Read planned, measured, and unmeasured field counts from ``RUN_RECORD_NAME``, or
    ``None``.

    Counts fields set aside during folder survey (missing channel, unreadable,
    uncalibrated, calibration conflict) in the planned total. Returns ``None`` when
    the record is absent, unreadable, or names zero planned fields.
    """

    output_dir = Path(output_dir)
    # Results remain readable without this context, so an absent or
    # unreadable run record yields no summary rather than an error.
    record = read_yaml_mapping_or_none(output_dir / RUN_RECORD_NAME)
    if record is None:
        return None
    fields = record.get("fields")
    if not isinstance(fields, list):
        return None
    planned = 0
    measured = 0
    unmeasured: list[UnmeasuredField] = []
    for field in fields:
        if not isinstance(field, dict) or not isinstance(field.get("sample_id"), str):
            continue
        planned += 1
        status = field.get("status")
        if status in _MEASURED_FIELD_STATUSES:
            measured += 1
            continue
        reason = field.get("error_message")
        if reason is None:
            reason = field.get("error_code")
        unmeasured.append(
            UnmeasuredField(
                sample_id=str(field["sample_id"]),
                status=str(status) if status is not None else "skipped",
                reason=str(reason) if reason is not None else None,
            )
        )
    for source in record.get("sources") or ():
        if not isinstance(source, dict):
            continue
        for key, status, reason in _SOURCE_GAP_KEYS:
            for prefix in source.get(key) or ():
                if not isinstance(prefix, str):
                    continue
                planned += 1
                unmeasured.append(UnmeasuredField(sample_id=prefix, status=status, reason=reason))
    if planned == 0:
        return None
    terminal_status = record.get("terminal_status")
    return RunRecordCoverage(
        terminal_status=str(terminal_status) if terminal_status is not None else None,
        planned_count=planned,
        measured_count=measured,
        unmeasured=tuple(unmeasured),
    )


@dataclass(frozen=True)
class MeasurementResult:
    """One output directory's per-cilium rows and per-field summaries, as read.

    ``column_order`` is the per-cilium header as written;
    ``default_visible_columns`` the lead set shown before "Show all columns".
    """

    output_dir: Path
    column_order: tuple[str, ...]
    default_visible_columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    field_summaries: tuple[dict[str, str], ...] = ()
    """One row of ``per_field_summary.csv`` per field, in table order."""
    planned_field_count: int = 0
    """Fields named by the folder run, including unmeasured/skipped fields."""
    unmeasured_fields: tuple[UnmeasuredField, ...] = ()
    """The planned fields the run did not measure, with the recorded reason."""

    @property
    def is_multi_field(self) -> bool:
        """Whether the result covers, or was planned to cover, more than one field."""
        return self.planned_field_count > 1 or len(self.field_summaries) > 1

    @property
    def is_partial_folder(self) -> bool:
        """Whether a folder run measured fewer fields than it planned."""

        return self.planned_field_count > len(self.field_summaries)

    @property
    def field_summary(self) -> dict[str, str]:
        """Return the single-field summary dict, or ``{}`` for multi-field runs (use
        ``field_summaries``).
        """

        if not self.is_multi_field and len(self.field_summaries) == 1:
            return dict(self.field_summaries[0])
        return {}


FOLDER_CILIATION_HEADER = (
    "% ciliated (ciliated nuclei / counted nuclei, pooled, nuclei on excluded edges left out)"
)
"""The folder table's ciliation column, naming its definition in the header."""

_FOLDER_CILIATION_NUMERATOR = "ciliated_nuclei"
_FOLDER_CILIATION_DENOMINATOR = "total_nuclei"


def cilium_length_column(table_columns) -> str:
    """Return ``tip_to_tip_length_um`` if present in ``table_columns``, else
    ``length_um``.
    """

    if TIP_TO_TIP_LENGTH_COLUMN in tuple(table_columns):
        return TIP_TO_TIP_LENGTH_COLUMN
    return CENTERLINE_LENGTH_COLUMN


def eligible_cilium_lengths(rows, *, column: str) -> dict[str, tuple[float, ...]]:
    """Return eligible positive finite lengths (in ``column``'s units) grouped by
    ``sample_id``.

    Skips blank cells, rows with non-empty ``excluded_by``, and rows whose
    ``outlier_status`` is not ``"ok"`` when that column is present. Raises
    ``InputRefusal`` if ``outlier_status`` appears on only some rows or if any
    non-blank eligible value is non-numeric, non-finite, or ``<= 0``.
    """

    rows = tuple(rows)
    present = tuple(OUTLIER_STATUS_COLUMN in row for row in rows)
    if any(present) and not all(present):
        raise InputRefusal(
            f"{OUTLIER_STATUS_COLUMN} must be present on every row or absent from every row"
        )
    filter_outliers = any(present)
    lengths: dict[str, list[float]] = {}
    for row in rows:
        sample_id = (row.get("sample_id") or "").strip()
        raw = (row.get(column, "") or "").strip()
        if not raw:
            continue
        if filter_outliers and row.get(OUTLIER_STATUS_COLUMN, "").strip() != "ok":
            continue
        if (row.get(EXCLUDED_BY_COLUMN) or "").strip():
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise InputRefusal(
                f"{sample_id or 'a row'}: {column} {raw} is not a number"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise InputRefusal(
                f"{sample_id or 'a row'}: {column} {raw} is not a finite, "
                "positive arclength"
            )
        lengths.setdefault(sample_id, []).append(value)
    return {sample_id: tuple(values) for sample_id, values in lengths.items()}


def mean_length(values) -> float | None:
    """Mean of eligible lengths; ``None`` when there are none."""

    values = tuple(values)
    return sum(values) / len(values) if values else None


def pooled_count(field_summaries, column: str) -> int | None:
    """The sum of an integer count column over fields; ``None`` when any
    field left it blank, because a blank is unknown rather than zero."""

    total = 0
    for row in field_summaries:
        raw = (row.get(column, "") or "").strip()
        if not raw:
            return None
        total += int(float(raw))
    return total


def left_out_of_statistics(field_summaries) -> str | None:
    """Format pooled ``cilia_excluded`` and ``nuclei_excluded`` counts in words, or
    ``None`` if neither is positive/reported.
    """

    cilia = pooled_count(field_summaries, "cilia_excluded")
    nuclei = pooled_count(field_summaries, "nuclei_excluded")
    if not cilia and not nuclei:
        return None
    parts = []
    if cilia:
        parts.append(f"{cilia} {'cilium' if cilia == 1 else 'cilia'}")
    if nuclei:
        parts.append(f"{nuclei} {'nucleus' if nuclei == 1 else 'nuclei'}")
    return " and ".join(parts)


def unresolved_cilium_count(field_summaries) -> int | None:
    """Sum per-field unresolved-parent cilium counts from
    ``unresolved_parent_cilium_fraction * cilia_counted_for_parentage``.

    Rounds per field before summing. Returns ``None`` if any field lacks the
    denominator or has positive cilia with a blank fraction.
    """

    total = 0
    for row in field_summaries:
        cilia = (row.get("cilia_counted_for_parentage", "") or "").strip()
        if not cilia:
            return None
        cilium_count = int(float(cilia))
        if cilium_count == 0:
            continue
        fraction = (row.get("unresolved_parent_cilium_fraction", "") or "").strip()
        if not fraction:
            return None
        total += round(float(fraction) * cilium_count)
    return total


def ciliation_edge_rule(field_summary) -> str | None:
    """Classify edge-nucleus handling for ``percent_ciliated`` as ``"included"``,
    ``"excluded"``, ``"partial"``, or ``None``.

    Compares ``total_nuclei`` against ``nuclei_excluded`` and
    ``total_nuclei_edge_excluded``. Returns ``None`` if ``total_nuclei`` is blank.
    """

    def _count(column: str) -> int | None:
        raw = (field_summary.get(column, "") or "").strip()
        return int(float(raw)) if raw else None

    total = _count("total_nuclei")
    left_out = _count("nuclei_excluded")
    all_edges_out = _count("total_nuclei_edge_excluded")
    if total is None:
        return None
    if not left_out:
        return "included"
    if all_edges_out is not None and total == all_edges_out:
        return "excluded"
    return "partial"


def folder_ciliation(field_summaries) -> float | None:
    """Return pooled ``sum(ciliated_nuclei) / sum(total_nuclei)`` across fields, or
    ``None``.

    Weights by nucleus count rather than averaging per-field rates. Returns ``None``
    if total nuclei is zero or any field leaves numerator or denominator blank.
    """

    nuclei = 0
    ciliated = 0
    for row in field_summaries:
        numerator = (row.get(_FOLDER_CILIATION_NUMERATOR, "") or "").strip()
        denominator = (row.get(_FOLDER_CILIATION_DENOMINATOR, "") or "").strip()
        if not numerator or not denominator:
            return None
        nuclei += int(float(denominator))
        ciliated += int(float(numerator))
    return ciliated / nuclei if nuclei else None


def _classify(header: tuple[str, ...], *, multi_image: bool) -> tuple[str, ...]:
    """Select default visible columns from ``header`` in fixed order: optional
    ``sample_id``, ``cilium_id``, headline measurements, ``base_designation_source``,
    ``is_orphan``.

    Prefers ``tip_to_tip_length_um`` over ``length_um`` when both exist and skips
    absent columns.
    """

    present = set(header)
    ordered: list[str] = []
    if multi_image and _LEADING_IMAGE_COLUMN in present:
        ordered.append(_LEADING_IMAGE_COLUMN)
    if _LEADING_ID_COLUMN in present:
        ordered.append(_LEADING_ID_COLUMN)
    for column in _PRIMARY_MEASUREMENT_COLUMNS:
        if column == CENTERLINE_LENGTH_COLUMN and TIP_TO_TIP_LENGTH_COLUMN in present:
            # One headline per measurement: the cilium's length leads and the
            # centerline length is among the columns "Show all columns" adds.
            continue
        if column in present:
            ordered.append(column)
    if BASE_DESIGNATION_SOURCE_COLUMN in present:
        ordered.append(BASE_DESIGNATION_SOURCE_COLUMN)
    if _LEADING_PARENTAGE_COLUMN in present:
        ordered.append(_LEADING_PARENTAGE_COLUMN)
    return tuple(ordered)


# What decided which end of a cilium is its base, as a short tag: a basal-body
# point a person placed or accepted, a base point a trained model predicted,
# the end nearer the parent nucleus, or neither (an arbitrary but fixed end,
# for which the tip-to-base ratio is left blank).
_BASE_SOURCE_TAGS = {
    "basal_body": "basal body",
    "model": "predicted point",
    "nucleus": "parent nucleus",
    "fallback_lex": "not known",
}
if set(_BASE_SOURCE_TAGS) != set(BASE_DESIGNATION_SOURCES):
    raise RuntimeError(
        f"base source tags {sorted(_BASE_SOURCE_TAGS)} do not match the "
        f"designation sources {sorted(BASE_DESIGNATION_SOURCES)}"
    )


def base_source_tag(source: str) -> str:
    """The tag a table shows for a ``base_designation_source`` value.

    A value outside the known sources, or a blank cell, is shown as written.
    """

    return _BASE_SOURCE_TAGS.get(source.strip(), source)


def _read_csv(path: Path) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MeasurementResultsUnavailable(str(exc)) from exc
    except UnicodeDecodeError as exc:
        # A table re-saved by a spreadsheet program is often written in a
        # legacy encoding such as Windows-1252; it is refused, not guessed at.
        raise MeasurementResultsUnavailable(
            f"{path.name} is not UTF-8 text and cannot be read: {exc}"
        ) from exc
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise MeasurementResultsUnavailable(f"{path.name} has no header")
    header = tuple(reader.fieldnames)
    try:
        rows = tuple(dict(row) for row in reader)
    except csv.Error as exc:
        raise MeasurementResultsUnavailable(f"{path.name} is malformed: {exc}") from exc
    return header, rows


@dataclass(frozen=True)
class CellRender:
    """What a results table shows in one cell."""

    text: str
    is_value: bool  # True -> a real number/string; False -> a status token
    tooltip: str | None = None


def status_columns_in(header: tuple[str, ...]) -> tuple[str, ...]:
    """The per-quantity and per-marker ``_status`` columns the written header carries."""

    status = _quantity_status_columns()
    return tuple(
        column
        for column in header
        if column in status or _is_marker_status_column(column)
    )


def _is_marker_status_column(column: str) -> bool:
    """Return True if ``column`` is a marker-level or segmentation binned-profile status
    column.
    """

    return (
        parse_signal_status_column(column) is not None
        or parse_within_mask_status_column(column) is not None
        or parse_background_outcome_status_column(column) is not None
        or column == SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS[0]
    )


def status_column_for_value(
    value_column: str, status_columns: tuple[str, ...]
) -> str | None:
    """Return the matching ``_status`` column from ``status_columns`` for
    ``value_column``, or ``None``.

    Matches background-subtracted, centerline-signal, and within-mask marker columns
    first, then resolves quantity columns via the estimator registry.
    """

    present = set(status_columns)
    background = parse_background_subtracted_column(value_column)
    if background is not None:
        candidate = background_outcome_columns(background[1])[0]
        return candidate if candidate in present else None
    parsed = parse_signal_scalar_column(value_column)
    if parsed is not None:
        candidate = signal_status_column(parsed[1])
        return candidate if candidate in present else None
    within_mask = parse_within_mask_scalar_column(value_column)
    if within_mask is not None:
        candidate = within_mask_status_column(within_mask[1])
        return candidate if candidate in present else None
    for quantity in _scalar_column_to_quantities().get(value_column, ()):
        candidate = f"{quantity}{_STATUS_SUFFIX}"
        if candidate in present:
            return candidate
    return None


_STATUS_TOKENS = {
    "skipped": "not measured",
    "failed_input": "failed",
    "failed_computation": "failed",
}


def failed_object_count(result: MeasurementResult) -> int:
    """How many objects of the per-cilium table have a measurement that failed.

    A run can measure every image and still fail a quantity for one cilium
    (a length with no centerline); such a run is complete, but not clean.
    """

    status_columns = status_columns_in(result.column_order)
    return sum(
        1
        for row in result.rows
        if any(
            (row.get(column, "") or "").strip() in ("failed_input", "failed_computation")
            for column in status_columns
        )
    )


def resolve_cell(
    row: dict[str, str], value_column: str, status_column: str | None
) -> CellRender:
    """Render one table cell as its value or a status token (``"not measured"`` /
    ``"failed"``) with error/reason tooltip.
    """
    raw = row.get(value_column, "")
    if status_column is None:
        return CellRender(text=raw, is_value=True)
    status = (row.get(status_column, "") or "ok").strip()
    if status in _STATUS_TOKENS:
        quantity = status_column[: -len(_STATUS_SUFFIX)]
        # A marker's outcome carries a reason code but no error text.
        detail_suffix = (
            "_reason_code" if _is_marker_status_column(status_column) else "_error"
        )
        error = row.get(f"{quantity}{detail_suffix}", "") or None
        return CellRender(text=_STATUS_TOKENS[status], is_value=False, tooltip=error)
    return CellRender(text=raw, is_value=True)


def _refuse_rows_of_another_version(
    path: Path,
    rows: Sequence[Mapping[str, str]],
    column: str,
    current: str,
) -> None:
    """Refuse a table any of whose rows states a version other than ``current``.

    Every row is checked: a folder run gathers rows from many fields into one
    table, and a field kept from an earlier run carries its own version.
    """

    for row in rows:
        version = (row.get(column) or "").strip()
        if version and version != current:
            raise MeasurementResultsUnavailable(
                str(TableVersionNotRead(str(path), version))
            )


def load_measurement_result(output_dir: Path | str) -> MeasurementResult:
    """Read both measurement CSVs and optional folder coverage. Missing or malformed
    tables and unsupported contract versions raise MeasurementResultsUnavailable.
    """
    output_dir = Path(output_dir)
    per_cilium = output_dir / PER_CILIUM_CSV
    per_field = output_dir / PER_FIELD_SUMMARY_CSV
    if not per_cilium.exists():
        raise MeasurementResultsUnavailable(
            f"No {PER_CILIUM_CSV} in {output_dir}"
        )
    if not per_field.exists():
        raise MeasurementResultsUnavailable(
            f"No {PER_FIELD_SUMMARY_CSV} in {output_dir}"
        )
    header, rows = _read_csv(per_cilium)
    _summary_header, summary_rows = _read_csv(per_field)
    _refuse_rows_of_another_version(
        per_cilium,
        rows,
        "per_cilium_measurement_contract_version",
        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    )
    _refuse_rows_of_another_version(
        per_field,
        summary_rows,
        "per_field_summary_contract_version",
        PER_FIELD_SUMMARY_CONTRACT_VERSION,
    )
    coverage = load_run_record_coverage(output_dir)
    field_summaries = tuple(dict(r) for r in summary_rows)
    planned_field_count = 0 if coverage is None else coverage.planned_count
    multi_image = planned_field_count > 1 or len(field_summaries) > 1
    return MeasurementResult(
        output_dir=output_dir,
        column_order=header,
        default_visible_columns=_classify(header, multi_image=multi_image),
        rows=rows,
        field_summaries=field_summaries,
        planned_field_count=planned_field_count,
        unmeasured_fields=() if coverage is None else coverage.unmeasured,
    )


def results_match_live(
    result: MeasurementResult, *, sample_id: str, mask_sha256: str
) -> bool:
    """Whether a field of ``result`` was measured from this sample's current mask content."""
    return any(
        row.get("sample_id") == sample_id and row.get("mask_sha256") == mask_sha256
        for row in result.field_summaries
    )
