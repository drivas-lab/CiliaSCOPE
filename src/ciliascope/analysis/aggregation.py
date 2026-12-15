"""Unit-of-inference reductions for loaded cohort measurements.

Reduces measured object rows to the equal-weight mean of each unit of
inference (an image, a well, a biological replicate, any declared hierarchy
level, or each object itself), one :class:`AggregationRow` per unit and
metric, with counts of the objects each exclusion removed. Row admission is
:func:`ciliascope.analysis.reduction.admit_cohort_row`, plus optional
parentage filters.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ciliascope.analysis.cohort_loader import Cohort
from ciliascope.analysis.inference_units import (
    INFERENCE_UNITS,
    OBJECT_UNITS,
    UnitOfInference,
    object_noun,
)
from ciliascope.analysis.reduction import (
    RowInclusion,
    admit_cohort_row,
    admit_row_value,
    biological_base_exclusion,
    column_requires_biological_base,
    excluded_by_exclusion,
    outlier_policy_active_for_rows,
    status_columns_for_column,
)
from ciliascope.analysis.unit_means import unit_means
from ciliascope.contracts.analysis_endpoints import CILIUM_LENGTH_ENDPOINT_IDS
from ciliascope.contracts.experimental_hierarchy import LEVEL_ROW_FIELDS
from ciliascope.contracts.measurement_profile import (
    BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    EXCLUDED_BY_COLUMN,
    FALLBACK_BASE_DESIGNATION_SOURCE,
    PARENT_ASSIGNMENT_SOURCES,
)
from ciliascope.io.csv_tables import parse_flag_cell

# The row identity column each object level is counted on, used to recognize
# an object level while grouping.
_OBJECT_UNIT_ID_COLUMN: dict[str, str] = {
    unit.unit_of_inference: unit.object_table.id_column for unit in OBJECT_UNITS
}
_PARENT_LINK_BY_ID_COLUMN: dict[str, bool] = {
    unit.object_table.id_column: unit.object_table.carries_parent_link
    for unit in OBJECT_UNITS
}


def _rows_carry_parent_link(object_id_column: str) -> bool:
    """Whether rows keyed on this column describe objects that have a parent.

    Reading the answer off the object level rather than off which columns
    happen to be present is what lets a per-nucleus table omit parentage
    while still refusing a per-cilium table that lost it.
    """

    try:
        return _PARENT_LINK_BY_ID_COLUMN[object_id_column]
    except KeyError:
        raise ValueError(
            f"{object_id_column!r} identifies no declared object level; "
            f"declared identity columns are {tuple(_PARENT_LINK_BY_ID_COLUMN)}"
        ) from None


# Which cohort-row column names each grouping level, read off the declared
# hierarchy rather than restated here. The object levels are absent because
# they name a measured object rather than a group of them, so a row's own
# identity column is not a level a comparison can be summarized at.
UNIT_OF_INFERENCE_BY_ROW_FIELD: dict[str, UnitOfInference] = {
    LEVEL_ROW_FIELDS[unit.hierarchy_level]: unit.unit_of_inference
    for unit in INFERENCE_UNITS
    if unit.hierarchy_level is not None
}
_ROW_FIELD_BY_UNIT_OF_INFERENCE = {
    unit: row_field for row_field, unit in UNIT_OF_INFERENCE_BY_ROW_FIELD.items()
}

_NONLINEAR_SCALARS = frozenset({"orientation_deg"})
_FALLBACK_BASE_SOURCE = FALLBACK_BASE_DESIGNATION_SOURCE
_BIOLOGICAL_BASE_SOURCES = BIOLOGICAL_BASE_DESIGNATION_SOURCES
_ACCEPTED_NON_ORPHAN_PARENT_ASSIGNMENT_SOURCES = frozenset({"annotator", "proximity_predicted"})
_BIOLOGICAL_REPLICATE_CONTEXT_COLUMNS = (
    "animal_id",
    "organoid_id",
    "patient_line_id",
    "batch_id",
    "cell_line",
    "differentiation_batch_id",
)


def refuse_undefined_mean(property_names: tuple[str, ...]) -> None:
    """Refuse properties whose arithmetic mean is not that property's mean.

    Parameters
    ----------
    property_names : tuple[str, ...]
        Property names a comparison will summarize.

    Raises
    ------
    ValueError
        If any name is a non-linear scalar (``orientation_deg``).

    Notes
    -----
    Angles wrap, so averaging 350 and 10 degrees gives 180 rather than 0.
    :func:`aggregate_rows` refuses these properties itself; a caller that
    summarizes by another route checks here first.
    """

    undefined = tuple(name for name in property_names if name in _NONLINEAR_SCALARS)
    if undefined:
        raise ValueError(
            "these properties require a dedicated non-linear aggregation and "
            f"cannot be summarized by an arithmetic mean: {sorted(undefined)}"
        )


@dataclass(frozen=True)
class AggregationMetric:
    """A measured scalar to aggregate and its row-inclusion policy.

    Attributes
    ----------
    property_name : str
        The property reported in each :class:`AggregationRow`.
    include_orphans : bool
        Whether cilia with no parent nucleus are admitted.
    requires_biological_base : bool
        Apply the biological-base provenance rule even when the column name
        does not call for it.
    exclude_mitotic_parent : bool
        Exclude non-orphan cilia whose parent nucleus was excluded by the
        mitotic filter.
    source_column : str or None
        The column read; ``None`` reads ``property_name``.
    biological_base_sources : tuple[str, ...]
        Accepted biological-base sources; non-empty, from
        ``BIOLOGICAL_BASE_DESIGNATION_SOURCES``, never ``fallback_lex``.

    Raises
    ------
    ValueError
        If ``biological_base_sources`` is empty, holds a non-text or blank
        value, a value outside the accepted sources, or ``fallback_lex``.
    """

    property_name: str
    include_orphans: bool = True
    requires_biological_base: bool = False
    exclude_mitotic_parent: bool = False
    source_column: str | None = None
    biological_base_sources: tuple[str, ...] = tuple(sorted(_BIOLOGICAL_BASE_SOURCES))

    @property
    def column(self) -> str:
        return self.source_column or self.property_name

    def __post_init__(self) -> None:
        sources = tuple(self.biological_base_sources)
        if not sources:
            raise ValueError("biological_base_sources must be non-empty")
        for source in sources:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("biological_base_sources must contain text values")
            if source not in _BIOLOGICAL_BASE_SOURCES:
                raise ValueError(
                    "biological_base_sources must be one of "
                    f"{sorted(_BIOLOGICAL_BASE_SOURCES)}, got {source!r}"
                )
            if source == _FALLBACK_BASE_SOURCE:
                raise ValueError("fallback_lex is not a biological base source")
        object.__setattr__(self, "biological_base_sources", sources)


@dataclass(frozen=True)
class AggregationRow:
    """One reduced property value for one unit of inference.

    Attributes
    ----------
    unit_of_inference : UnitOfInference
        The level reduced to.
    unit_id : str
        ``sample_id`` for an image; ``condition/<level id>`` for a grouping
        level (a well also carries the replicate and batch ids when present);
        ``sample_id/<object id>`` for an object level.
    condition : str
        The unit's single condition.
    property_name : str
        The metric's property name.
    value : float
        Equal-weight mean of the admitted values; NaN when none was admitted.
    n_objects : int
        The measured objects this unit reduced, at whichever object level the
        source table is keyed on (a unit mean over nucleus shape counts
        nuclei, not cilia).
    n_included : int
        Objects admitted into the mean.
    n_orphan_excluded, n_fallback_base_excluded, n_mitotic_parent_excluded : int
        Objects excluded as orphans, for a ``fallback_lex`` base, or for a
        mitotic parent.
    n_missing_value : int
        Objects excluded for any other reason except ``outlier_status`` and
        ``excluded_by``: they reached the reduction with no usable number.
    """

    unit_of_inference: UnitOfInference
    unit_id: str
    condition: str
    property_name: str
    value: float
    n_objects: int
    n_included: int
    n_orphan_excluded: int = 0
    n_fallback_base_excluded: int = 0
    n_mitotic_parent_excluded: int = 0
    n_missing_value: int = 0


def aggregate_cohort(
    cohort: Cohort,
    *,
    unit_of_inference: UnitOfInference,
    metrics: tuple[AggregationMetric, ...],
    outlier_status_policy_active: bool | None = None,
) -> tuple[AggregationRow, ...]:
    """Reduce a loaded cohort's per-cilium rows to the requested unit.

    Parameters
    ----------
    cohort : Cohort
        Source of the per-cilium rows, identified by ``cilium_id``.
    unit_of_inference : UnitOfInference
        Level at which to summarize measurements.
    metrics : tuple[AggregationMetric, ...]
        Nonempty sequence of quantities to report.
    outlier_status_policy_active : bool | None
        Apply the outlier status policy, or decide per unit from the
        presence of the status column when None.

    Returns
    -------
    tuple[AggregationRow, ...]
        One row per unit and metric, ordered as in :func:`aggregate_rows`.

    Raises
    ------
    ValueError
        If :func:`aggregate_rows` rejects the metrics, identities,
        parentage, conditions, context fields, columns or flags.
    ReductionInputError
        If row admission finds a malformed cell, status or provenance.
    """

    return aggregate_rows(
        cohort.per_cilium_rows,
        unit_of_inference=unit_of_inference,
        metrics=metrics,
        outlier_status_policy_active=outlier_status_policy_active,
        object_id_column="cilium_id",
    )


def aggregate_rows(
    rows_in: tuple[dict[str, str], ...],
    *,
    unit_of_inference: UnitOfInference,
    metrics: tuple[AggregationMetric, ...],
    object_id_column: str,
    outlier_status_policy_active: bool | None = None,
) -> tuple[AggregationRow, ...]:
    """Take arithmetic means per unit and metric. Require the object ID column
    explicitly because only cilia have parent links. Reject duplicate objects, mixed
    conditions within units and replicate IDs spanning incompatible biological or
    batch metadata.
    """

    if not metrics:
        raise ValueError("metrics must be non-empty")
    _validate_object_identity(rows_in, object_id_column)
    grouped = _group_rows(rows_in, unit_of_inference)
    output: list[AggregationRow] = []
    for unit_id, rows in grouped:
        condition = _one_condition(unit_id, rows)
        for metric in metrics:
            output.append(
                _aggregate_metric(
                    unit_of_inference,
                    unit_id,
                    condition,
                    rows,
                    metric,
                    outlier_status_policy_active=outlier_status_policy_active,
                    object_id_column=object_id_column,
                )
            )
    return tuple(output)


def _group_rows(
    rows: tuple[dict[str, str], ...],
    unit_of_inference: UnitOfInference,
) -> tuple[tuple[str, tuple[dict[str, str], ...]], ...]:
    object_id_column = _OBJECT_UNIT_ID_COLUMN.get(unit_of_inference)
    if object_id_column is not None:
        # An object level groups nothing: each measured object is its own
        # unit, identified by the sample it came from and its own id.
        return tuple(
            (
                f"{_required_column(row, 'sample_id')}/"
                f"{_required_column(row, object_id_column)}",
                (row,),
            )
            for row in rows
        )
    if unit_of_inference not in _ROW_FIELD_BY_UNIT_OF_INFERENCE:
        raise ValueError(f"unsupported unit_of_inference {unit_of_inference!r}")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        unit_id = _unit_id_for_row(row, unit_of_inference)
        grouped[unit_id].append(row)
    if unit_of_inference == "per_biological_replicate":
        for unit_id, unit_rows in grouped.items():
            _validate_biological_replicate_context(unit_id, tuple(unit_rows))
    return tuple((key, tuple(grouped[key])) for key in sorted(grouped))


def _validate_object_identity(
    rows: tuple[dict[str, str], ...],
    object_id_column: str,
) -> None:
    """Refuse duplicate object identities, and check parent assignment of cilia."""

    checks_parent_assignment = _rows_carry_parent_link(object_id_column)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        identity = (
            _required_column(row, "sample_id"),
            _required_column(row, object_id_column),
        )
        if checks_parent_assignment:
            _validate_parent_assignment(row, is_orphan=_boolean_flag(row, "is_orphan"))
        if identity in seen:
            noun = object_noun(object_id_column)
            raise ValueError(
                f"duplicate {noun} identity {identity[0]!r}/{identity[1]!r} in cohort rows"
            )
        seen.add(identity)


def _unit_id_for_row(row: dict[str, str], unit_of_inference: str) -> str:
    if unit_of_inference == "per_image":
        return _required_column(row, "sample_id")
    if unit_of_inference == "per_biological_replicate":
        return (
            f"{_required_column(row, 'condition')}"
            f"/{_required_column(row, 'biological_replicate_id')}"
        )
    if unit_of_inference == "per_well":
        parts = [
            _required_column(row, "condition"),
        ]
        biological_replicate_id = _optional_column(row, "biological_replicate_id")
        if biological_replicate_id is not None:
            parts.append(biological_replicate_id)
        batch_id = _optional_column(row, "batch_id")
        if batch_id is not None:
            parts.append(batch_id)
        parts.append(_required_column(row, "well_id"))
        return "/".join(parts)
    row_field = _ROW_FIELD_BY_UNIT_OF_INFERENCE.get(unit_of_inference)
    if row_field is not None:
        raw_identity = row.get(row_field)
        if row_field == "technical_replicate_id":
            if isinstance(raw_identity, bool) or not isinstance(raw_identity, (int, str)):
                raise ValueError("technical_replicate_id must be a positive integer")
            try:
                technical_identity = int(raw_identity)
            except ValueError as exc:
                raise ValueError(
                    "technical_replicate_id must be a positive integer"
                ) from exc
            if technical_identity <= 0 or str(technical_identity) != str(raw_identity):
                raise ValueError("technical_replicate_id must be a positive integer")
            identity = str(technical_identity)
        else:
            identity = _required_column(row, row_field)
        return f"{_required_column(row, 'condition')}/{identity}"
    raise ValueError(f"unsupported unit_of_inference {unit_of_inference!r}")


def _validate_biological_replicate_context(
    unit_id: str,
    rows: tuple[dict[str, str], ...],
) -> None:
    for column in _BIOLOGICAL_REPLICATE_CONTEXT_COLUMNS:
        values = {row.get(column, "") for row in rows}
        if len(values) > 1:
            raise ValueError(
                f"unit {unit_id!r} has ambiguous biological_replicate_id "
                f"context in column {column!r}"
            )


def _aggregate_metric(
    unit_of_inference: UnitOfInference,
    unit_id: str,
    condition: str,
    rows: tuple[dict[str, str], ...],
    metric: AggregationMetric,
    *,
    object_id_column: str,
    outlier_status_policy_active: bool | None = None,
) -> AggregationRow:
    values: list[float] = []
    n_orphan_excluded = 0
    n_fallback_base_excluded = 0
    n_mitotic_parent_excluded = 0
    n_missing_value = 0
    _validate_metric_column(rows, metric)
    if _matches_metric(metric, _NONLINEAR_SCALARS):
        raise ValueError(f"{metric.column} requires a dedicated non-linear aggregation")
    if outlier_status_policy_active is None:
        outlier_status_policy_active = outlier_policy_active_for_rows(rows)
    status_columns = measurement_status_columns(metric)
    for row in rows:
        inclusion = row_inclusion_for_metric(
            row,
            metric,
            outlier_status_policy_active=outlier_status_policy_active,
            object_id_column=object_id_column,
            status_columns=status_columns,
        )
        if inclusion.included:
            assert inclusion.value is not None
            values.append(inclusion.value)
            continue
        if inclusion.exclusion_reason == "orphan":
            n_orphan_excluded += 1
            continue
        if inclusion.exclusion_reason == "fallback_base":
            n_fallback_base_excluded += 1
            continue
        if inclusion.exclusion_reason == "mitotic_parent":
            n_mitotic_parent_excluded += 1
            continue
        if inclusion.exclusion_reason in ("outlier_status", EXCLUDED_BY_COLUMN):
            continue
        # Whatever the producer called it, every remaining exclusion is an
        # object that reached the reduction carrying no usable number.
        n_missing_value += 1
    mean = unit_means((unit_id, value) for value in values).get(unit_id, math.nan)
    return AggregationRow(
        unit_of_inference=unit_of_inference,
        unit_id=unit_id,
        condition=condition,
        property_name=metric.property_name,
        value=mean,
        n_objects=len(rows),
        n_included=len(values),
        n_orphan_excluded=n_orphan_excluded,
        n_fallback_base_excluded=n_fallback_base_excluded,
        n_mitotic_parent_excluded=n_mitotic_parent_excluded,
        n_missing_value=n_missing_value,
    )


def measurement_status_columns(metric: AggregationMetric) -> tuple[tuple[str, str], ...]:
    """Find producer status and reason columns for one quantity.

    Parameters
    ----------
    metric : AggregationMetric
        Metric whose source column identifies the quantity.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Column pairs from :func:`ciliascope.analysis.reduction.status_columns_for_column`.
    """

    return status_columns_for_column(metric.column)


def row_inclusion_for_metric(
    row: dict[str, str],
    metric: AggregationMetric,
    *,
    outlier_status_policy_active: bool,
    object_id_column: str,
    status_columns: tuple[tuple[str, str], ...] | None = None,
) -> RowInclusion:
    """Apply cohort eligibility and the metric’s parentage filters. Lengths must be
    positive. Under parentage filtering, unresolved proximity predictions count as
    neither linked nor orphaned.
    """

    if status_columns is None:
        status_columns = measurement_status_columns(metric)
    requires_biological_base = metric.requires_biological_base or (
        column_requires_biological_base(metric.property_name)
        or column_requires_biological_base(metric.column)
    )
    require_positive = _matches_metric(metric, frozenset(CILIUM_LENGTH_ENDPOINT_IDS))
    base_sources = frozenset(metric.biological_base_sources)
    invalid_message = f"{metric.column} must contain a finite number or a blank missing value"

    # Parentage is read when this metric's policy consults it, and not
    # otherwise. A metric that admits orphans and applies no parent filter
    # delegates the whole decision to ``admit_cohort_row`` directly.
    consults_parentage = (not metric.include_orphans) or metric.exclude_mitotic_parent
    if not consults_parentage:
        return admit_cohort_row(
            row,
            metric.column,
            outlier_policy_active=outlier_status_policy_active,
            object_id_column=object_id_column,
            status_columns=status_columns,
            requires_biological_base=requires_biological_base,
            biological_base_sources=base_sources,
            require_base_source_column=True,
            invalid_value_message=invalid_message,
            require_positive=require_positive,
        )

    excluded = excluded_by_exclusion(row)
    if excluded is not None:
        return excluded
    is_orphan = False
    if _rows_carry_parent_link(object_id_column):
        if _is_unresolved_parent_prediction(row):
            return RowInclusion(False, None, "unresolved_parent")
        is_orphan = _boolean_flag(row, "is_orphan")
        _validate_parent_assignment(row, is_orphan=is_orphan)
        if not metric.include_orphans and is_orphan:
            return RowInclusion(False, None, "orphan")
    if requires_biological_base:
        base_excluded = biological_base_exclusion(
            row,
            biological_base_sources=base_sources,
            require_column=True,
        )
        if base_excluded is not None:
            return base_excluded
    if (
        not is_orphan
        and metric.exclude_mitotic_parent
        and _boolean_flag(row, "parent_nucleus_excluded_by_mitotic_filter")
    ):
        return RowInclusion(False, None, "mitotic_parent")
    return admit_row_value(
        row,
        metric.column,
        outlier_policy_active=outlier_status_policy_active,
        object_id_column=object_id_column,
        status_columns=status_columns,
        invalid_value_message=invalid_message,
        require_positive=require_positive,
    )


def outlier_status_policy_for_rows(rows: tuple[dict[str, str], ...]) -> str:
    """Return the export label for the row-level outlier policy.

    Parameters
    ----------
    rows : tuple[dict[str, str], ...]
        Object rows.

    Returns
    -------
    str
        ``"excluded_when_column_present"`` when every row carries
        ``outlier_status``; ``"column_absent_not_applied"`` when none does.

    Raises
    ------
    ReductionInputError
        If some rows carry ``outlier_status`` and others do not.
    """

    if outlier_policy_active_for_rows(rows):
        return "excluded_when_column_present"
    return "column_absent_not_applied"


def _one_condition(unit_id: str, rows: tuple[dict[str, str], ...]) -> str:
    conditions = {_required_column(row, "condition") for row in rows}
    if len(conditions) != 1:
        raise ValueError(f"unit {unit_id!r} contains multiple condition values")
    return next(iter(conditions))


def _required_column(row: dict[str, str], column: str) -> str:
    value = row.get(column, "")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required aggregation column {column!r}")
    return value


def _optional_column(row: dict[str, str], column: str) -> str | None:
    value = row.get(column, "")
    if value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column!r} must be text when present")
    return value


def _validate_metric_column(
    rows: tuple[dict[str, str], ...],
    metric: AggregationMetric,
) -> None:
    for row in rows:
        if metric.column not in row:
            raise ValueError(f"missing aggregation metric column {metric.column!r}")


def _matches_metric(metric: AggregationMetric, names: frozenset[str]) -> bool:
    return metric.property_name in names or metric.column in names


def _boolean_flag(row: dict[str, str], column: str) -> bool:
    """Read a flag cell, which is ``True`` or ``False`` exactly.

    Any other text (``true``, ``1``, ``yes``) is refused rather than guessed
    at, and an absent or empty cell is a missing column.
    """

    raw = row.get(column, "")
    value = parse_flag_cell(raw)
    if value is not None:
        return value
    if raw.strip() == "":
        raise ValueError(f"missing required aggregation column {column!r}")
    raise ValueError(f"{column} must be True or False, got {raw!r}")


def _is_unresolved_parent_prediction(row: dict[str, str]) -> bool:
    """True for a proximity prediction that searched and found no parent."""

    return (
        row.get("parent_assignment_source", "").strip() == "proximity_predicted"
        and row.get("parent_link_predicted_confidence", "").strip() == "flagged"
        and not row.get("parent_nucleus_id", "").strip()
        and not row.get("is_orphan", "").strip()
    )


def _validate_parent_assignment(row: dict[str, str], *, is_orphan: bool) -> None:
    source = _required_column(row, "parent_assignment_source")
    if source not in PARENT_ASSIGNMENT_SOURCES:
        raise ValueError(
            f"parent_assignment_source must be one of {PARENT_ASSIGNMENT_SOURCES}, got {source!r}"
        )
    parent_id = row.get("parent_nucleus_id", "")
    if is_orphan:
        if source != "orphan":
            raise ValueError("parent_assignment_source must be 'orphan' when is_orphan is true")
        if parent_id.strip():
            raise ValueError("orphan rows must leave parent_nucleus_id blank")
        return
    if source not in _ACCEPTED_NON_ORPHAN_PARENT_ASSIGNMENT_SOURCES:
        raise ValueError(
            "parent_assignment_source must be an accepted non-orphan source when is_orphan is false"
        )
    predicted_confidence = row.get("parent_link_predicted_confidence", "")
    if source == "proximity_predicted":
        # A proximity-predicted row is a valid suggested positive whether the
        # bootstrap auto-confirmed it or flagged it; both name a real parent
        # nucleus and carry their confidence in the provenance column. A
        # strict human-confirmed subset is selected by an explicit filter, not
        # by narrowing this general row validator.
        if predicted_confidence not in {"auto_confirmed", "flagged"}:
            raise ValueError(
                "proximity_predicted cohort rows require "
                "parent_link_predicted_confidence in {'auto_confirmed', 'flagged'}"
            )
    elif predicted_confidence:
        raise ValueError(
            "parent_link_predicted_confidence is only valid for proximity_predicted cohort rows"
        )
    if not isinstance(parent_id, str) or not parent_id.strip():
        raise ValueError("parent_nucleus_id is required when is_orphan is false")
    try:
        parsed = int(parent_id)
    except ValueError as exc:
        raise ValueError("parent_nucleus_id must be an integer label") from exc
    if parsed <= 0:
        raise ValueError("parent_nucleus_id must be a positive integer label")
