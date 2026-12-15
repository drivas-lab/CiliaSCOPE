"""Endpoint-specific reduction to one value per declared randomized unit.

A comparison tests one value per randomized unit (the hierarchy level the
cohort manifest says was assigned to a condition). Each endpoint has a fixed
reducer from its source table's rows to that value: an equal-weight mean over
the unit's admitted objects for object scalars, a pooled ratio of counts for
the per-field endpoints, a median for detector-unit intensities. A unit with
no admissible evidence is reported unavailable with a reason code, never
given a value.

*Admission* is the per-row decision, made once by :func:`admit_cohort_row`
for reduction and aggregation alike, whether an object's cell counts toward
its unit. A malformed cell or flag is refused with
:class:`ReductionInputError` rather than dropped, so a corrupt column never
hides behind a smaller n.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ciliascope.analysis.clipping import Censoring, ClippingEvidenceError, censoring_for_cilium
from ciliascope.analysis.cohort_loader import Cohort
from ciliascope.analysis.result import RandomizedUnitSummary, UnavailableRandomizedUnit
from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    MEDIAN_REDUCER_ID,
    CanonicalEndpointId,
    is_detector_unit_intensity_endpoint,
)
from ciliascope.contracts.validators import require_text
from ciliascope.contracts.analysis_endpoints import (
    CILIUM_LENGTH_ENDPOINT_IDS,
    AnalysisEndpointDeclaration,
    get_analysis_endpoint_declaration,
)
from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    EXCLUDED_BY_COLUMN,
    FALLBACK_BASE_DESIGNATION_SOURCE,
    OUTLIER_STATUS_COLUMN,
)
from ciliascope.contracts.signal_scalars import (
    SIGNAL_SCALAR_IDS,
    parse_signal_scalar_column,
    signal_source_columns,
)
from ciliascope.io.csv_tables import parse_flag_cell
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.registry import describe_estimator, iter_registered

BIOLOGICAL_BASE_METRICS: frozenset[str] = frozenset(
    {
        "base_intensity_au",
        "tip_intensity_au",
        "tip_to_base_ratio",
        "tip_to_shaft_ratio",
        "base_to_shaft_ratio",
        "tip_to_neck_ratio",
        "width_at_base_um",
        "width_at_tip_um",
        "width_taper_ratio",
        "base_row_px",
        "base_col_px",
        "tip_row_px",
        "tip_col_px",
        "intensity_first_moment_um_from_base",
        "intensity_centroid_offset_from_midpoint_um",
        "intensity_skewness_signed",
    }
)


@dataclass(frozen=True)
class RowInclusion:
    """One source row's admission decision for an endpoint or metric.

    Attributes
    ----------
    included : bool
        Whether the row's value counts toward its unit.
    value : float or None
        The parsed value; ``None`` when the row was excluded before or
        without a parsed value. An outlier exclusion keeps the value.
    exclusion_reason : str
        Empty when included; otherwise the code naming why the row is out
        (``excluded_by``, ``row_ineligible``, ``fallback_base``, a producer
        reason code or status, ``missing_or_nonfinite_value``,
        ``outlier_status``, or a parentage reason added by aggregation).
    included_by_outlier_filter : bool
        False only when the row was excluded by its ``outlier_status``.
    exclusion_status : str
        What the exclusion was read from: the ``excluded_by`` text, the
        producer status written for the quantity that emits this column, or
        the ``outlier_status`` text. Blank when the row was included and for
        exclusions not read from a status cell.
    exclusion_reason_code : str
        The reason code given with that status. Blank as above.
    """

    included: bool
    value: float | None
    exclusion_reason: str
    included_by_outlier_filter: bool = True
    exclusion_status: str = ""
    exclusion_reason_code: str = ""


class ReductionInputError(ValueError):
    """Malformed or contradictory evidence prevents endpoint reduction.

    Parameters
    ----------
    reason_code : str
        Machine-readable code for the refusal, kept as ``reason_code``.
    detail : str
        The message, kept as ``detail`` and as the exception text.
    """

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code
        self.detail = detail


@dataclass(frozen=True)
class RandomizedUnitReduction:
    """One endpoint's reduced values for every declared randomized unit.

    Attributes
    ----------
    endpoint_id : CanonicalEndpointId
        The endpoint reduced.
    summaries : tuple[RandomizedUnitSummary, ...]
        One value per unit that had admissible evidence.
    unavailable_units : tuple[UnavailableRandomizedUnit, ...]
        Every other declared unit, with the reason code.
    """

    endpoint_id: CanonicalEndpointId
    summaries: tuple[RandomizedUnitSummary, ...]
    unavailable_units: tuple[UnavailableRandomizedUnit, ...]


@dataclass(frozen=True)
class _DeclaredUnit:
    condition: str
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class DescriptiveUnitSummary:
    """One biological replicate's equal-weight object mean for a descriptive endpoint.

    Attributes
    ----------
    endpoint_id : str
        The descriptive endpoint.
    randomized_unit_id : str
        The sample's ``biological_replicate_id``.
    condition : str
        The condition of the replicate's samples.
    value : float
        Mean of the admitted objects' values.
    source_row_count : int
        Rows of the source table belonging to the replicate.
    eligible_observation_count : int
        Rows admitted into the mean.
    """

    endpoint_id: str
    randomized_unit_id: str
    condition: str
    value: float
    source_row_count: int
    eligible_observation_count: int


@dataclass(frozen=True)
class DescriptiveUnavailableUnit:
    """One biological replicate with no admitted observation of a descriptive endpoint.

    Attributes
    ----------
    endpoint_id : str
        The descriptive endpoint.
    randomized_unit_id : str
        The sample's ``biological_replicate_id``.
    condition : str
        The condition of the replicate's samples.
    source_row_count : int
        Rows of the source table belonging to the replicate.
    reason_code : str
        Always ``endpoint_unavailable``.
    """

    endpoint_id: str
    randomized_unit_id: str
    condition: str
    source_row_count: int
    reason_code: str


def reduce_descriptive_unit_means(
    cohort: Cohort, declaration: AnalysisEndpointDeclaration
) -> tuple[tuple[DescriptiveUnitSummary, ...], tuple[DescriptiveUnavailableUnit, ...]]:
    """Equal-weight mean of admitted objects within each biological replicate.

    Parameters
    ----------
    cohort : Cohort
        The loaded cohort.
    declaration : AnalysisEndpointDeclaration
        The descriptive endpoint; its ``source_table_role`` selects the
        per-field table or one of the cohort's object tables.

    Returns
    -------
    tuple[tuple[DescriptiveUnitSummary, ...], tuple[DescriptiveUnavailableUnit, ...]]
        One summary per replicate with at least one admitted object, and one
        unavailable entry (``endpoint_unavailable``) per replicate with none,
        in manifest order.

    Raises
    ------
    ReductionInputError
        If a cell or flag is malformed (see :func:`admit_cohort_row`) or the
        rows mix presence and absence of ``outlier_status``.

    Notes
    -----
    A descriptive endpoint has no accepted estimand, so this is the plain
    object mean a SuperPlot overlays. The unit is always the sample's
    ``biological_replicate_id``, not the cohort's declared randomized unit.
    Rows whose ``sample_id`` is not in the manifest are ignored. Rows are
    admitted through :func:`admit_cohort_row`.
    """

    if declaration.source_table_role == "per_field_summary":
        rows = cohort.per_field_rows
    else:
        rows = cohort.object_rows[declaration.source_table_role]
    samples = {sample.sample_id: sample for sample in cohort.manifest.samples}
    rows_by_unit: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        sample = samples.get(str(row.get("sample_id", "")))
        if sample is not None:
            rows_by_unit[sample.biological_replicate_id].append(row)
    outlier_policy_active = outlier_policy_active_for_rows(
        tuple(row for unit_rows in rows_by_unit.values() for row in unit_rows)
    )
    object_id_column = (
        "nucleus_id" if declaration.source_table_role == "per_nucleus" else "cilium_id"
    )
    status_columns = (
        status_columns_for_column(declaration.endpoint_id)
        if declaration.source_table_role == "per_cilium"
        else ()
    )
    units = {sample.biological_replicate_id: sample.condition for sample in samples.values()}
    summaries = []
    unavailable = []
    for unit_id, condition in units.items():
        unit_rows = tuple(rows_by_unit.get(unit_id, ()))
        values = []
        for row in unit_rows:
            inclusion = admit_cohort_row(
                row,
                declaration.endpoint_id,
                outlier_policy_active=outlier_policy_active,
                declaration=declaration,
                object_id_column=object_id_column,
                status_columns=status_columns,
            )
            if inclusion.included:
                assert inclusion.value is not None
                values.append(inclusion.value)
        if values:
            summaries.append(
                DescriptiveUnitSummary(
                    declaration.endpoint_id,
                    unit_id,
                    condition,
                    math.fsum(values) / len(values),
                    len(unit_rows),
                    len(values),
                )
            )
        else:
            unavailable.append(
                DescriptiveUnavailableUnit(
                    declaration.endpoint_id,
                    unit_id,
                    condition,
                    len(unit_rows),
                    "endpoint_unavailable",
                )
            )
    return tuple(summaries), tuple(unavailable)


def row_is_eligible(
    row: Mapping[str, object],
    declaration: AnalysisEndpointDeclaration,
    *,
    reason_code: str = "invalid_flag_value",
) -> bool:
    """Apply the endpoint's row-eligibility flag.

    Parameters
    ----------
    row : Mapping[str, object]
        One source-table row.
    declaration : AnalysisEndpointDeclaration
        The endpoint; ``declaration.row_eligibility`` names the flag column
        and the value that makes a row eligible.
    reason_code : str
        Reason code of the refusal for a malformed flag.

    Returns
    -------
    bool
        True when the endpoint declares no eligibility rule, or the flag
        equals ``eligible_when``.

    Raises
    ------
    ReductionInputError
        If the flag cell is not text that parses as ``True`` or ``False``.
    """

    rule = declaration.row_eligibility
    if rule is None:
        return True
    return _parse_flag(row.get(rule.column), rule.column, reason_code=reason_code) is (
        rule.eligible_when
    )


def _parse_flag(raw: object, column: str, *, reason_code: str = "invalid_flag_value") -> bool:
    value = parse_flag_cell(raw) if isinstance(raw, str) else None
    if value is not None:
        return value
    raise ReductionInputError(reason_code, f"{column} must be True or False.")


def excluded_by_exclusion(row: Mapping[str, object]) -> RowInclusion | None:
    """Return an exclusion decision when ``excluded_by`` leaves the object out.

    Parameters
    ----------
    row : Mapping[str, object]
        One source-table row.

    Returns
    -------
    RowInclusion or None
        An exclusion carrying the ``excluded_by`` text as its status when the
        cell is non-blank; ``None`` when it is blank or absent.

    Notes
    -----
    The ``excluded_by`` cell names why the measurement left the object out
    (an excluded image edge the object touches, a cilium below minimum
    length); a table without the column excludes nothing.
    """

    value = row.get(EXCLUDED_BY_COLUMN)
    excluded_by = "" if value is None else str(value).strip()
    if not excluded_by:
        return None
    return RowInclusion(
        False,
        None,
        EXCLUDED_BY_COLUMN,
        exclusion_status=excluded_by,
        exclusion_reason_code=EXCLUDED_BY_COLUMN,
    )


def column_requires_biological_base(name: str) -> bool:
    """Whether ``name`` is a directional scalar that requires a biological base.

    Parameters
    ----------
    name : str
        A column name; a marker-suffixed signal scalar is judged by its base
        scalar name.

    Returns
    -------
    bool
        True when the name is in :data:`BIOLOGICAL_BASE_METRICS`, contains
        ``_from_base``, ``_at_base``, ``_at_tip`` or ``base_to_tip``, or ends
        in ``_skewness_signed`` or ``_taper_ratio``.
    """

    parsed = parse_signal_scalar_column(name)
    base_name = parsed[0] if parsed is not None else name
    return (
        base_name in BIOLOGICAL_BASE_METRICS
        or "_from_base" in base_name
        or "_at_base" in base_name
        or "_at_tip" in base_name
        or "base_to_tip" in base_name
        or base_name.endswith("_skewness_signed")
        or base_name.endswith("_taper_ratio")
    )


def biological_base_exclusion(
    row: Mapping[str, object],
    *,
    biological_base_sources: frozenset[str] = BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    require_column: bool = False,
) -> RowInclusion | None:
    """Apply the biological-base provenance rule for a base-dependent column.

    Parameters
    ----------
    row : Mapping[str, object]
        One per-cilium row.
    biological_base_sources : frozenset[str]
        The ``base_designation_source`` values accepted as a biological base.
    require_column : bool
        If True (general cohort aggregation), an absent or blank
        ``base_designation_source`` cell is refused. If False (canonical and
        descriptive reducers on tables that may omit provenance columns), the
        rule applies only when the cell is populated.

    Returns
    -------
    RowInclusion or None
        An exclusion with reason ``fallback_base`` when the source is
        ``fallback_lex``, even if the numeric cell was not blanked; otherwise
        ``None``.

    Raises
    ------
    ReductionInputError
        ``missing_base_designation_source`` if the cell is absent or blank
        and ``require_column`` is True; ``invalid_base_designation_source`` if
        the cell is not text or names neither an accepted source nor
        ``fallback_lex``.
    """

    raw = row.get("base_designation_source")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if require_column:
            raise ReductionInputError(
                "missing_base_designation_source",
                "missing required aggregation column 'base_designation_source'",
            )
        return None
    if not isinstance(raw, str):
        raise ReductionInputError(
            "invalid_base_designation_source",
            "missing required aggregation column 'base_designation_source'",
        )
    valid_base_sources = frozenset(biological_base_sources) | frozenset(
        {FALLBACK_BASE_DESIGNATION_SOURCE}
    )
    if raw not in valid_base_sources:
        raise ReductionInputError(
            "invalid_base_designation_source",
            f"base_designation_source must be one of {sorted(valid_base_sources)}, got {raw!r}",
        )
    if raw == FALLBACK_BASE_DESIGNATION_SOURCE:
        return RowInclusion(False, None, "fallback_base")
    return None


def status_columns_for_column(column: str) -> tuple[tuple[str, str], ...]:
    """The producer's status and reason columns for the quantity emitting ``column``.

    Parameters
    ----------
    column : str
        A measurement column name.

    Returns
    -------
    tuple[tuple[str, str], ...]
        ``(status column, reason column)`` pairs. A marker-suffixed signal
        scalar gives its marker's ``signal__<marker_id>_status`` /
        ``_reason_code`` pair; any other column gives
        ``(<quantity>_status, <quantity>_reason_code)`` for every
        measurement-profile quantity (``ALL_QUANTITIES``) with a registered
        estimator that emits it; empty when none does.

    Notes
    -----
    A measured scalar records success or failure once per *quantity*, not once
    per column, so the status a value must be read against is the one written
    by the quantity that emitted it. A column more than one quantity can emit
    yields every matching pair so the row can be read against whichever
    emitting quantity ran.
    """

    if parse_signal_scalar_column(column) is not None:
        return (signal_source_columns(column),)
    ensure_builtin_estimators_registered()
    pairs: list[tuple[str, str]] = []
    for quantity, estimator_id in iter_registered():
        if quantity not in ALL_QUANTITIES:
            continue
        if column not in describe_estimator(quantity, estimator_id).scalar_columns:
            continue
        pair = (f"{quantity}_status", f"{quantity}_reason_code")
        if pair not in pairs:
            pairs.append(pair)
    return tuple(pairs)


def outlier_policy_active_for_rows(rows: Iterable[Mapping[str, object]]) -> bool:
    """Whether the ``outlier_status`` column is present across ``rows``.

    Parameters
    ----------
    rows : Iterable[Mapping[str, object]]
        Source-table rows.

    Returns
    -------
    bool
        True when every row carries ``outlier_status``; False when none does
        (including when there are no rows).

    Raises
    ------
    ReductionInputError
        ``mixed_outlier_policy`` if some rows carry the column and others do
        not.
    """

    presence = tuple(OUTLIER_STATUS_COLUMN in row for row in rows)
    if any(presence) and not all(presence):
        raise ReductionInputError(
            "mixed_outlier_policy",
            "outlier_status must be present on every row or absent from every row.",
        )
    return any(presence)


def _contradicted_measurement(
    row: Mapping[str, object],
    column: str,
    object_id_column: str,
) -> str:
    raw_object_id = row.get(object_id_column)
    raw_sample_id = row.get("sample_id")
    object_id = "" if raw_object_id is None else str(raw_object_id).strip()
    sample_id = "" if raw_sample_id is None else str(raw_sample_id).strip()
    located = "/".join(part for part in (sample_id, object_id) if part)
    return (
        f"{located or 'a measured object'} reports {column} as measured "
        "but the value is not a finite number"
    )


def _parse_optional_finite(
    raw: object,
    column: str,
    *,
    reason_code: str,
    message: str,
) -> float | None:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    if isinstance(raw, bool):
        raise ReductionInputError(reason_code, message)
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ReductionInputError(reason_code, message) from exc
    if not math.isfinite(value):
        raise ReductionInputError(reason_code, message)
    return value


def admit_row_value(
    row: Mapping[str, object],
    column: str,
    *,
    outlier_policy_active: bool,
    object_id_column: str = "cilium_id",
    status_columns: tuple[tuple[str, str], ...] | None = None,
    allow_blank_when_measured: bool | None = None,
    invalid_value_reason_code: str = "invalid_value",
    invalid_value_message: str | None = None,
    require_positive: bool = False,
    positive_reason_code: str = "invalid_length_value",
    require_nonnegative: bool = False,
    negative_reason_code: str = "invalid_scalar_value",
    value_validator: Callable[[float, Mapping[str, object]], None] | None = None,
) -> RowInclusion:
    """Check producer status, numeric validity, and outlier policy for one cell.

    :func:`admit_cohort_row` applies measurement exclusions, endpoint
    eligibility and biological-base checks before this step. Aggregation
    handles any additional parentage filters separately.

    Parameters
    ----------
    row : Mapping[str, object]
        One source-table row.
    column : str
        The column whose cell is admitted.
    outlier_policy_active : bool
        Whether ``outlier_status`` is applied (see
        :func:`outlier_policy_active_for_rows`).
    object_id_column : str
        The row's object identity column, used to name the object in a
        ``contradicted_measurement`` message.
    status_columns : tuple[tuple[str, str], ...] or None
        Producer ``(status, reason)`` column pairs; ``None`` resolves them
        with :func:`status_columns_for_column`.
    allow_blank_when_measured : bool or None
        Whether a blank cell is allowed under an ``ok`` status; ``None``
        allows it for signal scalars only.
    invalid_value_reason_code : str
        Reason code when the cell is not a finite number and no producer
        status says it was measured.
    invalid_value_message : str or None
        Message for that refusal; ``None`` gives ``"<column> must be a finite
        number."``.
    require_positive : bool
        Refuse a value ``<= 0``.
    positive_reason_code : str
        Reason code for that refusal.
    require_nonnegative : bool
        Refuse a value ``< 0``.
    negative_reason_code : str
        Reason code for that refusal.
    value_validator : Callable[[float, Mapping[str, object]], None] or None
        Further check of the parsed value against its row; it raises to
        refuse.

    Returns
    -------
    RowInclusion
        Excluded with the producer's reason code (or status) when every
        present producer status is other than ``ok``; excluded as
        ``missing_or_nonfinite_value`` when the cell is blank and that is
        allowed; excluded as ``outlier_status``, value kept, when the outlier
        policy is active and the row's ``outlier_status`` is not ``ok``;
        otherwise included with the parsed value.

    Raises
    ------
    ReductionInputError
        ``contradicted_measurement`` if a producer status is ``ok`` but the
        cell is not a finite number, or is blank where that is not allowed;
        ``invalid_value_reason_code`` if the cell is a boolean, unparseable or
        non-finite and no status says ``ok``; ``positive_reason_code`` or
        ``negative_reason_code`` for a value outside the required sign. Any
        exception ``value_validator`` raises propagates.

    Notes
    -----
    A blank status cell counts as ``ok``. Among excluding statuses, the first
    one other than ``skipped`` supplies the reason.
    """

    if status_columns is None:
        status_columns = status_columns_for_column(column)
    if allow_blank_when_measured is None:
        allow_blank_when_measured = _is_signal_scalar(column)

    # Producer status comes before reading the cell so an object an estimator
    # could not measure is excluded by its recorded status and reason rather
    # than by an ambiguous blank or a stale cell. When more than one quantity
    # can emit the same column (for example intensity_profile and
    # distribution_shape), any emitting quantity reporting ``ok`` marks the
    # column measured; only when every present emitter failed or was skipped is
    # the row excluded.
    present_statuses: list[tuple[str, str]] = []
    for status_column, reason_column in status_columns:
        if status_column not in row:
            continue
        raw_status = row[status_column]
        status = ("" if raw_status is None else str(raw_status).strip()) or "ok"
        raw_reason = row.get(reason_column)
        reason_code = "" if raw_reason is None else str(raw_reason).strip()
        present_statuses.append((status, reason_code))
    declared_measured = any(status == "ok" for status, _ in present_statuses)
    if present_statuses and not declared_measured:
        status, reason_code = next(
            ((s, r) for s, r in present_statuses if s != "skipped"),
            present_statuses[0],
        )
        return RowInclusion(
            False,
            None,
            reason_code or status,
            exclusion_status=status,
            exclusion_reason_code=reason_code,
        )

    message = invalid_value_message or f"{column} must be a finite number."
    try:
        value = _parse_optional_finite(
            row.get(column),
            column,
            reason_code=invalid_value_reason_code,
            message=message,
        )
    except ReductionInputError as exc:
        if declared_measured:
            raise ReductionInputError(
                "contradicted_measurement",
                _contradicted_measurement(row, column, object_id_column),
            ) from exc
        raise
    if value is None:
        if declared_measured and not allow_blank_when_measured:
            raise ReductionInputError(
                "contradicted_measurement",
                _contradicted_measurement(row, column, object_id_column),
            )
        return RowInclusion(False, None, "missing_or_nonfinite_value")

    if require_positive and value <= 0.0:
        raise ReductionInputError(positive_reason_code, f"{column} must be strictly positive.")
    if require_nonnegative and value < 0.0:
        raise ReductionInputError(negative_reason_code, f"{column} must be non-negative.")
    if value_validator is not None:
        value_validator(value, row)

    if outlier_policy_active:
        raw_outlier = row.get(OUTLIER_STATUS_COLUMN)
        outlier_status = "" if raw_outlier is None else str(raw_outlier).strip()
        if outlier_status != "ok":
            return RowInclusion(
                False,
                value,
                "outlier_status",
                included_by_outlier_filter=False,
                exclusion_status=outlier_status,
                exclusion_reason_code="outlier_status",
            )
    return RowInclusion(True, value, "", included_by_outlier_filter=True)


def admit_cohort_row(
    row: Mapping[str, object],
    column: str,
    *,
    outlier_policy_active: bool,
    declaration: AnalysisEndpointDeclaration | None = None,
    eligibility_reason_code: str = "invalid_flag_value",
    object_id_column: str = "cilium_id",
    status_columns: tuple[tuple[str, str], ...] | None = None,
    requires_biological_base: bool | None = None,
    biological_base_sources: frozenset[str] = BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    require_base_source_column: bool = False,
    allow_blank_when_measured: bool | None = None,
    invalid_value_reason_code: str = "invalid_value",
    invalid_value_message: str | None = None,
    require_positive: bool = False,
    positive_reason_code: str = "invalid_length_value",
    require_nonnegative: bool = False,
    negative_reason_code: str = "invalid_scalar_value",
    value_validator: Callable[[float, Mapping[str, object]], None] | None = None,
) -> RowInclusion:
    """Decide whether one cohort row's ``column`` value counts toward its unit.

    The single row-admission rule shared by reduction and aggregation.

    Parameters
    ----------
    row : Mapping[str, object]
        One source-table row.
    column : str
        The column admitted.
    outlier_policy_active : bool
        Whether ``outlier_status`` is applied.
    declaration : AnalysisEndpointDeclaration or None
        The endpoint, whose row-eligibility flag is applied when it declares
        one.
    eligibility_reason_code : str
        Reason code when the eligibility flag is malformed.
    object_id_column : str
        The row's object identity column.
    status_columns : tuple[tuple[str, str], ...] or None
        Producer status column pairs; ``None`` resolves them from ``column``.
    requires_biological_base : bool or None
        Whether the biological-base rule applies; ``None`` decides from the
        column name with :func:`column_requires_biological_base`.
    biological_base_sources : frozenset[str]
        Accepted biological-base sources.
    require_base_source_column : bool
        Refuse a row whose ``base_designation_source`` is absent or blank.
    allow_blank_when_measured : bool | None
        Accept blank cells under an ``ok`` status. None allows this only
        for signal scalars.
    invalid_value_reason_code : str
        Reason for invalid numeric content without an ``ok`` status.
    invalid_value_message : str | None
        Override the numeric error message from :func:`admit_row_value`.
    require_positive : bool
        Require a value greater than zero.
    positive_reason_code : str
        Reason for rejecting a nonpositive value.
    require_nonnegative : bool
        Require a value of at least zero.
    negative_reason_code : str
        Reason for rejecting a negative value.
    value_validator : Callable[[float, Mapping[str, object]], None] | None
        Additional check of the parsed value and row. Its exceptions propagate.

    Returns
    -------
    RowInclusion
        The admission decision.

    Raises
    ------
    ReductionInputError
        If the eligibility flag, the base provenance or the cell is malformed
        (see :func:`row_is_eligible`, :func:`biological_base_exclusion`,
        :func:`admit_row_value`).

    Notes
    -----
    Evaluation order:

    1. Measurement-level exclusion (``excluded_by``), decided before parsing
       any cell so an excluded object never poisons the cohort.
    2. Endpoint row-eligibility flag (reason ``row_ineligible``).
    3. Biological-base provenance, when the column or the caller requires it.
    4. Producer status columns, numeric parsing and validation, and outlier
       status (:func:`admit_row_value`).
    """

    excluded = excluded_by_exclusion(row)
    if excluded is not None:
        return excluded
    if declaration is not None and not row_is_eligible(
        row, declaration, reason_code=eligibility_reason_code
    ):
        return RowInclusion(False, None, "row_ineligible")
    needs_base = (
        column_requires_biological_base(column)
        if requires_biological_base is None
        else requires_biological_base
    )
    if needs_base:
        base_excluded = biological_base_exclusion(
            row,
            biological_base_sources=biological_base_sources,
            require_column=require_base_source_column,
        )
        if base_excluded is not None:
            return base_excluded
    return admit_row_value(
        row,
        column,
        outlier_policy_active=outlier_policy_active,
        object_id_column=object_id_column,
        status_columns=status_columns,
        allow_blank_when_measured=allow_blank_when_measured,
        invalid_value_reason_code=invalid_value_reason_code,
        invalid_value_message=invalid_value_message,
        require_positive=require_positive,
        positive_reason_code=positive_reason_code,
        require_nonnegative=require_nonnegative,
        negative_reason_code=negative_reason_code,
        value_validator=value_validator,
    )


def reduce_randomized_units(
    cohort: Cohort,
    specification: CanonicalAnalysisSpecification,
    member_id: str,
) -> RandomizedUnitReduction:
    """Reduce a cohort to one endpoint value per randomized unit.

    Parameters
    ----------
    cohort : Cohort
        The loaded, verified cohort.
    specification : CanonicalAnalysisSpecification
        The two-condition analysis.
    member_id : str
        The family member whose endpoint is reduced.

    Returns
    -------
    RandomizedUnitReduction
        Unit summaries and unavailable units, each ordered reference
        condition first and then by randomized-unit id. Samples of any other
        condition are ignored.

    Raises
    ------
    ReductionInputError
        ``endpoint_request_mismatch`` or ``randomization_unit_mismatch`` if
        the cohort was loaded for another endpoint request or randomization
        field; ``duplicate_sample_id``, ``missing_randomized_unit``,
        ``randomized_unit_condition_conflict`` or
        ``missing_required_identity`` for malformed sample declarations;
        ``malformed_source_row`` or ``undeclared_source_sample`` for a source
        row that is not a mapping or names an undeclared sample;
        ``unsupported_source_table`` or ``unsupported_endpoint`` when no
        reducer exists; ``duplicate_per_field_evidence`` when a sample has
        more than one per-field row, ``missing_nucleus_count_column`` or
        ``invalid_nucleus_counts`` for per-field count columns that are
        absent, not non-negative integers, or ciliated above eligible; and
        the row-admission refusals of :func:`admit_cohort_row`.

    Notes
    -----
    Endpoint reducers:

    - cilium length endpoints: equal-weight mean over the unit's cilia;
    - ``percent_ciliated``: summed ciliated nuclei over summed eligible
      nuclei across the unit's fields (a fraction);
    - ``cilia_per_100_nuclei``: ``100 * sum(cilia_included) /
      sum(total_nuclei)`` across the unit's fields;
    - signal scalars: equal-weight mean over cilia, or the mean of logs on
      the log-ratio scale;
    - detector-unit intensities: the median over cilia when the endpoint's
      reducer is the median reducer, otherwise the mean, with clipping bounds;
    - nucleus morphology: equal-weight mean over admitted nuclei.

    A per-field endpoint is unverifiable for a unit when one of its samples
    has no per-field row or a row with a missing count, and unavailable when
    its denominator sums to zero.
    """

    endpoint = specification.endpoint_for_member(member_id)
    if cohort.request != endpoint.endpoint_request:
        raise ReductionInputError(
            "endpoint_request_mismatch",
            "Loaded cohort endpoint request does not match the analysis endpoint request.",
        )
    actual_unit_field = cohort.study_design.randomization_row_field
    if actual_unit_field != specification.design.randomized_unit:
        raise ReductionInputError(
            "randomization_unit_mismatch",
            "Loaded cohort randomization unit does not match the analysis specification.",
        )

    sample_to_unit, declared_units = _declared_units(
        cohort.manifest.samples,
        actual_unit_field,
        allowed_conditions={
            specification.design.reference_condition,
            specification.design.condition,
        },
    )
    summaries, unavailable = _reduce_for_endpoint(endpoint, cohort, declared_units, sample_to_unit)
    condition_order = {
        specification.design.reference_condition: 0,
        specification.design.condition: 1,
    }
    summary_key = lambda value: (  # noqa: E731
        condition_order[value.condition],
        value.randomized_unit_id,
    )
    return RandomizedUnitReduction(
        endpoint_id=endpoint.endpoint_id,
        summaries=tuple(sorted(summaries, key=summary_key)),
        unavailable_units=tuple(sorted(unavailable, key=summary_key)),
    )


def _declared_units(samples, unit_field: str, *, allowed_conditions: set[str]):
    sample_to_unit: dict[str, tuple[str, str] | None] = {}
    grouped_samples: dict[str, list[str]] = defaultdict(list)
    condition_by_unit: dict[str, str] = {}
    for sample in samples:
        sample_id = _identity_text(getattr(sample, "sample_id", None), "sample_id")
        if sample_id in sample_to_unit:
            raise ReductionInputError(
                "duplicate_sample_id",
                f"Cohort contains duplicate sample_id {sample_id!r}.",
            )
        condition = _identity_text(getattr(sample, "condition", None), "condition")
        if condition not in allowed_conditions:
            sample_to_unit[sample_id] = None
            continue
        raw_unit_id = getattr(sample, unit_field, None)
        if isinstance(raw_unit_id, bool) or not isinstance(raw_unit_id, (str, int)):
            raise ReductionInputError(
                "missing_randomized_unit",
                f"Sample {sample_id!r} lacks declared randomized unit {unit_field!r}.",
            )
        unit_id = str(raw_unit_id)
        if not unit_id.strip():
            raise ReductionInputError(
                "missing_randomized_unit",
                f"Sample {sample_id!r} lacks declared randomized unit {unit_field!r}.",
            )
        prior = condition_by_unit.setdefault(unit_id, condition)
        if prior != condition:
            raise ReductionInputError(
                "randomized_unit_condition_conflict",
                f"Randomized unit {unit_id!r} occurs in more than one condition.",
            )
        sample_to_unit[sample_id] = (unit_id, condition)
        grouped_samples[unit_id].append(sample_id)
    declared_units = {
        unit_id: _DeclaredUnit(
            condition=condition_by_unit[unit_id],
            sample_ids=tuple(sorted(sample_ids)),
        )
        for unit_id, sample_ids in grouped_samples.items()
    }
    return sample_to_unit, declared_units


def _group_source_rows(rows, sample_to_unit):
    rows_by_unit: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    seen_samples: dict[str, int] = defaultdict(int)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ReductionInputError(
                "malformed_source_row",
                f"Source row {index} must be a mapping.",
            )
        sample_id = _identity_text(row.get("sample_id"), f"source row {index} sample_id")
        if sample_id not in sample_to_unit:
            raise ReductionInputError(
                "undeclared_source_sample",
                f"Source row references undeclared sample {sample_id!r}.",
            )
        identity = sample_to_unit[sample_id]
        if identity is None:
            continue
        unit_id, _ = identity
        rows_by_unit[unit_id].append(row)
        seen_samples[sample_id] += 1
    return rows_by_unit, seen_samples


def _reduce_length(column, declared_units, rows_by_unit):
    """Equal-weight mean over a unit's measured cilia of one length column.

    ``column`` is the tip-to-tip length or the centerline length; both are
    arclengths in micrometres, strictly positive wherever measured, and are
    reduced alike. A unit with no measured cilium is reported unavailable,
    not given a length of zero.
    """

    summaries: list[RandomizedUnitSummary] = []
    unavailable: list[UnavailableRandomizedUnit] = []
    all_rows = tuple(row for rows in rows_by_unit.values() for row in rows)
    outlier_policy_active = outlier_policy_active_for_rows(all_rows)
    status_columns = status_columns_for_column(column)
    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        values: list[float] = []
        for row in rows:
            inclusion = admit_cohort_row(
                row,
                column,
                outlier_policy_active=outlier_policy_active,
                object_id_column="cilium_id",
                status_columns=status_columns,
                requires_biological_base=False,
                invalid_value_reason_code="invalid_length_value",
                invalid_value_message=f"{column} must be a finite real number.",
                require_positive=True,
                positive_reason_code="invalid_length_value",
            )
            if inclusion.included:
                assert inclusion.value is not None
                values.append(inclusion.value)
        if not values:
            unavailable.append(
                UnavailableRandomizedUnit(
                    endpoint_id=column,
                    randomized_unit_id=unit_id,
                    condition=unit.condition,
                    source_row_count=len(rows),
                    reason_code="length_endpoint_unavailable",
                )
            )
            continue
        summaries.append(
            RandomizedUnitSummary(
                endpoint_id=column,
                randomized_unit_id=unit_id,
                condition=unit.condition,
                value=math.fsum(values) / len(values),
                source_row_count=len(rows),
                eligible_observation_count=len(values),
            )
        )
    return summaries, unavailable


def _reduce_percent(declared_units, rows_by_unit, seen_samples, request):
    declaration = get_analysis_endpoint_declaration("percent_ciliated")
    numerator_column, denominator_column = declaration.required_columns_for(request)
    summaries: list[RandomizedUnitSummary] = []
    unavailable: list[UnavailableRandomizedUnit] = []
    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        duplicated_samples = tuple(
            sample_id for sample_id in unit.sample_ids if seen_samples[sample_id] > 1
        )
        if duplicated_samples:
            raise ReductionInputError(
                "duplicate_per_field_evidence",
                "A sample contributes more than one per-field ciliation row: "
                f"{duplicated_samples!r}.",
            )
        if any(seen_samples[sample_id] == 0 for sample_id in unit.sample_ids):
            unavailable.append(
                UnavailableRandomizedUnit(
                    endpoint_id="percent_ciliated",
                    randomized_unit_id=unit_id,
                    condition=unit.condition,
                    source_row_count=len(rows),
                    reason_code="percent_endpoint_unverifiable",
                )
            )
            continue
        counts: list[tuple[int, int]] = []
        unresolved = False
        for row in rows:
            if numerator_column not in row or denominator_column not in row:
                raise ReductionInputError(
                    "missing_nucleus_count_column",
                    "Per-field source row lacks a required nucleus count column.",
                )
            numerator = row[numerator_column]
            denominator = row[denominator_column]
            if numerator is None or denominator is None:
                unresolved = True
                continue
            ciliated = _nonnegative_integer(numerator, "ciliated nucleus count")
            eligible = _nonnegative_integer(denominator, "eligible nucleus count")
            if ciliated > eligible:
                raise ReductionInputError(
                    "invalid_nucleus_counts",
                    "Ciliated nucleus count cannot exceed eligible nucleus count.",
                )
            counts.append((ciliated, eligible))
        if unresolved:
            reason = "percent_endpoint_unverifiable"
        else:
            ciliated_total = sum(count[0] for count in counts)
            eligible_total = sum(count[1] for count in counts)
            if eligible_total > 0:
                summaries.append(
                    RandomizedUnitSummary(
                        endpoint_id="percent_ciliated",
                        randomized_unit_id=unit_id,
                        condition=unit.condition,
                        value=ciliated_total / eligible_total,
                        source_row_count=len(rows),
                        eligible_observation_count=eligible_total,
                        ciliated_nuclei=ciliated_total,
                        eligible_nuclei=eligible_total,
                    )
                )
                continue
            reason = "percent_endpoint_unavailable"
        unavailable.append(
            UnavailableRandomizedUnit(
                endpoint_id="percent_ciliated",
                randomized_unit_id=unit_id,
                condition=unit.condition,
                source_row_count=len(rows),
                reason_code=reason,
            )
        )
    return summaries, unavailable


def _reduce_for_endpoint(endpoint, cohort, declared_units, sample_to_unit):
    declaration = get_analysis_endpoint_declaration(endpoint.endpoint_id)
    if declaration.source_table_role == "per_cilium":
        rows = cohort.per_cilium_rows
    elif declaration.source_table_role == "per_field_summary":
        rows = cohort.per_field_rows
    elif declaration.source_table_role == "per_nucleus":
        rows = cohort.object_rows["per_nucleus"]
    else:
        raise ReductionInputError("unsupported_source_table", declaration.source_table_role)
    rows_by_unit, seen_samples = _group_source_rows(rows, sample_to_unit)
    if endpoint.endpoint_id in CILIUM_LENGTH_ENDPOINT_IDS:
        return _reduce_length(endpoint.endpoint_id, declared_units, rows_by_unit)
    if endpoint.endpoint_id == "percent_ciliated":
        return _reduce_percent(
            declared_units, rows_by_unit, seen_samples, endpoint.endpoint_request
        )
    if endpoint.endpoint_id == "cilia_per_100_nuclei":
        return _reduce_cilia_per_100_nuclei(declared_units, rows_by_unit, seen_samples)
    if _is_signal_scalar(endpoint.endpoint_id):
        return _reduce_signal_scalar(
            endpoint.endpoint_id,
            declared_units,
            rows_by_unit,
            log_scale=endpoint.unit_value_scale == "log_ratio",
        )
    if is_detector_unit_intensity_endpoint(endpoint.endpoint_id):
        return _reduce_detector_unit_intensity(
            endpoint.endpoint_id,
            declared_units,
            rows_by_unit,
            median=endpoint.reducer_id == MEDIAN_REDUCER_ID,
        )
    if declaration.source_table_role == "per_nucleus":
        return _reduce_nucleus_morphology(endpoint.endpoint_id, declared_units, rows_by_unit)
    raise ReductionInputError("unsupported_endpoint", f"No reducer for {endpoint.endpoint_id!r}.")


def _is_signal_scalar(endpoint_id: str) -> bool:
    return endpoint_id in SIGNAL_SCALAR_IDS or parse_signal_scalar_column(endpoint_id) is not None


def _reduce_signal_scalar(column, declared_units, rows_by_unit, *, log_scale):
    """Equal-weight mean over cilia per unit, of the value or of its log.

    A blank cell is a cilium the scalar was not determined for and is
    skipped: an undetermined base blanks every ratio that needs one and a
    determined base blanks the end-disparity ratio; a cilium with no local
    background, one whose compared regions do not both read above it, and,
    for the ratios against the shaft and the neck, one shorter than four
    end windows have no ratio either. A ratio of exactly zero has no
    logarithm and is left out of the log-scale mean like a blank, with the
    unit's eligible count saying so. A non-finite or negative value is a
    malformed table and is refused. On the log scale the unit value is the
    log of the geometric mean over its cilia.
    """

    summaries: list[RandomizedUnitSummary] = []
    unavailable: list[UnavailableRandomizedUnit] = []
    outlier_policy_active = outlier_policy_active_for_rows(
        tuple(row for rows in rows_by_unit.values() for row in rows)
    )
    status_columns = status_columns_for_column(column)
    negative_reason_code = "invalid_ratio_value" if log_scale else "invalid_scalar_value"
    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        values: list[float] = []
        for row in rows:
            inclusion = admit_cohort_row(
                row,
                column,
                outlier_policy_active=outlier_policy_active,
                object_id_column="cilium_id",
                status_columns=status_columns,
                require_nonnegative=True,
                negative_reason_code=negative_reason_code,
            )
            if not inclusion.included:
                continue
            assert inclusion.value is not None
            value = inclusion.value
            if log_scale:
                if value == 0.0:
                    continue
                value = math.log(value)
            values.append(value)
        if not values:
            unavailable.append(
                UnavailableRandomizedUnit(
                    endpoint_id=column,
                    randomized_unit_id=unit_id,
                    condition=unit.condition,
                    source_row_count=len(rows),
                    reason_code="signal_scalar_unavailable",
                )
            )
            continue
        summaries.append(
            RandomizedUnitSummary(
                endpoint_id=column,
                randomized_unit_id=unit_id,
                condition=unit.condition,
                value=math.fsum(values) / len(values),
                source_row_count=len(rows),
                eligible_observation_count=len(values),
            )
        )
    return summaries, unavailable


def _median_of(values: list[float]) -> float:
    """The median of a non-empty list; the mean of the two middle values for an even count."""

    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _reduce_detector_unit_intensity(column, declared_units, rows_by_unit, *, median=False):
    """Per-unit summary over cilia of a detector-unit intensity or channel ratio.

    With ``median``, the contract every detector-unit intensity declares, the
    median over the unit's cilia (the mean of the two middle values for an
    even count); otherwise their equal-weight mean.

    A blank cell is a cilium the intensity was not determined for and is
    skipped. The sign is kept: an intensity with the local background taken
    off is negative wherever the cilium reads below its surroundings, and
    dropping those cilia would bias the summary upward. A non-finite cell is
    a malformed table and is refused.

    Each summary also carries how far clipping can move it. Every counted
    cilium is judged by :func:`ciliascope.analysis.clipping.censoring_for_cilium`;
    the upper bound is the same summary with each cilium open above set to
    plus infinity, the lower bound with each cilium open below set to minus
    infinity, so a median's bound is finite exactly when fewer than half of
    the unit's cilia are open on that side.
    """

    summarize = _median_of if median else (lambda values: math.fsum(values) / len(values))
    summaries: list[RandomizedUnitSummary] = []
    unavailable: list[UnavailableRandomizedUnit] = []
    outlier_policy_active = outlier_policy_active_for_rows(
        tuple(row for rows in rows_by_unit.values() for row in rows)
    )
    status_columns = status_columns_for_column(column)
    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        values: list[float] = []
        censoring: list[Censoring] = []
        for row in rows:
            inclusion = admit_cohort_row(
                row,
                column,
                outlier_policy_active=outlier_policy_active,
                object_id_column="cilium_id",
                status_columns=status_columns,
            )
            if not inclusion.included:
                continue
            assert inclusion.value is not None
            values.append(inclusion.value)
            try:
                censoring.append(censoring_for_cilium(row, column))
            except ClippingEvidenceError as error:
                raise ReductionInputError("invalid_clipping_value", str(error)) from error
        if not values:
            unavailable.append(
                UnavailableRandomizedUnit(
                    endpoint_id=column,
                    randomized_unit_id=unit_id,
                    condition=unit.condition,
                    source_row_count=len(rows),
                    reason_code="intensity_endpoint_unavailable",
                )
            )
            continue
        upper = [math.inf if side.right else value for value, side in zip(values, censoring)]
        lower = [-math.inf if side.left else value for value, side in zip(values, censoring)]
        summaries.append(
            RandomizedUnitSummary(
                endpoint_id=column,
                randomized_unit_id=unit_id,
                condition=unit.condition,
                value=summarize(values),
                source_row_count=len(rows),
                eligible_observation_count=len(values),
                clipping_bound_low=summarize(lower),
                clipping_bound_high=summarize(upper),
                right_censored_cilia=sum(side.right for side in censoring),
                left_censored_cilia=sum(side.left for side in censoring),
                censored_cilia=sum(side.right or side.left for side in censoring),
            )
        )
    return summaries, unavailable


def _reduce_nucleus_morphology(quantity, declared_units, rows_by_unit):
    summaries = []
    unavailable = []
    declaration = get_analysis_endpoint_declaration(quantity)
    outlier_policy_active = outlier_policy_active_for_rows(
        tuple(row for rows in rows_by_unit.values() for row in rows)
    )

    def _validate_nucleus(value: float, row: Mapping[str, object]) -> None:
        if not _nucleus_value_admissible(quantity, value, row):
            raise ReductionInputError(
                "invalid_nucleus_value",
                f"{quantity} is outside its admissible range.",
            )

    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        values = []
        for row in rows:
            inclusion = admit_cohort_row(
                row,
                quantity,
                outlier_policy_active=outlier_policy_active,
                declaration=declaration,
                eligibility_reason_code="invalid_nucleus_value",
                object_id_column="nucleus_id",
                status_columns=(),
                requires_biological_base=False,
                invalid_value_reason_code="invalid_nucleus_value",
                invalid_value_message=f"{quantity} must be finite and admissible.",
                value_validator=_validate_nucleus,
            )
            if inclusion.included:
                assert inclusion.value is not None
                values.append(inclusion.value)
        if values:
            summaries.append(
                RandomizedUnitSummary(
                    quantity,
                    unit_id,
                    unit.condition,
                    math.fsum(values) / len(values),
                    len(rows),
                    len(values),
                )
            )
        else:
            unavailable.append(
                UnavailableRandomizedUnit(
                    quantity,
                    unit_id,
                    unit.condition,
                    len(rows),
                    "morphology_endpoint_unavailable",
                )
            )
    return summaries, unavailable


def _nucleus_value_admissible(quantity: str, value: float, row: Mapping[str, object]) -> bool:
    """Whether a nucleus morphology value lies in its quantity's admissible range.

    Area is strictly positive; the second-moment axes may be exactly zero for
    a single-pixel mask, with the minor axis bounded by the major axis of the
    same row; eccentricity lies in [0, 1]; solidity lies in (0, 1]. A value
    outside its range is a malformed measurement, not a missing one.
    """

    if not math.isfinite(value):
        return False
    if quantity == "nucleus_visible_area_um2":
        return value > 0
    if quantity == "nucleus_axis_major_length_um":
        return value >= 0
    if quantity == "nucleus_axis_minor_length_um":
        try:
            major = float(row.get("nucleus_axis_major_length_um"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ReductionInputError(
                "invalid_nucleus_value",
                f"{quantity} requires a finite major axis on the same row.",
            ) from exc
        return value >= 0 and math.isfinite(major) and value <= major
    if quantity == "nucleus_eccentricity":
        return 0 <= value <= 1
    if quantity == "nucleus_solidity":
        return 0 < value <= 1
    raise ReductionInputError("unsupported_endpoint", f"No admissible range for {quantity!r}.")


def _reduce_cilia_per_100_nuclei(declared_units, rows_by_unit, seen_samples):
    summaries = []
    unavailable = []
    for unit_id, unit in declared_units.items():
        rows = tuple(rows_by_unit.get(unit_id, ()))
        duplicated = tuple(sample for sample in unit.sample_ids if seen_samples[sample] > 1)
        if duplicated:
            raise ReductionInputError(
                "duplicate_per_field_evidence",
                f"A sample contributes more than one per-field burden row: {duplicated!r}.",
            )
        if any(seen_samples[sample] == 0 for sample in unit.sample_ids):
            reason = "burden_endpoint_unverifiable"
        else:
            total_cilia = total_nuclei = 0
            unresolved = False
            for row in rows:
                # The numerator counts the cilia the field's statistics count:
                # a cilium touching an image edge the profile excludes is
                # left out of it, as a nucleus touching one is left out of
                # total_nuclei.
                if "cilia_included" not in row or "total_nuclei" not in row:
                    raise ReductionInputError(
                        "missing_nucleus_count_column",
                        "Per-field source row lacks a required burden count column.",
                    )
                if row["cilia_included"] in (None, "") or row["total_nuclei"] in (None, ""):
                    unresolved = True
                    continue
                total_cilia += _nonnegative_integer(row["cilia_included"], "cilia_included")
                total_nuclei += _nonnegative_integer(row["total_nuclei"], "total_nuclei")
            if unresolved:
                reason = "burden_endpoint_unverifiable"
            elif total_nuclei:
                summaries.append(
                    RandomizedUnitSummary(
                        "cilia_per_100_nuclei",
                        unit_id,
                        unit.condition,
                        100 * total_cilia / total_nuclei,
                        len(rows),
                        total_nuclei,
                        total_cilia=total_cilia,
                        total_nuclei=total_nuclei,
                    )
                )
                continue
            else:
                reason = "burden_endpoint_unavailable"
        unavailable.append(
            UnavailableRandomizedUnit(
                "cilia_per_100_nuclei", unit_id, unit.condition, len(rows), reason
            )
        )
    return summaries, unavailable


def _identity_text(value: object, field_name: str) -> str:
    """Shared non-empty text, reported as a missing identity by this layer."""

    try:
        return require_text(value, field_name)
    except (TypeError, ValueError) as exc:
        raise ReductionInputError(
            "missing_required_identity",
            f"{field_name} must be populated text.",
        ) from exc


def _nonnegative_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReductionInputError(
            "invalid_nucleus_counts",
            f"{field_name} must be a nonnegative integer.",
        )
    return value


__all__ = [
    "BIOLOGICAL_BASE_METRICS",
    "RandomizedUnitReduction",
    "ReductionInputError",
    "RowInclusion",
    "UnavailableRandomizedUnit",
    "admit_cohort_row",
    "admit_row_value",
    "biological_base_exclusion",
    "column_requires_biological_base",
    "excluded_by_exclusion",
    "outlier_policy_active_for_rows",
    "reduce_randomized_units",
    "status_columns_for_column",
]
