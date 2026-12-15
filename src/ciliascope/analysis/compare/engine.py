"""Run comparison projects through verified replicate-level analyses.

The unit of analysis is the biological replicate: each replicate's objects
(cilia, nuclei, or fields for a rate) are reduced to one value by the
measurement's declared reducer, and only those replicate values enter a
test. Images whose replicate is assumed are summarized and drawn but never
tested. The tests are delegated to :mod:`ciliascope.analysis.service` and
:mod:`ciliascope.analysis.matched_replicates`; the routes are listed in
:func:`run_project`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Literal

import numpy as np

import ciliascope
from ciliascope.analysis.availability import (
    ELIGIBILITY_REASONS,
    AvailabilityIntegrityError,
    EndpointUnavailableEverywhereError,
    unavailable_everywhere_text,
)
from ciliascope.analysis.clipping import (
    CLIPPING_UNBOUNDED,
    Censoring,
    ClippingEvidenceError,
    censoring_for_cilium,
    difference_bounds,
    is_unbounded,
    unbounded_detail,
)
from ciliascope.analysis.cohort_loader import Cohort, CohortLoader
from ciliascope.analysis.compare.comparison_notices import (
    assumed_replicate_notice,
    assumed_replicate_reason,
    low_unit_count_notice,
    summary_only_notice,
)
from ciliascope.analysis.matched_replicates import (
    PairedContrastResult,
    RandomizedBlockResult,
    run_matched_replicates_kernel,
)
from ciliascope.analysis.multigroup import (
    DescriptiveContrastResult,
    DescriptiveOmnibusResult,
    IndependentMultiGroupDesign,
    MultiGroupAnalysisResult,
    MultiGroupAnalysisSpecification,
    PlannedContrast,
    PlannedContrastFamily,
    PlannedContrastResult,
    WelchOmnibusResult,
)
from ciliascope.analysis.multigroup_reduction import reduce_multigroup_randomized_units
from ciliascope.analysis.reduction import (
    ReductionInputError,
    reduce_descriptive_unit_means,
    row_is_eligible,
)
from ciliascope.analysis.result import (
    DescriptiveOnlyResult,
    InferentialResult,
    InvalidResult,
    RefusedResult,
)
from ciliascope.analysis.service import (
    run_canonical_analysis,
    run_multigroup_analysis,
    topology_refusal_for_manifest,
)
from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    ComparisonFamilySpecification,
    ComparisonMember,
    ConfidenceSpecification,
    EndpointAnalysisSpecification,
    IndependentTwoGroupDesign,
    canonical_endpoint_contract,
    is_canonical_endpoint,
    is_detector_unit_intensity_endpoint,
)
from ciliascope.contracts.analysis_endpoints import (
    CILIUM_LENGTH_ENDPOINT_IDS,
    AnalysisEndpointDeclaration,
    get_analysis_endpoint_declaration,
)
from ciliascope.contracts.measurement_profile import row_is_excluded
from ciliascope.name_lists import DESIGN_NAMES_SHOWN, some_names

from .binned_profiles import BinnedProfileReduction, reduce_binned_profiles
from .cohort_bridge import (
    cohort_sample_id,
    derive_cohort_manifest,
    endpoint_request_for,
    replicate_unit_id,
)
from .families import (
    MeasurementFamily,
    available_families,
    binned_family_parts,
    family,
    profile_family_marker,
)
from .pairing import replicate_label_key
from .profile_reduction import GRID, MarkerProfileReduction, reduce_marker_profiles
from .project import ASSUMED_REPLICATE_LABEL, AnalysisProject
from .readout import (
    DESCRIPTIVE_METHOD_LABEL,
    descriptive_method_label,
    method_label,
    replicate_value_word,
)
from .run_folder import RunFolder, distinct_run_names, read_run_folder
from .validation import ValidationReport, validate_project

OutcomeStatus = Literal["inferential", "descriptive_only", "refused", "invalid"]
Design = Literal["independent", "matched_replicates"]
"""How the replicates of different groups relate: unrelated (``independent``),
or one experiment per Replicate label across groups (``matched_replicates``)."""
AssumedReplicate = Literal["sole", "beside_declared"]
"""How a group's assumed replicate stands: as the group's only replicate
(``sole``), or shown beside declared replicates and not counted among them
(``beside_declared``)."""


@dataclass(frozen=True)
class UnitValue:
    """One randomized unit's reduced value.

    Rates (percent ciliated, cilia per 100 nuclei) are carried in percent so
    the unit, its group mean, its plotted fields, and the contrast in
    percentage points all share one scale. A log-scale family's value is
    shown as the replicate's geometric mean.

    Attributes
    ----------
    group, replicate : str
        The unit's condition and Replicate label.
    value : float
        The replicate's reduced value.
    object_count : int
        Eligible objects behind the value.
    image_count : int
        Images of the replicate in the cohort.
    numerator, denominator : int or None
        For ``percent_ciliated`` the ciliated and eligible nuclei; for
        ``cilia_per_100_nuclei`` the cilia and nuclei; ``None`` otherwise.

    The remaining fields are described where they are declared.
    """

    group: str
    replicate: str
    value: float
    object_count: int
    image_count: int
    numerator: int | None = None
    denominator: int | None = None
    assumed: bool = False
    """The replicate is the group's assumed one, not a declared replicate."""
    clipping_bound_low: float | None = None
    """For a detector-unit intensity, the lowest value clipping leaves possible
    for ``value`` (``-inf`` when unbounded); ``None`` for any other measurement.
    A bound on the unclipped value, not a confidence limit."""
    clipping_bound_high: float | None = None
    """The highest value clipping leaves possible (``inf`` when unbounded)."""
    right_censored_cilia: int | None = None
    """Cilia whose true value clipping leaves open above their record."""
    left_censored_cilia: int | None = None
    """Cilia whose true value clipping leaves open below their record."""
    censored_cilia: int | None = None
    """Cilia clipping leaves open on either side, each counted once."""


@dataclass(frozen=True)
class ObjectValue:
    """One object's measurement in a particular image and run.

    Attributes
    ----------
    group, replicate : str
        Group and replicate labels of the image.
    sample_id : str
        Image name within the run. The same name may occur in other runs.
    object_id : str
        Identifier of the object within the image.
    value : float
        Measurement on the endpoint's scale.
    run_id : str
        Identifies the run that measured the image.
    clipping : Censoring | None
        Open sides of a detector-unit intensity due to clipping. Unknown
        clipping counts as open. None for other measurements.
    """

    group: str
    replicate: str
    sample_id: str
    object_id: str
    value: float
    run_id: str
    clipping: Censoring | None = None


@dataclass(frozen=True)
class GroupSummary:
    """One group's counted replicates, summarized.

    Attributes
    ----------
    group : str
        The condition.
    mean : float or None
        The arithmetic mean (:func:`math.fsum` over the count) of the counted
        replicates' values; a geometric mean when shown for a log-scale
        family; ``None`` when no replicate counts. Profile and bin outcomes
        leave it ``None``.
    replicate_count, image_count, object_count : int
        Counted replicates (or wells), their images, and their objects.
    unavailable_replicates : tuple of (str, str)
        ``(replicate, reason_code)`` for each replicate with no usable value.

    The remaining fields are described where they are declared.
    """

    group: str
    mean: float | None
    replicate_count: int
    image_count: int
    object_count: int
    unavailable_replicates: tuple[tuple[str, str], ...] = ()
    assumed_replicate: AssumedReplicate | None = None
    """``None`` when every replicate of the group is declared.

    With ``sole`` the counts and mean are the assumed replicate's. With
    ``beside_declared`` they are the declared replicates' only: the assumed
    one is among the outcome's units, marked, and counted nowhere else.
    """
    excluded_object_count: int = 0
    """Objects of the counted replicates the measurement left out of every
    statistic (named in their rows' ``excluded_by``); not in ``object_count``."""
    clipping_bound_low: float | None = None
    """For a detector-unit intensity, the mean of the counted replicates'
    lower clipping bounds: the lowest ``mean`` clipping leaves possible
    (``-inf`` when unbounded). Not a confidence limit; ``None`` for any other
    measurement."""
    clipping_bound_high: float | None = None
    """The mean of the counted replicates' upper clipping bounds."""
    right_censored_cilia: int | None = None
    """Cilia of the counted replicates clipping leaves open above their record."""
    left_censored_cilia: int | None = None
    """Cilia of the counted replicates clipping leaves open below their record."""
    censored_cilia: int | None = None
    """Cilia of the counted replicates clipping leaves open on either side,
    each counted once; out of ``object_count``."""


@dataclass(frozen=True)
class ContrastOutcome:
    """Condition minus reference, in percentage points for ciliation or as a fold change
    for log-scale families. Statistics and Hedges’ g stay on the test scale. Adjust
    p-values over the planned contrasts.
    """

    contrast_id: str
    reference: str
    condition: str
    status: OutcomeStatus
    estimate: float | None
    interval: tuple[float, float] | None
    statistic: float | None
    degrees_of_freedom: float | None
    p_value: float | None
    adjusted_p_value: float | None
    hedges_g: float | None
    reason_code: str | None
    detail: str | None
    design: Design = "independent"
    matched_replicates: tuple[str, ...] = ()
    """With matched replicates, the labels both groups hold, which the
    contrast pairs; empty for an independent contrast."""
    unmatched_replicates: tuple[tuple[str, str], ...] = ()
    """With matched replicates, each label that has a value in only one of
    the two groups, with that group; it is drawn and enters no statistic."""
    reference_mean: float | None = None
    condition_mean: float | None = None
    """With matched replicates, the two groups' means over the matched
    replicates, whose difference is ``estimate``; the groups table keeps each
    group's mean over all its replicates."""
    clipping_bound_low: float | None = None
    """For a detector-unit intensity, the lowest difference clipping leaves
    possible: the condition's lower bound minus the reference's upper bound
    (with matched replicates, that pair by pair, averaged over the pairs).
    ``-inf`` when unbounded. Not a confidence limit; ``None`` for any other
    measurement."""
    clipping_bound_high: float | None = None
    """The highest difference clipping leaves possible."""


@dataclass(frozen=True)
class OmnibusOutcome:
    """The test of three or more groups together.

    Welch's one-way ANOVA for independent replicates, the randomized-block F
    for matched ones.

    Attributes
    ----------
    status : {"inferential", "descriptive_only"}
        ``inferential`` when the test ran.
    statistic, df_num, df_den, p_value : float or None
        The F statistic, its numerator and denominator degrees of freedom,
        and its p-value.
    reason_code, detail : str or None
        Why the test did not run.
    design : Design
        How the replicates of different groups relate.

    ``replicates_used`` and ``groups_left_out`` are described where they
    are declared.
    """

    status: Literal["inferential", "descriptive_only"]
    statistic: float | None
    df_num: float | None
    df_den: float | None
    p_value: float | None
    reason_code: str | None
    detail: str | None
    design: Design = "independent"
    replicates_used: tuple[str, ...] = ()
    """With matched replicates, the replicates seen in two or more groups,
    which the block F is fitted on."""
    groups_left_out: tuple[str, ...] = ()
    """With matched replicates, the groups sharing no replicate with another
    group, which the block F leaves out."""


@dataclass(frozen=True)
class MeasurementOutcome:
    """Scalar comparison with replicate values and any tests. Assumed replicates are
    labelled. Contrasts require a reference group. A family can be unavailable even
    when other measurements succeed.
    """

    family: MeasurementFamily
    status: Literal["inferential", "descriptive_only", "refused", "invalid", "unavailable"]
    reason: str | None
    method: str
    groups: tuple[GroupSummary, ...]
    units: tuple[UnitValue, ...]
    objects: tuple[ObjectValue, ...]
    contrasts: tuple[ContrastOutcome, ...]
    omnibus: OmnibusOutcome | None
    warnings: tuple[str, ...]
    value_label: str
    unit_symbol: str | None
    contrast_scale_label: str
    object_noun: str = "cilia"
    not_tested_sentence: str | None = None
    """The one line that sits where a p-value would when no test is possible."""
    design: Design = "independent"
    paired_replicates: frozenset[str] = frozenset()
    """With matched replicates, the labels paired in at least one contrast or
    entering the block F; the figure joins these across groups."""


# A per-field rate counts nuclei: its n is the nuclei behind the rate, not the
# number of field rows it was read from.
_OBJECT_NOUNS = {"per_cilium": "cilia", "per_nucleus": "nuclei", "per_field_summary": "nuclei"}


@dataclass(frozen=True)
class ProfileOutcome:
    """Descriptive intensity profile of one marker by well and condition.

    Attributes
    ----------
    family : MeasurementFamily
        Measurement requested for the comparison.
    marker_id : str
        Marker measured along the cilium.
    reduction : MarkerProfileReduction
        Reduced curves, empty when the table was unreadable.
    warnings : tuple[str, ...]
        Issues encountered while reducing the profiles.
    not_tested_sentence : str | None
        Explanation for the absence of an inferential test, when supplied.
    groups : tuple[GroupSummary, ...]
        One summary per project group, even when no usable curves remain
        and both well and cilium counts are zero.
    unavailable_reason : str | None
        Explanation when the profile table could not be read.
    """

    family: MeasurementFamily
    marker_id: str
    reduction: MarkerProfileReduction
    warnings: tuple[str, ...]
    not_tested_sentence: str | None
    groups: tuple[GroupSummary, ...] = ()
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class BinnedProfileOutcome:
    """Descriptive marker profile in bins from the base by well and condition.

    Attributes
    ----------
    family : MeasurementFamily
        Measurement requested for the comparison.
    marker_id : str
        Marker measured along the cilium.
    readout_id : str
        Quantity summarized within a bin.
    reduction : BinnedProfileReduction
        Reduced values, empty when bins are unreadable or misaligned.
    warnings : tuple[str, ...]
        Issues encountered while reducing the profiles.
    not_tested_sentence : str | None
        Explanation for the absence of an inferential test, when supplied.
    groups : tuple[GroupSummary, ...]
        One summary per project group. The censored count includes cilia
        whose channel clips in the grown region or could not be assessed.
    unavailable_reason : str | None
        Explanation when the bins could not be read or aligned.
    """

    family: MeasurementFamily
    marker_id: str
    readout_id: str
    reduction: BinnedProfileReduction
    warnings: tuple[str, ...]
    not_tested_sentence: str | None
    groups: tuple[GroupSummary, ...] = ()
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class CompareRun:
    """The result of running a comparison.

    Attributes
    ----------
    project : AnalysisProject
        The comparison as run.
    validation : ValidationReport
        Its findings; when blocking, nothing was analysed.
    outcomes : tuple of MeasurementOutcome
        One per scalar measurement run.
    completed_utc : str
        ISO 8601 UTC time the run was validated.
    profiles : tuple of ProfileOutcome
        One per intensity profile family run.
    binned_profiles : tuple of BinnedProfileOutcome
        One per bin profile family run.

    ``ciliascope_version`` and ``run_names`` are described where they are
    declared.
    """

    project: AnalysisProject
    validation: ValidationReport
    outcomes: tuple[MeasurementOutcome, ...]
    ciliascope_version: str | None
    """The built CiliaSCOPE version that ran the comparison; ``None`` when the
    code had no built version."""
    completed_utc: str
    profiles: tuple[ProfileOutcome, ...] = ()
    run_names: Mapping[str, str] = field(default_factory=dict)
    """Each run's name as the comparison shows it, by run id."""
    binned_profiles: tuple[BinnedProfileOutcome, ...] = ()


@dataclass(frozen=True)
class _ComparedImages:
    """Who each image of the derived cohort is, by its identity in the cohort.

    ``identity`` gives the run and the name the run measured the image
    under; ``label`` how a sentence names the image: by its name, with its
    run's name beside it when another compared run holds an image of the
    same name.
    """

    identity: Mapping[str, tuple[str, str]]
    label: Mapping[str, str]


def _failure_text(error: Exception, images: _ComparedImages) -> str:
    """Why a measurement has no result, each image named as the comparison names it."""

    if isinstance(error, EndpointUnavailableEverywhereError):
        return unavailable_everywhere_text(
            error.unavailable, lambda sample_id: images.label.get(sample_id, sample_id)
        )
    return str(error)


def _compared_images(
    project: AnalysisProject, run_names: Mapping[str, str]
) -> _ComparedImages:
    runs_by_name: dict[str, set[str]] = defaultdict(set)
    for image in project.images:
        runs_by_name[image.sample_id].add(image.run_id)
    identity = {}
    label = {}
    for image in project.images:
        key = cohort_sample_id(image.run_id, image.sample_id)
        identity[key] = (image.run_id, image.sample_id)
        label[key] = (
            f"{image.sample_id} in {run_names.get(image.run_id, image.run_id)}"
            if len(runs_by_name[image.sample_id]) > 1
            else image.sample_id
        )
    return _ComparedImages(identity, label)


def load_runs(project: AnalysisProject) -> dict[str, RunFolder]:
    """Read every measurement run referenced by the project.

    Parameters
    ----------
    project : AnalysisProject
        Comparison to analyze.

    Returns
    -------
    dict[str, RunFolder]
        Run folders keyed by run identifier.

    Raises
    ------
    RunFolderError
        If :func:`~.run_folder.read_run_folder` cannot read a run.
    """

    return {item.run_id: read_run_folder(item.path) for item in project.runs}


def _endpoint_specification(
    project: AnalysisProject, endpoint_id: str
) -> EndpointAnalysisSpecification:
    reducer, unit_scale, contrast_scale = canonical_endpoint_contract(endpoint_id)
    return EndpointAnalysisSpecification(
        endpoint_request_for(project, endpoint_id), reducer, unit_scale, contrast_scale
    )


def _two_group_specification(
    project: AnalysisProject, endpoint_id: str, reference: str, condition: str
) -> CanonicalAnalysisSpecification:
    endpoint = _endpoint_specification(project, endpoint_id)
    return CanonicalAnalysisSpecification(
        endpoints=(endpoint,),
        design=IndependentTwoGroupDesign("biological_replicate_id", reference, condition),
        family=ComparisonFamilySpecification(
            "compare", (ComparisonMember(endpoint_id, endpoint_id),), "bonferroni"
        ),
        confidence=ConfidenceSpecification(),
    )


def _multigroup_specification(
    project: AnalysisProject,
    endpoint_id: str,
    groups: tuple[str, ...],
    reference: str | None,
) -> MultiGroupAnalysisSpecification:
    contrasts = (
        ()
        if reference is None
        else tuple(
            PlannedContrast(
                f"{group}-vs-{reference}",
                {
                    candidate: -1.0
                    if candidate == reference
                    else 1.0
                    if candidate == group
                    else 0.0
                    for candidate in groups
                },
            )
            for group in groups
            if group != reference
        )
    )
    return MultiGroupAnalysisSpecification(
        endpoint=_endpoint_specification(project, endpoint_id),
        design=IndependentMultiGroupDesign("biological_replicate_id", groups),
        family=PlannedContrastFamily(
            "compare-reference-versus-each" if reference is not None else None,
            contrasts,
            len(contrasts),
        ),
        confidence=ConfidenceSpecification(),
    )


def _source_rows(
    cohort: Cohort, declaration: AnalysisEndpointDeclaration
) -> Sequence[Mapping[str, object]]:
    if declaration.source_table_role == "per_field_summary":
        return cohort.per_field_rows
    return cohort.object_rows[declaration.source_table_role]


def _replicate(unit_id: str, group: str) -> str:
    prefix = f"{group}/"
    return unit_id[len(prefix) :] if unit_id.startswith(prefix) else unit_id


def _unit_values(
    summaries, cohort: Cohort, assumed_unit_ids: frozenset[str] = frozenset()
) -> tuple[UnitValue, ...]:
    samples_by_unit: dict[str, set[str]] = defaultdict(set)
    for sample in cohort.manifest.samples:
        samples_by_unit[sample.biological_replicate_id].add(sample.sample_id)
    values = []
    for summary in summaries:
        numerator = getattr(summary, "ciliated_nuclei", None)
        denominator = getattr(summary, "eligible_nuclei", None)
        value = summary.value
        endpoint_id = getattr(summary, "endpoint_id", None)
        if endpoint_id == "cilia_per_100_nuclei":
            numerator = summary.total_cilia
            denominator = summary.total_nuclei
        elif endpoint_id == "percent_ciliated":
            value = 100.0 * summary.value
        values.append(
            UnitValue(
                summary.condition,
                _replicate(summary.randomized_unit_id, summary.condition),
                value,
                summary.eligible_observation_count,
                len(samples_by_unit[summary.randomized_unit_id]),
                numerator,
                denominator,
                summary.randomized_unit_id in assumed_unit_ids,
                getattr(summary, "clipping_bound_low", None),
                getattr(summary, "clipping_bound_high", None),
                getattr(summary, "right_censored_cilia", None),
                getattr(summary, "left_censored_cilia", None),
                getattr(summary, "censored_cilia", None),
            )
        )
    return tuple(values)


def _in_group_order(
    objects: tuple[ObjectValue, ...], groups: tuple[str, ...]
) -> tuple[ObjectValue, ...]:
    """The objects grouped in the comparison's group order, each group's in the order found."""

    rank = {group: index for index, group in enumerate(groups)}
    return tuple(sorted(objects, key=lambda item: rank.get(item.group, len(rank))))


def _object_values(
    cohort: Cohort, declaration: AnalysisEndpointDeclaration, images: _ComparedImages
) -> tuple[ObjectValue, ...]:
    samples = {sample.sample_id: sample for sample in cohort.manifest.samples}
    # Each cilium of an intensity clipping can move is judged as the
    # replicate's bounds judge it, so the figure marks the cilia behind them.
    judged = is_detector_unit_intensity_endpoint(declaration.endpoint_id)
    result = []
    for row in _source_rows(cohort, declaration):
        sample = samples.get(str(row.get("sample_id", "")))
        if sample is None or not row_is_eligible(row, declaration):
            continue
        run_id, sample_id = images.identity[sample.sample_id]
        if declaration.endpoint_id == "percent_ciliated":
            columns = declaration.required_columns_for(cohort.request)
            numerator, denominator = row.get(columns[0]), row.get(columns[1])
            if numerator in (None, "") or denominator in (None, "") or int(denominator) == 0:
                continue
            value = 100.0 * int(numerator) / int(denominator)
            object_id = sample_id
        elif declaration.endpoint_id == "cilia_per_100_nuclei":
            numerator, denominator = row.get("cilia_included"), row.get("total_nuclei")
            if numerator in (None, "") or denominator in (None, "") or int(denominator) == 0:
                continue
            value = 100.0 * int(numerator) / int(denominator)
            object_id = sample_id
        else:
            raw = row.get(declaration.endpoint_id)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            if declaration.endpoint_id in CILIUM_LENGTH_ENDPOINT_IDS and value <= 0.0:
                continue
            if (
                is_canonical_endpoint(declaration.endpoint_id)
                and _is_log_scale(declaration.endpoint_id)
                and value <= 0.0
            ):
                continue
            if row_is_excluded(row):
                continue
            object_id = str(
                row.get(
                    "nucleus_id" if declaration.source_table_role == "per_nucleus" else "cilium_id",
                    sample_id,
                )
            )
        clipping = None
        if judged:
            try:
                clipping = censoring_for_cilium(row, declaration.endpoint_id)
            except ClippingEvidenceError as error:
                raise ReductionInputError("invalid_clipping_value", str(error)) from error
        result.append(
            ObjectValue(
                sample.condition,
                _replicate(sample.biological_replicate_id, sample.condition),
                sample_id,
                object_id,
                value,
                run_id,
                clipping,
            )
        )
    return tuple(result)


def _excluded_object_counts(
    cohort: Cohort, declaration: AnalysisEndpointDeclaration
) -> dict[tuple[str, str], int]:
    """Objects the measurement left out of every statistic, by group and replicate.

    Counted from the rows of the endpoint's own object table, so the n line
    of a cilium measurement counts excluded cilia and that of a nucleus
    measurement excluded nuclei. A per-field endpoint has no object rows to
    exclude.
    """

    if declaration.source_table_role == "per_field_summary":
        return {}
    samples = {sample.sample_id: sample for sample in cohort.manifest.samples}
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in _source_rows(cohort, declaration):
        sample = samples.get(str(row.get("sample_id", "")))
        if sample is None or not row_is_excluded(row):
            continue
        counts[(sample.condition, _replicate(sample.biological_replicate_id, sample.condition))] += 1
    return dict(counts)


def _group_summaries(
    groups: tuple[str, ...],
    units: tuple[UnitValue, ...],
    unavailable,
    sole_assumed_groups: tuple[str, ...] = (),
    excluded_objects: Mapping[tuple[str, str], int] | None = None,
) -> tuple[GroupSummary, ...]:
    """One summary per group over the replicates that count for it.

    A group's declared replicates count. Its assumed replicate counts only
    when the group has no declared one; beside declared replicates it is
    left out of the count, the mean and the denominators. The objects the
    measurement excluded are summed over the same counted replicates.
    """

    excluded_objects = excluded_objects or {}

    result = []
    for group in groups:
        in_group = tuple(unit for unit in units if unit.group == group)
        assumed = tuple(unit for unit in in_group if unit.assumed)
        sole = group in sole_assumed_groups
        counted = assumed if sole else tuple(unit for unit in in_group if not unit.assumed)
        missing = tuple(
            (_replicate(unit.randomized_unit_id, group), unit.reason_code)
            for unit in unavailable
            if unit.condition == group
        )
        # An assumed replicate with no usable value still marks its group.
        assumed = assumed or tuple(
            replicate for replicate, _reason in missing if replicate == ASSUMED_REPLICATE_LABEL
        )
        # Clipping bounds are averaged as the values are, so a group whose
        # replicates' bounds close on their values has bounds equal to its mean.
        bounded = bool(counted) and all(
            unit.clipping_bound_low is not None and unit.clipping_bound_high is not None
            for unit in counted
        )
        censored = bool(counted) and all(
            unit.right_censored_cilia is not None
            and unit.left_censored_cilia is not None
            and unit.censored_cilia is not None
            for unit in counted
        )
        result.append(
            GroupSummary(
                group,
                None
                if not counted
                else math.fsum(unit.value for unit in counted) / len(counted),
                len(counted),
                sum(unit.image_count for unit in counted),
                sum(unit.object_count for unit in counted),
                missing,
                "sole" if sole else ("beside_declared" if assumed else None),
                excluded_object_count=sum(
                    excluded_objects.get((group, unit.replicate), 0) for unit in counted
                ),
                clipping_bound_low=math.fsum(unit.clipping_bound_low for unit in counted)
                / len(counted)
                if bounded
                else None,
                clipping_bound_high=math.fsum(unit.clipping_bound_high for unit in counted)
                / len(counted)
                if bounded
                else None,
                right_censored_cilia=sum(unit.right_censored_cilia for unit in counted)
                if censored
                else None,
                left_censored_cilia=sum(unit.left_censored_cilia for unit in counted)
                if censored
                else None,
                censored_cilia=sum(unit.censored_cilia for unit in counted)
                if censored
                else None,
            )
        )
    return tuple(result)


def _replicate_notices(
    groups: tuple[GroupSummary, ...],
    *,
    two_replicates: str,
    tested_groups: frozenset[str] | None = None,
) -> list[str]:
    """The notices on how many replicates the groups have, assumed ones named.

    ``two_replicates`` is said of a group with two replicates only when it is
    in ``tested_groups``, the groups some reported test entered; ``None``
    says it of every group.
    """

    notices = []
    sole = [group.group for group in groups if group.assumed_replicate == "sole"]
    if sole:
        # Every reason no test ran is named, not only the assumption.
        message = assumed_replicate_notice(sole).message
        others = [group for group in groups if group.assumed_replicate != "sole"]
        one = [group.group for group in others if group.replicate_count == 1]
        none = [group.group for group in others if group.replicate_count == 0]
        if one:
            message += f" {some_names(one, shown=DESIGN_NAMES_SHOWN)} {'has' if len(one) == 1 else 'have'} one replicate."
        if none:
            message += (
                f" {some_names(none, shown=DESIGN_NAMES_SHOWN)} {'has' if len(none) == 1 else 'have'} no usable replicate."
            )
        notices.append(message)
    elif any(group.replicate_count < 2 for group in groups):
        notices.append(summary_only_notice().message)
    elif any(
        group.replicate_count == 2 and (tested_groups is None or group.group in tested_groups)
        for group in groups
    ):
        notices.append(two_replicates)
    beside = _beside_assumed_notice(groups)
    if beside is not None:
        notices.append(beside)
    return notices


def _beside_assumed_notice(groups: tuple[GroupSummary, ...]) -> str | None:
    beside = [group.group for group in groups if group.assumed_replicate == "beside_declared"]
    if not beside:
        return None
    return (
        f"In {some_names(beside, shown=DESIGN_NAMES_SHOWN)}, images with no Replicate are shown as Replicate "
        f"{ASSUMED_REPLICATE_LABEL} and not counted among the replicates."
    )


def _warnings(
    groups: tuple[GroupSummary, ...],
    defaulted: str | None,
    measurement: MeasurementFamily,
    cohort: Cohort,
    noun: str,
    images: _ComparedImages,
    tested_groups: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """The notices beside one result.

    ``tested_groups`` are the groups some reported test entered: a group with
    two replicates gets the notice that its p-value is exploratory only when
    a p-value it enters is reported.
    """

    notices = _replicate_notices(
        groups, two_replicates=low_unit_count_notice().message, tested_groups=tested_groups
    )
    if defaulted is not None:
        notices.append(f"No reference group was chosen; {defaulted} is used as the reference.")
    unmeasured = _unmeasured_notice(cohort, noun, images)
    if unmeasured is not None:
        notices.append(unmeasured)
    out_of_scope = _ratio_scope_notice(cohort, noun)
    if out_of_scope is not None:
        notices.append(out_of_scope)
    return tuple(notices)


_REASON_PHRASES = {
    "missing_path": "no traceable centreline",
    "missing_geometry": "no usable mask geometry",
    "estimator_failure": "estimator failed",
    "missing_required_input": "missing input",
    "missing_marker": "missing marker channel",
    "missing_channel": "missing channel",
    "quality_refused": "failed the quality rule",
    "usable_range_refused": "outside the usable range",
    "ring_empty": "no background pixel clear of every cilium",
    "non_positive_denominator": "cilium channel at or below its background",
    "base_not_determined": "base not determined",
    "local_background_unavailable": "no local background",
    "shorter_than_four_end_windows": "shorter than four end windows",
    "shaft_not_sampled": "no profile sample in the shaft",
    "signal_not_above_background": "signal not above background",
}
# The reasons a ratio taken above the local background has no value for a
# cilium that was measured correctly. They select which cilia the ratio
# covers, and the selection can differ between groups (a condition that
# shortens cilia loses more of them to the length rule), so they are counted
# for each replicate rather than folded into one total.
_RATIO_SCOPE_REASONS = (
    "shorter_than_four_end_windows",
    "shaft_not_sampled",
    "signal_not_above_background",
    "local_background_unavailable",
)


def _scope_reason_counts(per_reason: Mapping[str, int]) -> str:
    """One replicate's counts of objects a ratio does not cover, one per reason it has."""

    return ", ".join(
        f"{per_reason[reason]} {_REASON_PHRASES[reason]}"
        for reason in _RATIO_SCOPE_REASONS
        if reason in per_reason
    )


def _ratio_scope_notice(cohort: Cohort, noun: str) -> str | None:
    """Say, per replicate, how many objects a background-subtracted ratio does not cover.

    Counted from each image's recorded outcomes for the compared measurement
    and summed over the images of a replicate; a replicate that lost none is
    not listed, and a measurement with no such outcome has no notice. The
    replicates of a comparison are set by its design, so up to twenty are
    listed before the rest are counted.
    """

    samples = {sample.sample_id: sample for sample in cohort.manifest.samples}
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for entry in cohort.availability_snapshot.entries:
        sample = samples.get(entry.sample_id)
        if entry.request != cohort.request or sample is None:
            continue
        replicate = _replicate(sample.biological_replicate_id, sample.condition)
        for reason in _RATIO_SCOPE_REASONS:
            count = entry.reason_counts.get(reason, 0)
            if count:
                per_reason = counts.setdefault((sample.condition, replicate), {})
                per_reason[reason] = per_reason.get(reason, 0) + count
    if not counts:
        return None
    parts = [
        f"{group} {replicate}: {_scope_reason_counts(per_reason)}"
        for (group, replicate), per_reason in sorted(counts.items())
    ]
    listed = some_names(parts, shown=DESIGN_NAMES_SHOWN, separator="; ", rest="replicates")
    return f"{noun.capitalize()} the ratio does not cover, by replicate: {listed}."


def _unmeasured_notice(cohort: Cohort, noun: str, compared: _ComparedImages) -> str | None:
    """Say how many objects the measurement left out, and why, in plain words.

    The measurement keeps every object it could measure and reports the ones
    it could not per image; this folds those counts into one sentence so the
    reader sees them before the numbers, and decides for themselves whether
    the images are trustworthy.
    """

    per_reason: dict[str, int] = {}
    images = 0
    whole_images: list[str] = []
    for entry in cohort.availability_snapshot.entries:
        if entry.request != cohort.request:
            continue
        left_out = {
            reason: count
            for reason, count in entry.reason_counts.items()
            if count and reason not in ELIGIBILITY_REASONS
        }
        if entry.status == "unavailable":
            # Nothing on this image could be measured for this endpoint, so
            # the image contributes nothing; it is named so the reader can
            # open it rather than wonder why the count is short.
            whole_images.append(compared.label[entry.sample_id])
        elif entry.status == "available" and left_out:
            images += 1
        else:
            continue
        for reason, count in left_out.items():
            per_reason[reason] = per_reason.get(reason, 0) + count
    if not per_reason and not whole_images:
        return None
    parts = []
    if per_reason:
        total = sum(per_reason.values())
        ordered = sorted(per_reason.items(), key=lambda item: -item[1])
        if len(ordered) == 1:
            reasons = _REASON_PHRASES.get(ordered[0][0], ordered[0][0].replace("_", " "))
        else:
            reasons = ", ".join(
                f"{count} {_REASON_PHRASES.get(reason, reason.replace('_', ' '))}"
                for reason, count in ordered
            )
        counted = images + len(whole_images)
        image_word = "image" if counted == 1 else "images"
        parts.append(f"{total} {noun} left out ({counted} {image_word}): {reasons}")
    if whole_images:
        image_word = "image" if len(whole_images) == 1 else "images"
        parts.append(
            f"{len(whole_images)} {image_word} with no measurable {noun}: {some_names(whole_images)}"
        )
    return ". ".join(parts) + "."


def _contrast(result, reference: str, condition: str, contrast_id: str) -> ContrastOutcome:
    inferential = isinstance(result, InferentialResult)
    descriptive = isinstance(result, DescriptiveOnlyResult)
    return ContrastOutcome(
        contrast_id,
        reference,
        condition,
        result.status,
        result.estimate if inferential or descriptive else None,
        result.confidence_interval if inferential else None,
        result.statistic if inferential else None,
        result.degrees_of_freedom if inferential else None,
        result.p_value if inferential else None,
        result.adjusted_p_value if inferential else None,
        result.effect_size.hedges_g if inferential and result.effect_size else None,
        result.reason_code
        if isinstance(result, (DescriptiveOnlyResult, RefusedResult, InvalidResult))
        else None,
        result.detail
        if isinstance(result, (DescriptiveOnlyResult, RefusedResult, InvalidResult))
        else None,
        clipping_bound_low=getattr(result, "clipping_bound_low", None),
        clipping_bound_high=getattr(result, "clipping_bound_high", None),
    )


def _scaled(bound: float | None, factor: float) -> float | None:
    return None if bound is None else bound * factor


def _multigroup_contrast(item, specification) -> ContrastOutcome:
    declared = next(c for c in specification.family.contrasts if c.contrast_id == item.contrast_id)
    reference = next(
        group for group, coefficient in declared.coefficients.items() if coefficient == -1.0
    )
    condition = next(
        group for group, coefficient in declared.coefficients.items() if coefficient == 1.0
    )
    inferential = isinstance(item, PlannedContrastResult)
    return ContrastOutcome(
        item.contrast_id,
        reference,
        condition,
        item.status,
        item.display_estimate,
        item.display_interval if inferential else None,
        item.statistic if inferential else None,
        item.degrees_of_freedom if inferential else None,
        item.p_value if inferential else None,
        item.adjusted_p_value if inferential else None,
        None,
        item.reason_code if isinstance(item, DescriptiveContrastResult) else None,
        item.detail if isinstance(item, DescriptiveContrastResult) else None,
        clipping_bound_low=_scaled(item.clipping_bound_low, specification.display_factor),
        clipping_bound_high=_scaled(item.clipping_bound_high, specification.display_factor),
    )


def _unbounded_replicates(
    units: tuple[UnitValue, ...],
    groups: Sequence[str],
    labels: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """``"<replicate> in <group>"`` for each tested replicate clipping leaves unbounded.

    Only replicates of ``groups`` count, and with ``labels`` only those
    labels: the replicates a withheld test would have used.
    """

    return tuple(
        f"{unit.replicate} in {unit.group}"
        for unit in units
        if not unit.assumed
        and unit.group in groups
        and (labels is None or unit.replicate in labels)
        and is_unbounded(unit.clipping_bound_low, unit.clipping_bound_high)
    )


def _with_clipping_details(
    units: tuple[UnitValue, ...],
    contrasts: tuple[ContrastOutcome, ...],
    omnibus: OmnibusOutcome | None,
    groups: tuple[str, ...],
) -> tuple[tuple[ContrastOutcome, ...], OmnibusOutcome | None]:
    """Name, in each test withheld for clipping, the replicates that left it unbounded."""

    contrasts = tuple(
        replace(
            contrast,
            detail=unbounded_detail(
                _unbounded_replicates(units, (contrast.reference, contrast.condition))
            ),
        )
        if contrast.reason_code == CLIPPING_UNBOUNDED
        and _unbounded_replicates(units, (contrast.reference, contrast.condition))
        else contrast
        for contrast in contrasts
    )
    if omnibus is not None and omnibus.reason_code == CLIPPING_UNBOUNDED:
        names = _unbounded_replicates(units, groups)
        if names:
            omnibus = replace(
                omnibus, detail=unbounded_detail(names, "the groups are not tested together")
            )
    return contrasts, omnibus


def _clipping_not_tested_sentence(
    units: tuple[UnitValue, ...],
    contrasts: tuple[ContrastOutcome, ...],
    omnibus: OmnibusOutcome | None,
    groups: tuple[str, ...],
) -> str | None:
    """One sentence naming every test withheld for clipping and the replicates behind it."""

    matched = any(contrast.design == "matched_replicates" for contrast in contrasts) or (
        omnibus is not None and omnibus.design == "matched_replicates"
    )
    withheld = [c for c in contrasts if c.reason_code == CLIPPING_UNBOUNDED]
    block = omnibus is not None and omnibus.reason_code == CLIPPING_UNBOUNDED
    names: dict[str, None] = {}
    for contrast in withheld:
        for name in _unbounded_replicates(
            units,
            (contrast.reference, contrast.condition),
            contrast.matched_replicates if matched else None,
        ):
            names[name] = None
    if block:
        entering = tuple(group for group in groups if group not in omnibus.groups_left_out)
        for name in _unbounded_replicates(
            units, entering, omnibus.replicates_used if matched else None
        ):
            names[name] = None
    if not names:
        return None
    if len(groups) == 2:
        withheld_phrase = "the difference is not tested"
    else:
        items = [_contrast_name(c) for c in withheld] + (
            ["the test across groups"] if block else []
        )
        withheld_phrase = f"{some_names(items, shown=DESIGN_NAMES_SHOWN)} {'is' if len(items) == 1 else 'are'} not tested"
    return unbounded_detail(tuple(names), withheld_phrase)


def _tested_groups(
    contrasts: tuple[ContrastOutcome, ...], omnibus: OmnibusOutcome | None, groups: Sequence[str]
) -> frozenset[str]:
    """The groups some test that ran entered: a tested contrast's two, every group of a tested F."""

    tested = {
        name
        for contrast in contrasts
        if contrast.status == "inferential"
        for name in (contrast.reference, contrast.condition)
    }
    if omnibus is not None and omnibus.status == "inferential":
        tested |= set(groups) - set(omnibus.groups_left_out)
    return frozenset(tested)


def _joined(*sentences: str | None) -> str | None:
    """The sentences that are given, in order, as one line; ``None`` when none is."""

    given = [sentence for sentence in sentences if sentence]
    return " ".join(given) if given else None


def _not_tested_sentence(groups: tuple[GroupSummary, ...]) -> str | None:
    """Say plainly which groups have too few wells for a test, or nothing.

    A group's well count is the number of wells that produced a value, so a
    condition whose wells all came back unavailable has none, and is named
    as such rather than as having one. A group whose only well is assumed is
    named for that, since declaring its replicates is what would let it be
    tested.
    """

    sole = [group.group for group in groups if group.assumed_replicate == "sole"]
    short = [
        group
        for group in groups
        if group.replicate_count < 2 and group.assumed_replicate != "sole"
    ]
    if not short and not sole:
        return None
    if (
        not sole
        and len(short) == len(groups)
        and all(group.replicate_count == 1 for group in groups)
    ):
        return "1 well per condition, not tested."
    one_well = [group.group for group in short if group.replicate_count == 1]
    no_well = [group.group for group in short if group.replicate_count == 0]
    parts = []
    if one_well:
        parts.append(f"1 well in {some_names(one_well, shown=DESIGN_NAMES_SHOWN)}")
    if no_well:
        parts.append(f"no usable well in {some_names(no_well, shown=DESIGN_NAMES_SHOWN)}")
    if sole:
        parts.append(f"only an assumed replicate in {some_names(sole, shown=DESIGN_NAMES_SHOWN)}")
    return f"{'; '.join(parts)}, not tested."


def _is_log_scale(endpoint_id: str) -> bool:
    return canonical_endpoint_contract(endpoint_id)[1] == "log_ratio"


def _to_fold_change_display(
    units: tuple[UnitValue, ...],
    groups: tuple[GroupSummary, ...],
    contrasts: tuple[ContrastOutcome, ...],
) -> tuple[tuple[UnitValue, ...], tuple[GroupSummary, ...], tuple[ContrastOutcome, ...]]:
    """Exponentiate log-scale values for display.

    The statistics were computed on the log scale and stay there; what the
    reader sees is the geometric mean per replicate and per group, and the
    condition-over-reference fold change with its interval. Hedges' g is a
    standardized difference of the log values and is reported unchanged.
    """

    shown_units = tuple(replace(unit, value=math.exp(unit.value)) for unit in units)
    shown_groups = tuple(
        replace(group, mean=None if group.mean is None else math.exp(group.mean))
        for group in groups
    )
    shown_contrasts = tuple(
        replace(
            contrast,
            estimate=None if contrast.estimate is None else math.exp(contrast.estimate),
            interval=None
            if contrast.interval is None
            else (math.exp(contrast.interval[0]), math.exp(contrast.interval[1])),
            reference_mean=None
            if contrast.reference_mean is None
            else math.exp(contrast.reference_mean),
            condition_mean=None
            if contrast.condition_mean is None
            else math.exp(contrast.condition_mean),
        )
        for contrast in contrasts
    )
    return shown_units, shown_groups, shown_contrasts


def _assumed_unit_ids(project: AnalysisProject) -> frozenset[str]:
    """The unit identity of every group's assumed replicate."""

    return frozenset(
        replicate_unit_id(image.group, ASSUMED_REPLICATE_LABEL)
        for image in project.analyzed()
        if image.group is not None and image.replicate_assumed
    )


def _beside_assumed_groups(project: AnalysisProject) -> tuple[str, ...]:
    """The groups with both declared replicates and images whose replicate is assumed."""

    sole = _sole_assumed_groups(project)
    return tuple(
        dict.fromkeys(
            image.group
            for image in project.analyzed()
            if image.group is not None and image.replicate_assumed and image.group not in sole
        )
    )


def _sole_assumed_groups(project: AnalysisProject) -> tuple[str, ...]:
    """The groups whose every image has an assumed replicate."""

    declared = {image.group for image in project.declared()}
    return tuple(group for group in project.groups() if group not in declared)


def _reduce_units(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    cohort: Cohort,
    groups: tuple[str, ...],
):
    """Each unit's value by the family's own reducer, with no test run.

    A tested family uses its accepted reducer, the one its test reduces by;
    a descriptive family uses the equal-weight object mean.
    """

    declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
    if not measurement.inferential:
        return reduce_descriptive_unit_means(cohort, declaration)
    reduction = reduce_multigroup_randomized_units(
        cohort, _multigroup_specification(project, measurement.endpoint_id, groups, None)
    )
    return reduction.summaries, reduction.unavailable_units


@dataclass(frozen=True)
class _AssumedUnits:
    """The assumed replicates of groups that also have declared ones, for display only."""

    units: tuple[UnitValue, ...]
    unavailable: tuple
    objects: tuple[ObjectValue, ...]


def _assumed_units(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    cohort: Cohort,
    groups: tuple[str, ...],
    images: _ComparedImages,
) -> _AssumedUnits:
    """Reduce the assumed replicates from a cohort that holds them.

    ``cohort`` holds every image with a group. Only its assumed units are
    kept; the declared ones were reduced, and tested, from the cohort that
    holds nothing else.
    """

    declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
    assumed_ids = _assumed_unit_ids(project)
    summaries, unavailable = _reduce_units(project, measurement, cohort, groups)
    assumed_samples = {
        sample.sample_id
        for sample in cohort.manifest.samples
        if sample.biological_replicate_id in assumed_ids
    }
    return _AssumedUnits(
        _unit_values(
            tuple(item for item in summaries if item.randomized_unit_id in assumed_ids),
            cohort,
            assumed_ids,
        ),
        tuple(item for item in unavailable if item.randomized_unit_id in assumed_ids),
        tuple(
            item
            for item in _object_values(cohort, declaration, images)
            if cohort_sample_id(item.run_id, item.sample_id) in assumed_samples
        ),
    )


def _descriptive_contrasts(
    groups: tuple[GroupSummary, ...], reference: str | None, reason: str
) -> tuple[ContrastOutcome, ...]:
    """Each group's difference from the reference, on the scale the means are on, untested."""

    if reference is None:
        return ()
    means = {group.group: group.mean for group in groups}
    bounds = {
        group.group: (group.clipping_bound_low, group.clipping_bound_high)
        for group in groups
        if group.clipping_bound_low is not None and group.clipping_bound_high is not None
    }

    def clipping(group: GroupSummary) -> dict[str, float]:
        if group.group not in bounds or reference not in bounds:
            return {}
        low, high = difference_bounds(bounds[reference], bounds[group.group])
        return {"clipping_bound_low": low, "clipping_bound_high": high}

    return tuple(
        ContrastOutcome(
            f"{group.group}-vs-{reference}",
            reference,
            group.group,
            "descriptive_only",
            None
            if group.mean is None or means.get(reference) is None
            else group.mean - means[reference],
            None,
            None,
            None,
            None,
            None,
            None,
            "assumed_replicate",
            reason,
            **clipping(group),
        )
        for group in groups
        if group.group != reference
    )


def _summarized_outcome(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    cohort: Cohort,
    groups: tuple[str, ...],
    images: _ComparedImages,
) -> MeasurementOutcome:
    """Summarize a comparison in which some group has only an assumed replicate.

    No test is run: a group whose only replicate is assumed has one
    replicate, and an assumed replicate never counts as a declared one. The
    cohort holds every image with a group, the assumed replicates included.
    """

    declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
    noun = _OBJECT_NOUNS[declaration.source_table_role]
    defaulted = None if project.settings.reference_group else project.default_reference_group()
    reference = project.settings.reference_group or defaulted
    sole = _sole_assumed_groups(project)
    summaries, unavailable = _reduce_units(project, measurement, cohort, groups)
    units = _unit_values(summaries, cohort, _assumed_unit_ids(project))
    group_rows = _group_summaries(
        groups, units, unavailable, sole, _excluded_object_counts(cohort, declaration)
    )
    reason = assumed_replicate_reason(sole)
    contrasts = (
        _descriptive_contrasts(group_rows, reference, reason) if measurement.inferential else ()
    )
    scale = (
        "percentage points"
        if measurement.endpoint_id == "percent_ciliated"
        else (measurement.unit_symbol or "dimensionless")
    )
    if measurement.inferential and _is_log_scale(measurement.endpoint_id):
        units, group_rows, contrasts = _to_fold_change_display(units, group_rows, contrasts)
        scale = "fold change"
    return MeasurementOutcome(
        measurement,
        "descriptive_only",
        reason if measurement.inferential else measurement.reason,
        descriptive_method_label(
            replicate_value_word(measurement.endpoint_id, measurement.inferential)
        ),
        group_rows,
        units,
        _in_group_order(_object_values(cohort, declaration, images), groups),
        contrasts,
        None,
        _warnings(group_rows, defaulted, measurement, cohort, noun, images),
        measurement.label,
        measurement.unit_symbol,
        scale,
        noun,
        _not_tested_sentence(group_rows),
    )


def _outcome(
    project,
    measurement: MeasurementFamily,
    cohort: Cohort,
    groups: tuple[str, ...],
    images: _ComparedImages,
    assumed: _AssumedUnits | None = None,
    assumed_failure: str | None = None,
) -> MeasurementOutcome:
    """Test, or describe, one family over the declared replicates.

    ``cohort`` holds only images with a declared replicate, so nothing
    assumed reaches a test. ``assumed`` carries the assumed replicates of
    groups that also have declared ones; they are added to the units and
    objects shown, and counted in no group's summary, only when the
    declared result exists. ``assumed_failure`` says why they could not be
    summarized, when they could not.
    """

    declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
    noun = _OBJECT_NOUNS[declaration.source_table_role]
    defaulted = None if project.settings.reference_group else project.default_reference_group()
    reference = project.settings.reference_group or defaulted or groups[0]
    extra_units = () if assumed is None else assumed.units
    extra_unavailable = () if assumed is None else assumed.unavailable
    extra_objects = () if assumed is None else assumed.objects
    if not measurement.inferential:
        summaries, unavailable = reduce_descriptive_unit_means(cohort, declaration)
        units = (*_unit_values(summaries, cohort), *extra_units)
        group_rows = _group_summaries(
            groups,
            units,
            (*unavailable, *extra_unavailable),
            excluded_objects=_excluded_object_counts(cohort, declaration),
        )
        return MeasurementOutcome(
            measurement,
            "descriptive_only",
            measurement.reason,
            DESCRIPTIVE_METHOD_LABEL,
            group_rows,
            units,
            _in_group_order((*_object_values(cohort, declaration, images), *extra_objects), groups),
            (),
            None,
            (
                *_warnings(group_rows, defaulted, measurement, cohort, noun, images),
                *(() if assumed_failure is None else (assumed_failure,)),
            ),
            measurement.label,
            measurement.unit_symbol,
            measurement.unit_symbol or "dimensionless",
            noun,
        )
    if project.settings.replicates_matched:
        return _matched_outcome(
            project, measurement, cohort, groups, images, assumed, assumed_failure
        )
    if len(groups) == 2:
        condition = next(group for group in groups if group != reference)
        spec = _two_group_specification(project, measurement.endpoint_id, reference, condition)
        result = run_canonical_analysis({measurement.endpoint_id: cohort}, spec).results[0]
        summaries, unavailable = result.context.unit_summaries, result.context.unavailable_units
        contrasts = (_contrast(result, reference, condition, f"{condition}-vs-{reference}"),)
        status = result.status
        reason = (
            result.detail
            if isinstance(result, (DescriptiveOnlyResult, RefusedResult, InvalidResult))
            else None
        )
        omnibus = None
    else:
        spec = _multigroup_specification(
            project, measurement.endpoint_id, groups, project.settings.reference_group
        )
        run = run_multigroup_analysis(cohort, spec)
        summaries, unavailable = run.unit_summaries, run.unavailable_units
        result = run.result
        if isinstance(result, MultiGroupAnalysisResult):
            contrasts = tuple(_multigroup_contrast(item, spec) for item in result.contrasts)
            item = result.omnibus
            omnibus = OmnibusOutcome(
                item.status,
                item.statistic if isinstance(item, WelchOmnibusResult) else None,
                item.df_num if isinstance(item, WelchOmnibusResult) else None,
                item.df_den if isinstance(item, WelchOmnibusResult) else None,
                item.p_value if isinstance(item, WelchOmnibusResult) else None,
                item.reason_code if isinstance(item, DescriptiveOmnibusResult) else None,
                item.detail if isinstance(item, DescriptiveOmnibusResult) else None,
            )
            # The measurement is tested when any test ran, the omnibus or a
            # contrast, as with matched replicates; a withheld omnibus keeps
            # its reason on the omnibus.
            tested = isinstance(item, WelchOmnibusResult) or any(
                contrast.status == "inferential" for contrast in contrasts
            )
            status = "inferential" if tested else "descriptive_only"
            reason = (
                item.detail
                if not tested and isinstance(item, DescriptiveOmnibusResult)
                else None
            )
        else:
            contrasts, omnibus = (), None
            status, reason = result.status, result.detail
    if status not in {"inferential", "descriptive_only"}:
        # A refused or invalid result has no replicates to set the assumed
        # one beside.
        extra_units, extra_unavailable, extra_objects = (), (), ()
    units = (*_unit_values(summaries, cohort), *extra_units)
    contrasts, omnibus = _with_clipping_details(units, contrasts, omnibus, groups)
    if status == "descriptive_only" and len(groups) == 2 and contrasts[0].reason_code == (
        CLIPPING_UNBOUNDED
    ):
        reason = contrasts[0].detail
    elif status == "descriptive_only" and omnibus is not None and omnibus.reason_code == (
        CLIPPING_UNBOUNDED
    ):
        reason = omnibus.detail
    clipping_sentence = _clipping_not_tested_sentence(units, contrasts, omnibus, groups)
    group_rows = _group_summaries(
        groups,
        units,
        (*unavailable, *extra_unavailable),
        excluded_objects=_excluded_object_counts(cohort, declaration),
    )
    scale = (
        "percentage points"
        if measurement.endpoint_id == "percent_ciliated"
        else (measurement.unit_symbol or "dimensionless")
    )
    if _is_log_scale(measurement.endpoint_id):
        units, group_rows, contrasts = _to_fold_change_display(units, group_rows, contrasts)
        scale = "fold change"
    return MeasurementOutcome(
        measurement,
        status,
        reason,
        method_label(
            len(groups),
            contrasts=len(groups) == 2 or project.settings.reference_group is not None,
            replicate_values=replicate_value_word(measurement.endpoint_id),
        ),
        group_rows,
        units,
        # A refused or invalid endpoint has no result; drawing its objects
        # beside an empty n line would show a comparison that did not happen.
        _in_group_order((*_object_values(cohort, declaration, images), *extra_objects), groups)
        if status in {"inferential", "descriptive_only"}
        else (),
        contrasts,
        omnibus,
        (
            *_warnings(
                group_rows,
                defaulted,
                measurement,
                cohort,
                noun,
                images,
                _tested_groups(contrasts, omnibus, groups),
            ),
            *(() if assumed_failure is None else (assumed_failure,)),
        ),
        measurement.label,
        measurement.unit_symbol,
        scale,
        noun,
        _joined(_not_tested_sentence(group_rows), clipping_sentence),
    )


def _matched_contrast(item, groups: tuple[str, ...]) -> ContrastOutcome:
    # The kernel received values and clipping bounds already on the reported
    # scale, so its estimate and bounds pass through unchanged.
    tested = isinstance(item, PairedContrastResult)
    return ContrastOutcome(
        item.contrast_id,
        item.reference,
        item.condition,
        item.status,
        item.estimate,
        item.interval if tested else None,
        item.statistic if tested else None,
        float(item.degrees_of_freedom) if tested else None,
        item.p_value if tested else None,
        item.adjusted_p_value if tested else None,
        # The standardized difference is reported where the independent
        # comparison of the same groups reports one: for two groups.
        item.hedges_g if tested and len(groups) == 2 else None,
        None if tested else item.reason_code,
        None if tested else item.detail,
        "matched_replicates",
        tuple(sorted(item.matched_replicates, key=replicate_label_key)),
        tuple(sorted(item.unmatched_replicates, key=lambda pair: replicate_label_key(pair[0]))),
        item.reference_mean,
        item.condition_mean,
        item.clipping_bound_low,
        item.clipping_bound_high,
    )


def _contrast_name(contrast: ContrastOutcome) -> str:
    return f"{contrast.condition} vs {contrast.reference}"


def _matched_notices(
    contrasts: tuple[ContrastOutcome, ...],
    omnibus: OmnibusOutcome | None,
    group_count: int,
) -> list[str]:
    """What the pairing left out or left thin, in plain sentences.

    A contrast with fewer than two matched replicates is summarized and not
    tested; one with two is tested on one degree of freedom. A label held by
    one group of a contrast is drawn and enters none of its statistics.
    """

    notices = []
    short = [c for c in contrasts if c.reason_code == "insufficient_matched_replicates"]
    if short:
        lead = (
            summary_only_notice().message
            if all(c.status != "inferential" for c in contrasts)
            else "Not every contrast was tested."
        )
        names = some_names([_contrast_name(c) for c in short], shown=DESIGN_NAMES_SHOWN)
        notices.append(
            f"{lead} Fewer than two matched replicates in {names}, so "
            f"{'it is' if len(short) == 1 else 'they are'} summarized and not tested."
        )
    two = [c for c in contrasts if c.status == "inferential" and len(c.matched_replicates) == 2]
    if two:
        names = some_names([_contrast_name(c) for c in two], shown=DESIGN_NAMES_SHOWN)
        notices.append(
            f"Only two matched replicates in {names}: the paired t has 1 degree of "
            "freedom, so treat the p-value as exploratory."
        )
    paired_anywhere = _paired_labels(contrasts, omnibus)
    lone: dict[str, dict[str, None]] = {}
    for contrast in contrasts:
        for label, group in contrast.unmatched_replicates:
            if label not in paired_anywhere:
                lone.setdefault(label, {})[group] = None
                continue
            missing = contrast.condition if group == contrast.reference else contrast.reference
            where = "this contrast" if group_count == 2 else f"the {_contrast_name(contrast)} contrast"
            notices.append(
                f"Replicate {label} has no value in {missing}, so it is not in {where}."
            )
    for label, held in lone.items():
        groups = list(held)
        if len(groups) == 1:
            tail = "is not in this contrast" if group_count == 2 else "is paired with nothing"
            notices.append(f"Replicate {label} has a value only in {groups[0]} and {tail}.")
        else:
            notices.append(
                f"Replicate {label} is in {some_names(groups, shown=DESIGN_NAMES_SHOWN)} only, and is paired with nothing."
            )
    return notices


def _paired_labels(
    contrasts: tuple[ContrastOutcome, ...], omnibus: OmnibusOutcome | None
) -> set[str]:
    """Labels a contrast pairs, or that enter a block F that ran."""

    paired = {label for c in contrasts for label in c.matched_replicates}
    if omnibus is not None and omnibus.status == "inferential":
        paired |= set(omnibus.replicates_used)
    return paired


def _matched_not_tested_sentence(contrasts: tuple[ContrastOutcome, ...]) -> str | None:
    short = [c for c in contrasts if c.reason_code == "insufficient_matched_replicates"]
    if not short:
        return None
    if len(contrasts) == 1:
        return "Fewer than two matched replicates, not tested."
    return (
        f"Fewer than two matched replicates in {some_names((_contrast_name(c) for c in short), shown=DESIGN_NAMES_SHOWN)}, "
        "not tested."
    )


def _matched_outcome(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    cohort: Cohort,
    groups: tuple[str, ...],
    images: _ComparedImages,
    assumed: _AssumedUnits | None,
    assumed_failure: str | None,
) -> MeasurementOutcome:
    """Test one family with each group's replicates paired by label across groups.

    The units are reduced exactly as for an independent comparison, by the
    endpoint's accepted reducer, over the declared replicates only; the
    replicate label of each unit then names its experiment. Two groups are
    compared by the paired t; three or more by paired reference-versus-each
    contrasts in one Bonferroni family and the randomized-block F beside
    them. A contrast with too few pairs is summarized, never tested another
    way.
    """

    declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
    noun = _OBJECT_NOUNS[declaration.source_table_role]
    defaulted = None if project.settings.reference_group else project.default_reference_group()
    reference = project.settings.reference_group or defaulted
    specification = _multigroup_specification(project, measurement.endpoint_id, groups, None)
    refusal = topology_refusal_for_manifest(cohort.manifest, specification)
    try:
        if refusal is not None:
            raise ReductionInputError(refusal.result.reason_code, refusal.result.detail)
        reduction = reduce_multigroup_randomized_units(cohort, specification)
    except ReductionInputError as error:
        return MeasurementOutcome(
            measurement,
            "invalid" if refusal is None else "refused",
            error.detail,
            method_label(
                len(groups),
                replicates_matched=True,
                contrasts=reference is not None,
                replicate_values=replicate_value_word(measurement.endpoint_id),
            ),
            _group_summaries(groups, (), ()),
            (),
            (),
            (),
            None,
            (),
            measurement.label,
            measurement.unit_symbol,
            "percentage points"
            if measurement.endpoint_id == "percent_ciliated"
            else (measurement.unit_symbol or "dimensionless"),
            noun,
            design="matched_replicates",
        )
    # A rate's test runs on the rate in percent, so its contrasts are in
    # percentage points as the unit values shown beside them are.
    factor = 100.0 if measurement.endpoint_id == "percent_ciliated" else 1.0
    values = {
        (summary.condition, _replicate(summary.randomized_unit_id, summary.condition)): factor
        * summary.value
        for summary in reduction.summaries
    }
    # An intensity clipping can move carries bounds on every replicate.
    clipping_bounds = (
        {
            (summary.condition, _replicate(summary.randomized_unit_id, summary.condition)): (
                factor * summary.clipping_bound_low,
                factor * summary.clipping_bound_high,
            )
            for summary in reduction.summaries
        }
        if reduction.summaries
        and all(
            getattr(summary, "clipping_bound_low", None) is not None
            for summary in reduction.summaries
        )
        else None
    )
    kernel = run_matched_replicates_kernel(
        values, groups, reference, clipping_bounds=clipping_bounds
    )
    contrasts = tuple(_matched_contrast(item, groups) for item in kernel.contrasts)
    omnibus = None
    if kernel.omnibus is not None:
        block = kernel.omnibus
        tested = isinstance(block, RandomizedBlockResult)
        omnibus = OmnibusOutcome(
            block.status,
            block.statistic if tested else None,
            float(block.df_num) if tested else None,
            float(block.df_den) if tested else None,
            block.p_value if tested else None,
            None if tested else block.reason_code,
            None if tested else block.detail,
            "matched_replicates",
            tuple(sorted(block.replicates_used, key=replicate_label_key)),
            block.groups_left_out,
        )
    if any(c.status == "inferential" for c in contrasts) or (
        omnibus is not None and omnibus.status == "inferential"
    ):
        status = "inferential"
        reason = None
    else:
        status = "descriptive_only"
        reason = next(
            (c.detail for c in contrasts if c.detail),
            None if omnibus is None else omnibus.detail,
        )
    extra_units = () if assumed is None else assumed.units
    extra_unavailable = () if assumed is None else assumed.unavailable
    extra_objects = () if assumed is None else assumed.objects
    units = (*_unit_values(reduction.summaries, cohort), *extra_units)
    clipping_sentence = _clipping_not_tested_sentence(units, contrasts, omnibus, groups)
    group_rows = _group_summaries(
        groups,
        units,
        (*reduction.unavailable_units, *extra_unavailable),
        excluded_objects=_excluded_object_counts(cohort, declaration),
    )
    paired = _paired_labels(contrasts, omnibus)
    scale = (
        "percentage points"
        if measurement.endpoint_id == "percent_ciliated"
        else (measurement.unit_symbol or "dimensionless")
    )
    if _is_log_scale(measurement.endpoint_id):
        units, group_rows, contrasts = _to_fold_change_display(units, group_rows, contrasts)
        scale = "fold change"
    notices = _matched_notices(contrasts, omnibus, len(groups))
    beside = _beside_assumed_notice(group_rows)
    if beside is not None:
        notices.append(beside)
    if defaulted is not None:
        notices.append(f"No reference group was chosen; {defaulted} is used as the reference.")
    unmeasured = _unmeasured_notice(cohort, noun, images)
    if unmeasured is not None:
        notices.append(unmeasured)
    out_of_scope = _ratio_scope_notice(cohort, noun)
    if out_of_scope is not None:
        notices.append(out_of_scope)
    if assumed_failure is not None:
        notices.append(assumed_failure)
    return MeasurementOutcome(
        measurement,
        status,
        reason,
        method_label(
            len(groups),
            replicates_matched=True,
            contrasts=reference is not None,
            replicate_values=replicate_value_word(measurement.endpoint_id),
        ),
        group_rows,
        units,
        _in_group_order((*_object_values(cohort, declaration, images), *extra_objects), groups),
        contrasts,
        omnibus,
        tuple(notices),
        measurement.label,
        measurement.unit_symbol,
        scale,
        noun,
        _joined(_matched_not_tested_sentence(contrasts), clipping_sentence),
        design="matched_replicates",
        paired_replicates=frozenset(paired),
    )


class AnalysisCancelledError(Exception):
    """Raised from a progress callback to stop a comparison before it finishes."""


ProgressCallback = Callable[[int, int, str], None]
"""Called before each measurement with (measurements done, total, measurement label)."""


def selected_families(
    project: AnalysisProject, runs: Mapping[str, RunFolder]
) -> tuple[MeasurementFamily, ...]:
    """Resolve the measurements to analyze.

    Parameters
    ----------
    project : AnalysisProject
        Comparison to analyze.
    runs : Mapping[str, RunFolder]
        Run folders keyed by run identifier.

    Returns
    -------
    tuple[MeasurementFamily, ...]
        Explicit selections in project order, or all available families
        when the selection is empty.

    Raises
    ------
    KeyError
        If :func:`~.families.family` does not recognize a selection.
    """

    if project.settings.measurements:
        return tuple(family(item) for item in project.settings.measurements)
    return available_families(tuple(runs.values()))


def run_project(
    project: AnalysisProject,
    *,
    runs: Mapping[str, RunFolder] | None = None,
    progress: ProgressCallback | None = None,
    cancelled: Callable[[], bool] | None = None,
    run_names: Mapping[str, str] | None = None,
) -> CompareRun:
    """Compare biological replicates at 95% confidence. If any group has only an assumed
    replicate, summarize without tests. Otherwise show assumed replicates separately
    and exclude them from group summaries.

    Use Welch tests for independent groups and paired tests on shared labels for
    matched groups. With three or more groups use a Bonferroni family of reference
    contrasts when a reference is set. Withhold tests with fewer than two pairs or
    unbounded clipping. Report log-scale results as geometric means and fold changes.
    """

    loaded = dict(load_runs(project) if runs is None else runs)
    names = distinct_run_names(loaded, run_names)
    validation = validate_project(project, loaded, names)
    completed = datetime.now(UTC).isoformat()
    if validation.blocking:
        return CompareRun(
            project, validation, (), ciliascope.provenance_version, completed, run_names=names
        )
    images = _compared_images(project, names)
    groups = project.groups()
    sole_assumed = _sole_assumed_groups(project)
    any_assumed = bool(_assumed_unit_ids(project))
    selected = selected_families(project, loaded)
    profiles = []
    binned_profiles = []
    outcomes = []
    loader = CohortLoader()

    def stop_if_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise AnalysisCancelledError()

    # One comparison is one pass over the run folders: every measurement
    # reads the same manifests and tables, so each is verified once here
    # rather than once per measurement.
    with loader.analysis_pass(check_cancelled=stop_if_cancelled):
        for index, measurement in enumerate(selected):
            stop_if_cancelled()
            if progress is not None:
                progress(index, len(selected), measurement.label)
            marker = profile_family_marker(measurement.endpoint_id)
            if marker is not None:
                profiles.append(
                    _profile_outcome(project, measurement, loaded, marker, groups, loader)
                )
                continue
            binned = binned_family_parts(measurement.endpoint_id)
            if binned is not None:
                binned_profiles.append(
                    _binned_outcome(project, measurement, loaded, *binned, groups, loader)
                )
                continue
            try:
                request = endpoint_request_for(project, measurement.endpoint_id)
                if sole_assumed:
                    # A group whose only replicate is assumed cannot be
                    # tested, so the comparison is summarized and no test
                    # is called.
                    cohort = loader.load_verified(
                        derive_cohort_manifest(
                            project,
                            loaded,
                            endpoint_id=measurement.endpoint_id,
                            include_assumed=True,
                        ),
                        request,
                    )
                    outcomes.append(
                        _summarized_outcome(project, measurement, cohort, groups, images)
                    )
                    continue
                cohort = loader.load_verified(
                    derive_cohort_manifest(project, loaded, endpoint_id=measurement.endpoint_id),
                    request,
                )
                assumed = None
                assumed_failure = None
                if any_assumed:
                    # The assumed replicates are only shown, never tested, so
                    # one that cannot be read costs its own summary and not
                    # the tested result beside it.
                    try:
                        assumed = _assumed_units(
                            project,
                            measurement,
                            loader.load_verified(
                                derive_cohort_manifest(
                                    project,
                                    loaded,
                                    endpoint_id=measurement.endpoint_id,
                                    include_assumed=True,
                                ),
                                request,
                            ),
                            groups,
                            images,
                        )
                    except (ValueError, AvailabilityIntegrityError) as error:
                        assumed_failure = (
                            f"Replicate {ASSUMED_REPLICATE_LABEL} in "
                            f"{some_names(_beside_assumed_groups(project), shown=DESIGN_NAMES_SHOWN)} could not be "
                            f"summarized: {_failure_text(error, images)}"
                        )
                outcomes.append(
                    _outcome(
                        project, measurement, cohort, groups, images, assumed, assumed_failure
                    )
                )
            except (ValueError, AvailabilityIntegrityError) as error:
                declaration = get_analysis_endpoint_declaration(measurement.endpoint_id)
                outcomes.append(
                    MeasurementOutcome(
                        measurement,
                        "unavailable",
                        _failure_text(error, images),
                        method_label(
                            len(groups),
                            replicate_values=replicate_value_word(measurement.endpoint_id),
                        ),
                        (),
                        (),
                        (),
                        (),
                        None,
                        (),
                        measurement.label,
                        measurement.unit_symbol,
                        "percentage points"
                        if measurement.endpoint_id == "percent_ciliated"
                        else (measurement.unit_symbol or "dimensionless"),
                        _OBJECT_NOUNS[declaration.source_table_role],
                    )
                )
    return CompareRun(
        project,
        validation,
        tuple(outcomes),
        ciliascope.provenance_version,
        completed,
        tuple(profiles),
        names,
        tuple(binned_profiles),
    )


def _profile_outcome(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    loaded: Mapping[str, RunFolder],
    marker_id: str,
    project_groups: tuple[str, ...],
    loader: CohortLoader,
) -> ProfileOutcome:
    assignment = {
        (image.run_id, image.sample_id): (image.group, image.summary_replicate)
        for image in project.analyzed()
    }
    sole = _sole_assumed_groups(project)
    beside = tuple(
        dict.fromkeys(
            image.group
            for image in project.analyzed()
            if image.replicate_assumed and image.group not in sole
        )
    )
    try:
        reduction = reduce_marker_profiles(
            tuple(loaded.values()),
            assignment,
            marker_id=marker_id,
            rows_for=loader.table_rows,
            uncounted_wells=frozenset((group, ASSUMED_REPLICATE_LABEL) for group in beside),
            assumed_wells=frozenset(
                (group, ASSUMED_REPLICATE_LABEL) for group in (*sole, *beside)
            ),
            group_order=project.groups(),
        )
    except (OSError, KeyError, ValueError) as error:
        # A profile table that cannot be read marks this family, not the run;
        # the scalar families beside it still report.
        empty = MarkerProfileReduction(marker_id, GRID.copy(), {}, {}, 0)
        return ProfileOutcome(
            measurement,
            marker_id,
            empty,
            (),
            None,
            tuple(GroupSummary(group, None, 0, 0, 0) for group in project_groups),
            str(error),
        )
    groups = tuple(
        GroupSummary(
            group,
            None,
            condition.well_count if condition is not None else 0,
            sum(
                well.image_count
                for well in reduction.wells.values()
                if well.group == group and well.counted
            ),
            condition.cilium_count if condition is not None else 0,
            assumed_replicate="sole"
            if group in sole
            else ("beside_declared" if group in beside else None),
            excluded_object_count=reduction.excluded_by_measurement_by_group.get(group, 0),
        )
        for group in project_groups
        for condition in (reduction.conditions.get(group),)
    )
    # No p-value exists here to call exploratory; what two wells give is a
    # band with one degree of freedom.
    notices = _replicate_notices(
        groups, two_replicates="At least one group has only two wells, so its band is wide."
    )
    if reduction.excluded_unoriented_cilia:
        count = reduction.excluded_unoriented_cilia
        noun = "cilium" if count == 1 else "cilia"
        notices.append(
            f"{count} {noun} left out: base not established from the specimen, "
            "so the profile has no direction."
        )
    if reduction.excluded_short_cilia:
        count = reduction.excluded_short_cilia
        noun = "cilium" if count == 1 else "cilia"
        notices.append(f"{count} {noun} too short to place on the profile grid.")
    if reduction.excluded_malformed_cilia:
        count = reduction.excluded_malformed_cilia
        noun = "cilium" if count == 1 else "cilia"
        notices.append(
            f"{count} {noun} left out: a profile sample was not a finite number "
            "or the samples span no arclength."
        )
    if reduction.excluded_by_measurement_cilia:
        count = reduction.excluded_by_measurement_cilia
        noun = "cilium" if count == 1 else "cilia"
        notices.append(
            f"{count} {noun} left out: the measurement excluded them, as "
            "excluded_by in per_cilium.csv says (for example, touching an "
            "image edge the profile excludes)."
        )
    return ProfileOutcome(
        measurement, marker_id, reduction, tuple(notices), _not_tested_sentence(groups), groups
    )


def _cilia(count: int) -> str:
    return f"{count} {'cilium' if count == 1 else 'cilia'}"


def _binned_outcome(
    project: AnalysisProject,
    measurement: MeasurementFamily,
    loaded: Mapping[str, RunFolder],
    readout_id: str,
    marker_id: str,
    project_groups: tuple[str, ...],
    loader: CohortLoader,
) -> BinnedProfileOutcome:
    """Reduce one marker's bins for one readout, wells and conditions as the profile does."""

    assignment = {
        (image.run_id, image.sample_id): (image.group, image.summary_replicate)
        for image in project.analyzed()
    }
    sole = _sole_assumed_groups(project)
    beside = tuple(
        dict.fromkeys(
            image.group
            for image in project.analyzed()
            if image.replicate_assumed and image.group not in sole
        )
    )
    try:
        reduction = reduce_binned_profiles(
            tuple(loaded.values()),
            assignment,
            marker_id=marker_id,
            readout_id=readout_id,
            rows_for=loader.table_rows,
            uncounted_wells=frozenset((group, ASSUMED_REPLICATE_LABEL) for group in beside),
            assumed_wells=frozenset(
                (group, ASSUMED_REPLICATE_LABEL) for group in (*sole, *beside)
            ),
            group_order=project.groups(),
        )
    except (OSError, KeyError, ValueError) as error:
        # Bins that cannot be read, or that do not line up between runs,
        # mark this family, not the run; the families beside it still report.
        empty = BinnedProfileReduction(marker_id, readout_id, np.zeros(0), {}, {})
        return BinnedProfileOutcome(
            measurement,
            marker_id,
            readout_id,
            empty,
            (),
            None,
            tuple(GroupSummary(group, None, 0, 0, 0) for group in project_groups),
            str(error),
        )
    groups = tuple(
        GroupSummary(
            group,
            None,
            condition.wells if condition is not None else 0,
            sum(
                well.image_count
                for well in reduction.wells.values()
                if well.group == group and well.counted
            ),
            condition.cilia if condition is not None else 0,
            assumed_replicate="sole"
            if group in sole
            else ("beside_declared" if group in beside else None),
            excluded_object_count=reduction.excluded_by_measurement_by_group.get(group, 0),
            censored_cilia=condition.clipped_cilia if condition is not None else 0,
        )
        for group in project_groups
        for condition in (reduction.conditions.get(group),)
    )
    notices = _replicate_notices(
        groups, two_replicates="At least one group has only two wells, so its band is wide."
    )
    if reduction.excluded_unoriented_cilia:
        notices.append(
            f"{_cilia(reduction.excluded_unoriented_cilia)} left out: base not established "
            "from the specimen, so there is no base to measure distance from."
        )
    if reduction.cilia_without_bins:
        notices.append(
            f"{_cilia(reduction.cilia_without_bins)} left out: no value in any bin "
            "(the binned_profile status in per_cilium.csv says why)."
        )
    if reduction.excluded_malformed_cilia:
        notices.append(
            f"{_cilia(reduction.excluded_malformed_cilia)} left out: a bin value was not "
            "a finite number."
        )
    if reduction.excluded_by_measurement_cilia:
        notices.append(
            f"{_cilia(reduction.excluded_by_measurement_cilia)} left out: the measurement "
            "excluded them, as excluded_by in per_cilium.csv says."
        )
    return BinnedProfileOutcome(
        measurement,
        marker_id,
        readout_id,
        reduction,
        tuple(notices),
        _not_tested_sentence(groups),
        groups,
    )


__all__ = [
    "AnalysisCancelledError",
    "BinnedProfileOutcome",
    "CompareRun",
    "ContrastOutcome",
    "GroupSummary",
    "MeasurementOutcome",
    "ObjectValue",
    "OmnibusOutcome",
    "ProfileOutcome",
    "UnitValue",
    "load_runs",
    "run_project",
    "selected_families",
]
