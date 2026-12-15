"""Canonical independent-group analysis over verified cohort evidence.

Runs a predeclared two-condition comparison family
(:func:`run_canonical_analysis`) or one multi-group endpoint
(:func:`run_multigroup_analysis`) from loaded cohorts to typed results:
inferential, descriptive only, refused, or invalid. Refusals that depend
only on the declared design and the cohort's metadata are decided before any
measured value is read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ciliascope.analysis.clipping import (
    CLIPPING_UNBOUNDED,
    difference_bounds,
    is_unbounded,
    mean_bounds,
    unbounded_detail,
)
from ciliascope.analysis.cohort_loader import Cohort
from ciliascope.analysis.design_estimability import assess_canonical_two_group_design
from ciliascope.analysis.multigroup import (
    IndependentMultiGroupDesign,
    MultiGroupAnalysisSpecification,
    MultiGroupInvalidResult,
    MultiGroupRefusedResult,
    MultiGroupResult,
    NonIndependentMultiGroupDesign,
    run_multigroup_kernel,
)
from ciliascope.analysis.multigroup_reduction import reduce_multigroup_randomized_units
from ciliascope.analysis.reduction import (
    ReductionInputError,
    reduce_randomized_units,
)
from ciliascope.analysis.result import (
    AnalysisResultContext,
    CanonicalResult,
    DescriptiveOnlyResult,
    EffectSizeEstimate,
    GroupEstimate,
    InferentialResult,
    InvalidResult,
    RandomizedUnitSummary,
    RefusedResult,
    UnavailableRandomizedUnit,
    canonical_method_label,
)
from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    CanonicalEndpointId,
)
from ciliascope.analysis.statistics.effect_sizes import hedges_g
from ciliascope.analysis.statistics.multiple_testing import adjust_p_values
from ciliascope.analysis.statistics.tests import (
    WelchContrastEstimate,
    WelchContrastUnavailable,
    welch_satterthwaite_contrast,
)
from ciliascope.contracts.validators import require_sha256


@dataclass(frozen=True)
class CanonicalAnalysisRun:
    """The ordered results for one complete predeclared comparison family.

    Attributes
    ----------
    specification : CanonicalAnalysisSpecification
        The analysis run.
    results : tuple[CanonicalResult, ...]
        One result per family member, in the family's declared order.
    analysis_recipe_fingerprint : str or None
        SHA-256 fingerprint of the analysis recipe the run followed, if any.

    Raises
    ------
    ValueError
        If the results do not follow the declared member order exactly, or
        the fingerprint is not a lowercase, non-zero SHA-256 hex digest.
    TypeError
        If the fingerprint is not text.
    """

    specification: CanonicalAnalysisSpecification
    results: tuple[CanonicalResult, ...]
    analysis_recipe_fingerprint: str | None = None

    def __post_init__(self) -> None:
        expected = self.specification.family.member_ids
        observed = tuple(result.context.member_id for result in self.results)
        if observed != expected:
            raise ValueError("results must follow the complete declared family order")
        if self.analysis_recipe_fingerprint is not None:
            require_sha256(
                self.analysis_recipe_fingerprint,
                "analysis_recipe_fingerprint",
            )

    def result_for_member(self, member_id: str) -> CanonicalResult:
        """Look up a result by its family member identifier.

        Parameters
        ----------
        member_id : str
            Identifier declared in the comparison family.

        Returns
        -------
        CanonicalResult
            Outcome for the requested comparison.

        Raises
        ------
        ValueError
            If the family has no member with this identifier.
        RuntimeError
            If a validated run has no result for the declared member.
        """

        self.specification.family.require_member(member_id)
        for result in self.results:
            if result.context.member_id == member_id:
                return result
        raise RuntimeError("validated analysis run is missing a family member")


@dataclass(frozen=True)
class MultiGroupAnalysisRun:
    """One endpoint's complete multi-group result and reduced evidence.

    Attributes
    ----------
    specification : MultiGroupAnalysisSpecification
        The analysis run.
    result : MultiGroupResult
        The result; its specification must equal ``specification``.
    unit_summaries : tuple[RandomizedUnitSummary, ...]
        The reduced unit values; empty when the run stopped before reduction.
    unavailable_units : tuple[UnavailableRandomizedUnit, ...]
        Units without a value; empty when the run stopped before reduction.
    source_package_ids : tuple[str, ...]
        Sorted sample ids of every manifest sample in a declared group.
    analysis_recipe_fingerprint : str or None
        SHA-256 fingerprint of the analysis recipe the run followed, if any.
    """

    specification: MultiGroupAnalysisSpecification
    result: MultiGroupResult
    unit_summaries: tuple[RandomizedUnitSummary, ...]
    unavailable_units: tuple[UnavailableRandomizedUnit, ...]
    source_package_ids: tuple[str, ...]
    analysis_recipe_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.result.specification != self.specification:
            raise ValueError("multi-group result must match its run specification")
        if self.analysis_recipe_fingerprint is not None:
            require_sha256(
                self.analysis_recipe_fingerprint,
                "analysis_recipe_fingerprint",
            )


@dataclass(frozen=True)
class _TwoGroupClipping:
    """Each group's clipping bounds, the difference's, and the replicates left unbounded."""

    reference: tuple[float, float]
    condition: tuple[float, float]
    difference: tuple[float, float]
    unbounded_units: tuple[str, ...]


@dataclass(frozen=True)
class _PendingInference:
    context: AnalysisResultContext
    contrast: WelchContrastEstimate
    effect_size: EffectSizeEstimate | None
    clipping: _TwoGroupClipping | None = None


def _two_group_clipping(
    summaries: tuple[RandomizedUnitSummary, ...],
    specification: CanonicalAnalysisSpecification,
) -> _TwoGroupClipping | None:
    """The clipping bounds of a two-group comparison, or ``None`` for an endpoint without them."""

    design = specification.design
    reference = mean_bounds(
        (unit.clipping_bound_low, unit.clipping_bound_high)
        for unit in summaries
        if unit.condition == design.reference_condition
    )
    condition = mean_bounds(
        (unit.clipping_bound_low, unit.clipping_bound_high)
        for unit in summaries
        if unit.condition == design.condition
    )
    if reference is None or condition is None:
        return None
    return _TwoGroupClipping(
        reference,
        condition,
        difference_bounds(reference, condition),
        tuple(
            unit.randomized_unit_id
            for unit in summaries
            if is_unbounded(unit.clipping_bound_low, unit.clipping_bound_high)
        ),
    )


def topology_refusal_for_manifest(
    manifest: object,
    specification: CanonicalAnalysisSpecification | MultiGroupAnalysisSpecification,
) -> CanonicalAnalysisRun | MultiGroupAnalysisRun | None:
    """Return the outcome-blind refusal required by a reviewed topology.

    Parameters
    ----------
    manifest : object
        A cohort manifest; read for ``topology_disposition`` and ``samples``.
    specification : CanonicalAnalysisSpecification or MultiGroupAnalysisSpecification
        The analysis.

    Returns
    -------
    CanonicalAnalysisRun or MultiGroupAnalysisRun or None
        ``None`` unless the manifest's ``topology_disposition`` says
        ``inference_eligible`` is False; then a run of the specification's
        kind whose every result is refused with ``unsupported_randomization``.

    Raises
    ------
    TypeError
        If ``specification`` is of neither kind (only checked when the
        topology refuses).
    ValueError
        If the manifest has no sample in a compared condition or group.
    """

    topology = getattr(manifest, "topology_disposition", None)
    if topology is None or getattr(topology, "inference_eligible", None) is not False:
        return None
    if isinstance(specification, CanonicalAnalysisSpecification):
        source_package_ids = _source_package_ids_from_manifest(manifest, specification)
        return CanonicalAnalysisRun(
            specification=specification,
            results=tuple(
                RefusedResult(
                    context=_context(
                        specification,
                        member.member_id,
                        (),
                        source_package_ids,
                    ),
                    reason_code="unsupported_randomization",
                    detail=(
                        "The reviewed cohort topology does not support independent-group inference."
                    ),
                )
                for member in specification.family.members
            ),
        )
    if isinstance(specification, MultiGroupAnalysisSpecification):
        source_package_ids = _multigroup_source_package_ids_from_manifest(
            manifest,
            specification,
        )
        return _empty_multigroup_run(
            specification,
            MultiGroupRefusedResult(
                specification=specification,
                reason_code="unsupported_randomization",
                detail=(
                    "The reviewed cohort topology does not support independent-group inference."
                ),
            ),
            source_package_ids,
        )
    raise TypeError("specification must be a canonical or multi-group specification")


def run_canonical_analysis(
    cohorts_by_endpoint: Mapping[CanonicalEndpointId, Cohort],
    specification: CanonicalAnalysisSpecification,
) -> CanonicalAnalysisRun:
    """Compare conditions by Welch’s t on one value per randomized unit. Report
    condition minus reference, in percentage points for ciliation. Unbounded clipping
    permits descriptive results only.

    Adjust once at alpha = 1 − confidence level. Enter untested endpoints as p = 1 to
    preserve the declared family size.
    """

    if not isinstance(specification, CanonicalAnalysisSpecification):
        raise TypeError("specification must be a CanonicalAnalysisSpecification")
    cohorts = _validated_cohorts(cohorts_by_endpoint, specification)
    first_cohort = next(iter(cohorts.values()))
    topology_refusal = topology_refusal_for_manifest(first_cohort.manifest, specification)
    if topology_refusal is not None:
        if not isinstance(topology_refusal, CanonicalAnalysisRun):
            raise RuntimeError("canonical topology admission returned the wrong run type")
        return topology_refusal
    source_package_ids = _source_package_ids_from_manifest(
        first_cohort.manifest,
        specification,
    )
    admission = assess_canonical_two_group_design(
        study_design=first_cohort.study_design,
        manifest=first_cohort.manifest,
        specification=specification,
    )
    if admission.status != "admitted":
        result_class = RefusedResult if admission.status == "refused" else InvalidResult
        if admission.reason_code is None:
            raise RuntimeError("non-admitted design must carry a reason code")
        return CanonicalAnalysisRun(
            specification=specification,
            results=tuple(
                result_class(
                    context=_context(
                        specification,
                        member.member_id,
                        (),
                        source_package_ids,
                    ),
                    reason_code=admission.reason_code,
                    detail=admission.detail,
                )
                for member in specification.family.members
            ),
        )

    pending: list[_PendingInference | CanonicalResult] = []
    for member in specification.family.members:
        cohort = cohorts[member.endpoint_id]
        try:
            reduction = reduce_randomized_units(
                cohort,
                specification,
                member.member_id,
            )
        except ReductionInputError as error:
            pending.append(
                InvalidResult(
                    context=_context(
                        specification,
                        member.member_id,
                        (),
                        source_package_ids,
                    ),
                    reason_code=error.reason_code,
                    detail=error.detail,
                )
            )
            continue

        context = _context(
            specification,
            member.member_id,
            reduction.summaries,
            source_package_ids,
            reduction.unavailable_units,
        )
        reference_values = tuple(
            summary.value
            for summary in reduction.summaries
            if summary.condition == specification.design.reference_condition
        )
        condition_values = tuple(
            summary.value
            for summary in reduction.summaries
            if summary.condition == specification.design.condition
        )
        if not reference_values or not condition_values:
            pending.append(
                RefusedResult(
                    context=context,
                    reason_code="group_endpoint_unavailable",
                    detail=(
                        "At least one condition has no available randomized-unit endpoint value."
                    ),
                )
            )
            continue
        scale = 100.0 if member.endpoint_id == "percent_ciliated" else 1.0
        contrast = welch_satterthwaite_contrast(
            reference_values,
            condition_values,
            confidence_level=specification.confidence.level,
            value_scale=scale,
        )
        clipping = _two_group_clipping(reduction.summaries, specification)
        bounds = (
            {}
            if clipping is None
            else {
                "clipping_bound_low": clipping.difference[0],
                "clipping_bound_high": clipping.difference[1],
            }
        )
        if isinstance(contrast, WelchContrastUnavailable):
            pending.append(
                DescriptiveOnlyResult(
                    context=context,
                    groups=_groups(specification, contrast, clipping),
                    estimate=contrast.estimate,
                    reason_code=contrast.reason_code,
                    detail=_unavailable_detail(contrast.reason_code),
                    **bounds,
                )
            )
        elif clipping is not None and clipping.unbounded_units:
            # The test would run on the recorded medians, but clipping leaves
            # some replicate's median free to lie anywhere on one side, so the
            # difference it would test has no bound there.
            pending.append(
                DescriptiveOnlyResult(
                    context=context,
                    groups=_groups(specification, contrast, clipping),
                    estimate=contrast.estimate,
                    reason_code=CLIPPING_UNBOUNDED,
                    detail=unbounded_detail(clipping.unbounded_units),
                    **bounds,
                )
            )
        else:
            effect_size = None
            if (
                len(reference_values) >= 2
                and len(condition_values) >= 2
                and min(reference_values) != max(reference_values)
                and min(condition_values) != max(condition_values)
            ):
                standardized = hedges_g(condition_values, reference_values)
                effect_size = EffectSizeEstimate(
                    hedges_g=standardized.hedges_g,
                    cohens_d=standardized.cohens_d,
                    pooled_standard_deviation=standardized.pooled_standard_deviation,
                    n_reference=standardized.n_y,
                    n_condition=standardized.n_x,
                )
            pending.append(
                _PendingInference(
                    context=context,
                    contrast=contrast,
                    effect_size=effect_size,
                    clipping=clipping,
                )
            )

    adjusted = _adjusted_p_values(pending, specification)
    results: list[CanonicalResult] = []
    for index, item in enumerate(pending):
        if not isinstance(item, _PendingInference):
            results.append(item)
            continue
        contrast = item.contrast
        clipping = item.clipping
        results.append(
            InferentialResult(
                context=item.context,
                groups=_groups(specification, contrast, clipping),
                estimate=contrast.estimate,
                standard_error=contrast.standard_error,
                statistic=contrast.statistic,
                degrees_of_freedom=contrast.degrees_of_freedom,
                p_value=contrast.p_value,
                adjusted_p_value=adjusted[index],
                confidence_interval=contrast.confidence_interval,
                method=canonical_method_label(specification),
                effect_size=item.effect_size,
                clipping_bound_low=None if clipping is None else clipping.difference[0],
                clipping_bound_high=None if clipping is None else clipping.difference[1],
            )
        )
    return CanonicalAnalysisRun(specification=specification, results=tuple(results))


def run_multigroup_analysis(
    cohort: Cohort,
    specification: MultiGroupAnalysisSpecification,
) -> MultiGroupAnalysisRun:
    """Reduce one verified cohort endpoint and run the multi-group comparison.

    Parameters
    ----------
    cohort : Cohort
        The verified cohort, loaded for the specification's endpoint request.
    specification : MultiGroupAnalysisSpecification
        The multi-group analysis.

    Returns
    -------
    MultiGroupAnalysisRun
        Without reduced evidence when the design is non-independent or needs
        a count model (the kernel's own refusal), when the reviewed topology
        refuses inference, when the cohort randomizes another unit
        (``randomization_unit_mismatch``), or when reduction refuses the
        evidence (invalid, with the reduction's reason code). Otherwise the
        kernel's result over each group's unit values, with clipping bounds
        passed only when every unit summary carries them.

    Raises
    ------
    TypeError
        If ``cohort`` or ``specification`` has the wrong type.
    ValueError
        If the cohort was loaded for another endpoint request, or the
        manifest has no sample in a declared group.
    """

    if not isinstance(cohort, Cohort):
        raise TypeError("cohort must be a verified Cohort")
    if not isinstance(specification, MultiGroupAnalysisSpecification):
        raise TypeError("specification must be a MultiGroupAnalysisSpecification")
    if cohort.request != specification.endpoint.endpoint_request:
        raise ValueError("cohort does not match the declared endpoint request")
    source_package_ids = _multigroup_source_package_ids_from_manifest(
        cohort.manifest,
        specification,
    )

    design = specification.design
    if isinstance(design, NonIndependentMultiGroupDesign) or (
        isinstance(design, IndependentMultiGroupDesign)
        and design.rate_model_route == "count_model_required"
    ):
        return _empty_multigroup_run(
            specification,
            run_multigroup_kernel(specification, {}),
            source_package_ids,
        )

    topology_refusal = topology_refusal_for_manifest(cohort.manifest, specification)
    if topology_refusal is not None:
        if not isinstance(topology_refusal, MultiGroupAnalysisRun):
            raise RuntimeError("multi-group topology admission returned the wrong run type")
        return topology_refusal

    actual_unit_field = cohort.study_design.randomization_row_field
    if actual_unit_field != design.randomized_unit:
        return _empty_multigroup_run(
            specification,
            MultiGroupInvalidResult(
                specification=specification,
                reason_code="randomization_unit_mismatch",
                detail=(
                    "Loaded cohort randomization unit does not match the analysis specification."
                ),
            ),
            source_package_ids,
        )
    try:
        reduction = reduce_multigroup_randomized_units(cohort, specification)
    except ReductionInputError as error:
        return _empty_multigroup_run(
            specification,
            MultiGroupInvalidResult(
                specification=specification,
                reason_code=error.reason_code,
                detail=error.detail,
            ),
            source_package_ids,
        )
    groups = {
        group_id: tuple(
            summary.value for summary in reduction.summaries if summary.condition == group_id
        )
        for group_id in design.group_ids
    }
    # A detector-unit intensity carries clipping bounds on every unit.
    clipping_bounds = (
        {
            group_id: tuple(
                (summary.clipping_bound_low, summary.clipping_bound_high)
                for summary in reduction.summaries
                if summary.condition == group_id
            )
            for group_id in design.group_ids
        }
        if reduction.summaries
        and all(summary.clipping_bound_low is not None for summary in reduction.summaries)
        else None
    )
    return MultiGroupAnalysisRun(
        specification=specification,
        result=run_multigroup_kernel(specification, groups, clipping_bounds),
        unit_summaries=reduction.summaries,
        unavailable_units=reduction.unavailable_units,
        source_package_ids=source_package_ids,
    )


def _empty_multigroup_run(
    specification: MultiGroupAnalysisSpecification,
    result: MultiGroupResult,
    source_package_ids: tuple[str, ...],
) -> MultiGroupAnalysisRun:
    return MultiGroupAnalysisRun(
        specification=specification,
        result=result,
        unit_summaries=(),
        unavailable_units=(),
        source_package_ids=source_package_ids,
    )


def _multigroup_source_package_ids_from_manifest(
    manifest: object,
    specification: MultiGroupAnalysisSpecification,
) -> tuple[str, ...]:
    samples = getattr(manifest, "samples", ())
    group_ids = set(specification.design.group_ids)
    package_ids = tuple(
        sorted({sample.sample_id for sample in samples if sample.condition in group_ids})
    )
    if not package_ids:
        raise ValueError("cohort manifest must contain source package identities")
    return package_ids


def _validated_cohorts(
    value: Mapping[CanonicalEndpointId, Cohort],
    specification: CanonicalAnalysisSpecification,
) -> dict[CanonicalEndpointId, Cohort]:
    if not isinstance(value, Mapping):
        raise TypeError("cohorts_by_endpoint must be a mapping")
    expected = {endpoint.endpoint_id for endpoint in specification.endpoints}
    if set(value) != expected:
        raise ValueError("cohort endpoint keys must exactly match declared endpoints")
    cohorts = dict(value)
    first_manifest = None
    first_fingerprint = None
    for endpoint in specification.endpoints:
        cohort = cohorts[endpoint.endpoint_id]
        if not isinstance(cohort, Cohort):
            raise TypeError(f"cohort for {endpoint.endpoint_id!r} must be a verified Cohort")
        if cohort.request != endpoint.endpoint_request:
            raise ValueError(
                f"cohort for {endpoint.endpoint_id!r} does not match its endpoint request"
            )
        manifest = cohort.manifest
        fingerprint_method = getattr(manifest, "fingerprint", None)
        fingerprint = fingerprint_method() if callable(fingerprint_method) else None
        if first_manifest is None:
            first_manifest = manifest
            first_fingerprint = fingerprint
        elif fingerprint is not None and first_fingerprint is not None:
            if fingerprint != first_fingerprint:
                raise ValueError("all endpoint cohorts must come from the same manifest")
        elif manifest is not first_manifest:
            raise ValueError("all endpoint cohorts must come from the same manifest")
    return cohorts


def _source_package_ids_from_manifest(
    manifest: object,
    specification: CanonicalAnalysisSpecification,
) -> tuple[str, ...]:
    samples = getattr(manifest, "samples", ())
    compared_conditions = {
        specification.design.reference_condition,
        specification.design.condition,
    }
    package_ids = tuple(
        sorted({sample.sample_id for sample in samples if sample.condition in compared_conditions})
    )
    if not package_ids:
        raise ValueError("cohort manifest must contain source package identities")
    return package_ids


def _context(
    specification: CanonicalAnalysisSpecification,
    member_id: str,
    unit_summaries,
    source_package_ids: tuple[str, ...],
    unavailable_units=(),
) -> AnalysisResultContext:
    return AnalysisResultContext(
        specification=specification,
        member_id=member_id,
        unit_summaries=tuple(unit_summaries),
        source_package_ids=source_package_ids,
        unavailable_units=tuple(unavailable_units),
    )


def _groups(
    specification, contrast, clipping: _TwoGroupClipping | None = None
) -> tuple[GroupEstimate, GroupEstimate]:
    reference = (None, None) if clipping is None else clipping.reference
    condition = (None, None) if clipping is None else clipping.condition
    return (
        GroupEstimate(
            condition=specification.design.reference_condition,
            mean=contrast.reference_mean,
            randomized_unit_count=contrast.n_reference,
            clipping_bound_low=reference[0],
            clipping_bound_high=reference[1],
        ),
        GroupEstimate(
            condition=specification.design.condition,
            mean=contrast.condition_mean,
            randomized_unit_count=contrast.n_condition,
            clipping_bound_low=condition[0],
            clipping_bound_high=condition[1],
        ),
    )


def _unavailable_detail(reason_code: str) -> str:
    if reason_code == "insufficient_randomized_units":
        return "Each condition requires at least two randomized-unit values for inference."
    if reason_code == "degenerate_variance":
        return "The condition contrast has zero total between-unit variance."
    raise RuntimeError(f"unknown Welch unavailability reason {reason_code!r}")


def _adjusted_p_values(
    pending: list[_PendingInference | CanonicalResult],
    specification: CanonicalAnalysisSpecification,
) -> tuple[float, ...]:
    raw = tuple(
        item.contrast.p_value if isinstance(item, _PendingInference) else 1.0 for item in pending
    )
    adjusted = adjust_p_values(
        raw,
        method=specification.family.adjustment_method,
        alpha=1.0 - specification.confidence.level,
        hypothesis_ids=specification.family.member_ids,
        mtc_family_id=specification.family.family_id,
    )
    return tuple(result.adjusted_p_value for result in adjusted)


__all__ = [
    "CanonicalAnalysisRun",
    "MultiGroupAnalysisRun",
    "run_canonical_analysis",
    "run_multigroup_analysis",
]
