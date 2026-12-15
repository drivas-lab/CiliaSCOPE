"""Multi-group routing over the canonical randomized-unit reducers."""

from __future__ import annotations

from ciliascope.analysis.cohort_loader import Cohort
from ciliascope.analysis.multigroup import MultiGroupAnalysisSpecification
from ciliascope.analysis.reduction import (
    RandomizedUnitReduction,
    ReductionInputError,
    _declared_units,
    _reduce_for_endpoint,
)


def reduce_multigroup_randomized_units(
    cohort: Cohort,
    specification: MultiGroupAnalysisSpecification,
) -> RandomizedUnitReduction:
    """Reduce a cohort to one endpoint value per randomized unit, for every group.

    The multi-group counterpart of
    :func:`ciliascope.analysis.reduction.reduce_randomized_units`: the same
    endpoint reducer, applied to the samples of every group the design
    declares.

    Parameters
    ----------
    cohort : Cohort
        The loaded, verified cohort.
    specification : MultiGroupAnalysisSpecification
        The analysis; its design names the groups and the randomized unit.

    Returns
    -------
    RandomizedUnitReduction
        Unit summaries and unavailable units, each ordered by the design's
        group order and then by randomized-unit id.

    Raises
    ------
    ReductionInputError
        If the cohort was loaded for a different endpoint request
        (``endpoint_request_mismatch``) or randomization field
        (``randomization_unit_mismatch``), or if the cohort's samples or
        source rows are malformed (see
        :func:`ciliascope.analysis.reduction.reduce_randomized_units`).
    """

    endpoint = specification.endpoint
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
        allowed_conditions=set(specification.design.group_ids),
    )
    summaries, unavailable = _reduce_for_endpoint(endpoint, cohort, declared_units, sample_to_unit)
    group_order = {group_id: index for index, group_id in enumerate(specification.design.group_ids)}
    summary_key = lambda value: (
        group_order[value.condition],
        value.randomized_unit_id,
    )
    return RandomizedUnitReduction(
        endpoint_id=endpoint.endpoint_id,
        summaries=tuple(sorted(summaries, key=summary_key)),
        unavailable_units=tuple(sorted(unavailable, key=summary_key)),
    )


__all__ = ["reduce_multigroup_randomized_units"]
