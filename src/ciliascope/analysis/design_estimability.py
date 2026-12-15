"""Outcome-blind admission for an independent two-group comparison.

Admission is decided from the declared design and the cohort's hierarchy and
condition metadata alone, never from measured values, so it can run before a
comparison rather than stand as a verdict on its outcome.

The check depends on the design a comparison declares, not on which quantity
it measures, so it applies equally to a comparison routed through a declared
canonical endpoint and to one over a panel of per-object properties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    IndependentTwoGroupDesign,
)
from ciliascope.analysis.study_design import StudyDesignRequest


class _ManifestSample(Protocol):
    condition: str


class _Manifest(Protocol):
    samples: tuple[_ManifestSample, ...]
    reference_condition: str | None


@dataclass(frozen=True)
class DesignAdmission:
    """A structural admission decision made without measurement values.

    Attributes
    ----------
    status : {"admitted", "refused", "invalid"}
        ``refused`` when the design is well formed but needs a model other
        than the independent two-group comparison; ``invalid`` when the
        declaration contradicts the cohort.
    reason_code : str or None
        ``None`` when admitted.
    detail : str
        Explanation; empty when admitted.
    """

    status: Literal["admitted", "refused", "invalid"]
    reason_code: str | None
    detail: str


def assess_two_group_design(
    *,
    study_design: StudyDesignRequest,
    manifest: _Manifest,
    design: IndependentTwoGroupDesign,
) -> DesignAdmission:
    """Decide whether a two-group comparison may run, from metadata only.

    Parameters
    ----------
    study_design : StudyDesignRequest
        The cohort's declared hierarchy and randomization.
    manifest : _Manifest
        The cohort manifest (its samples' conditions and its reference
        condition).
    design : IndependentTwoGroupDesign
        The comparison's declared design.

    Returns
    -------
    DesignAdmission
        The first failing check, in this order, or ``admitted``:

        - ``invalid`` / ``randomization_unit_mismatch``: the design's
          randomized unit is not the cohort's randomization row field;
        - ``refused`` / ``separate_design_model_required``: the cohort's
          experimental design is ``other``;
        - ``invalid`` / ``unknown_experimental_design``: the design is
          neither ``nested_biological_replicates`` nor
          ``independent_images``;
        - ``invalid`` / ``declared_condition_absent``: a compared condition
          has no sample;
        - ``invalid`` / ``reference_condition_mismatch``: the manifest
          declares a different reference condition.
    """

    declared_unit = design.randomized_unit
    actual_unit = study_design.randomization_row_field
    if declared_unit != actual_unit:
        return DesignAdmission(
            status="invalid",
            reason_code="randomization_unit_mismatch",
            detail=(
                f"Analysis declares {declared_unit!r}, but the cohort randomizes "
                f"{actual_unit!r}."
            ),
        )

    if study_design.experimental_design == "other":
        return DesignAdmission(
            status="refused",
            reason_code="separate_design_model_required",
            detail=(
                "The cohort declares a study-design family outside the independent "
                "baseline."
            ),
        )
    if study_design.experimental_design not in {
        "nested_biological_replicates",
        "independent_images",
    }:
        return DesignAdmission(
            status="invalid",
            reason_code="unknown_experimental_design",
            detail=f"Unknown experimental design {study_design.experimental_design!r}.",
        )

    observed_conditions = {sample.condition for sample in manifest.samples}
    declared_conditions = {
        design.reference_condition,
        design.condition,
    }
    missing = declared_conditions - observed_conditions
    if missing:
        return DesignAdmission(
            status="invalid",
            reason_code="declared_condition_absent",
            detail=f"Declared condition(s) absent from the cohort: {sorted(missing)}.",
        )
    reference = manifest.reference_condition
    if reference is not None and reference != design.reference_condition:
        return DesignAdmission(
            status="invalid",
            reason_code="reference_condition_mismatch",
            detail=(
                f"Analysis reference {design.reference_condition!r} does "
                f"not match cohort reference {reference!r}."
            ),
        )
    return DesignAdmission(status="admitted", reason_code=None, detail="")


def assess_canonical_two_group_design(
    *,
    study_design: StudyDesignRequest,
    manifest: _Manifest,
    specification: CanonicalAnalysisSpecification,
) -> DesignAdmission:
    """Assess the declared two-group design against its cohort.

    Parameters
    ----------
    study_design : StudyDesignRequest
        Cohort hierarchy and randomization.
    manifest : _Manifest
        Observed conditions and declared reference.
    specification : CanonicalAnalysisSpecification
        Analysis whose design is being checked.

    Returns
    -------
    DesignAdmission
        Admission or the first failed check from :func:`assess_two_group_design`.
    """

    return assess_two_group_design(
        study_design=study_design,
        manifest=manifest,
        design=specification.design,
    )


__all__ = [
    "DesignAdmission",
    "assess_canonical_two_group_design",
    "assess_two_group_design",
]
