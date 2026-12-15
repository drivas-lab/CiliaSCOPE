"""Analysis-family and project-lead-approval contracts for cohort manifests.

A cohort manifest declares one or more multiple-testing families and, where
an override needs sign-off, a typed project-lead approval token. Both are
self-contained vocabulary the manifest composes: ``AnalysisFamily`` fixes the
property set, intent, shape, and correction method for one family, and
``ProjectLeadApprovalToken`` records a dated, attributed approval for an
override the manifest cannot grant silently. ``CohortManifest`` and
``CohortManifestRow`` live in ``cohort_manifest`` and import these here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from .validators import optional_bool, require_present_text, require_text, require_utc_timestamp
from .measurement_profile import PROFILE_METRIC_PROPERTIES
from .provenance import is_placeholder_provenance_text

AnalysisIntent = Literal["exploratory", "confirmatory"]
AnalysisShape = Literal["scalar_family", "pointwise_profile"]
MultipleTestingMethod = Literal["holm", "bonferroni", "bh", "by"]
ProjectLeadApprovalKind = Literal[
    "biological_unit_modality_other",
    "pre_registration_amendment",
]

ANALYSIS_INTENTS: tuple[str, ...] = ("exploratory", "confirmatory")
ANALYSIS_SHAPES: tuple[str, ...] = ("scalar_family", "pointwise_profile")
MULTIPLE_TESTING_METHODS: tuple[str, ...] = ("holm", "bonferroni", "bh", "by")
PROJECT_LEAD_APPROVAL_KINDS: tuple[str, ...] = (
    "biological_unit_modality_other",
    "pre_registration_amendment",
)


@dataclass(frozen=True)
class AnalysisFamily:
    """One multiple-testing family declared by the cohort manifest."""

    properties: tuple[str, ...]
    analysis_intent: AnalysisIntent
    analysis_shape: AnalysisShape
    mtc_method: MultipleTestingMethod
    requires_reference_condition: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.properties, (list, tuple)):
            raise TypeError(
                "analyses_by_family properties must be a list or tuple, "
                f"got {type(self.properties).__name__}"
            )
        properties = tuple(self.properties)
        if not properties:
            raise ValueError("analyses_by_family properties must be non-empty")
        for index, property_name in enumerate(properties):
            require_text(property_name, f"properties[{index}]")
        object.__setattr__(self, "properties", properties)
        analysis_intent = require_text(self.analysis_intent, "analysis_intent")
        if analysis_intent not in ANALYSIS_INTENTS:
            raise ValueError(
                f"analysis_intent must be one of {ANALYSIS_INTENTS}, got {analysis_intent!r}"
            )
        analysis_shape = require_text(self.analysis_shape, "analysis_shape")
        if analysis_shape not in ANALYSIS_SHAPES:
            raise ValueError(
                f"analysis_shape must be one of {ANALYSIS_SHAPES}, got {analysis_shape!r}"
            )
        _validate_shape_property_consistency(analysis_shape, properties)
        mtc_method = require_text(self.mtc_method, "mtc_method")
        if mtc_method not in MULTIPLE_TESTING_METHODS:
            raise ValueError(
                f"mtc_method must be one of {MULTIPLE_TESTING_METHODS}, got {mtc_method!r}"
            )
        if not isinstance(self.requires_reference_condition, bool):
            raise TypeError(
                "requires_reference_condition must be a bool, got "
                f"{type(self.requires_reference_condition).__name__}"
            )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "properties": list(self.properties),
            "analysis_intent": self.analysis_intent,
            "analysis_shape": self.analysis_shape,
            "mtc_method": self.mtc_method,
        }
        if self.requires_reference_condition:
            payload["requires_reference_condition"] = True
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AnalysisFamily:
        expected = {
            "properties",
            "analysis_intent",
            "analysis_shape",
            "mtc_method",
            "requires_reference_condition",
        }
        unknown = set(payload) - expected
        if unknown:
            raise ValueError(f"analysis family contains unknown field(s): {sorted(unknown)}")
        required = expected - {"requires_reference_condition"}
        missing = required - set(payload)
        if missing:
            raise ValueError(f"analysis family is missing field(s): {sorted(missing)}")
        properties = payload.get("properties")
        if not isinstance(properties, (list, tuple)):
            raise TypeError("analysis family properties must be a list or tuple")
        return cls(
            properties=tuple(properties),  # type: ignore[arg-type]
            analysis_intent=require_present_text(
                payload.get("analysis_intent"),
                "analysis_intent",
            ),
            analysis_shape=require_present_text(
                payload.get("analysis_shape"),
                "analysis_shape",
            ),
            mtc_method=require_present_text(
                payload.get("mtc_method"),
                "mtc_method",
            ),
            requires_reference_condition=optional_bool(
                payload.get("requires_reference_condition"),
                "requires_reference_condition",
                default=False,
            ),
        )


def require_recipe_for_confirmatory_families(
    analyses_by_family: Mapping[str, AnalysisFamily],
    *,
    has_analysis_recipe: bool,
) -> None:
    """Refuse confirmatory families that no analysis recipe authorizes.

    A confirmatory result is only as trustworthy as the recipe that authorizes
    it: availability refuses a confirmatory endpoint unless a validated,
    reported recipe binds it. Without a recipe that check has nothing to run
    against, so a confirmatory family must come with one.
    """

    confirmatory = sorted(
        family_id
        for family_id, family in analyses_by_family.items()
        if family.analysis_intent == "confirmatory"
    )
    if confirmatory and not has_analysis_recipe:
        raise ValueError(
            "confirmatory analysis families require an analysis_recipe naming "
            f"the recipe that authorizes them; none is declared for {confirmatory}"
        )


@dataclass(frozen=True)
class ProjectLeadApprovalToken:
    """Typed local approval for cohort-analysis overrides."""

    approval_kind: ProjectLeadApprovalKind
    cohort_name: str
    project_lead_email: str
    approved_at_utc: str
    rationale: str

    def __post_init__(self) -> None:
        approval_kind = require_text(self.approval_kind, "approval_kind")
        if approval_kind not in PROJECT_LEAD_APPROVAL_KINDS:
            raise ValueError(
                f"approval_kind must be one of {PROJECT_LEAD_APPROVAL_KINDS}, got {approval_kind!r}"
            )
        require_text(self.cohort_name, "cohort_name")
        _validate_provenance_text(self.project_lead_email, "project_lead_email")
        _require_utc_timestamp(self.approved_at_utc, "approved_at_utc")
        _validate_provenance_text(self.rationale, "rationale")

    def to_dict(self) -> dict[str, object]:
        return {
            "approval_kind": self.approval_kind,
            "cohort_name": self.cohort_name,
            "project_lead_email": self.project_lead_email,
            "approved_at_utc": self.approved_at_utc,
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
    ) -> ProjectLeadApprovalToken:
        allowed_keys = {
            "approval_kind",
            "cohort_name",
            "project_lead_email",
            "approved_at_utc",
            "rationale",
        }
        for key in payload:
            if not isinstance(key, str):
                raise TypeError("project_lead_approval keys must be strings")
            if key not in allowed_keys:
                raise ValueError(f"project_lead_approval contains unknown field {key!r}")
        return cls(
            approval_kind=require_present_text(
                payload.get("approval_kind"),
                "approval_kind",
            ),
            cohort_name=require_present_text(payload.get("cohort_name"), "cohort_name"),
            project_lead_email=require_present_text(
                payload.get("project_lead_email"),
                "project_lead_email",
            ),
            approved_at_utc=require_present_text(
                payload.get("approved_at_utc"),
                "approved_at_utc",
            ),
            rationale=require_present_text(payload.get("rationale"), "rationale"),
        )


def _validate_shape_property_consistency(
    analysis_shape: str,
    properties: tuple[str, ...],
) -> None:
    profile_properties = [name for name in properties if name in PROFILE_METRIC_PROPERTIES]
    if analysis_shape == "pointwise_profile":
        if len(profile_properties) != len(properties):
            scalar = [name for name in properties if name not in PROFILE_METRIC_PROPERTIES]
            raise ValueError(
                "pointwise_profile analysis_shape requires every property to be a "
                f"profile metric {sorted(PROFILE_METRIC_PROPERTIES)}; non-profile "
                f"properties {scalar} are not allowed in a pointwise family"
            )
    elif profile_properties:
        raise ValueError(
            "scalar_family analysis_shape must not list profile-metric properties "
            f"{sorted(profile_properties)}; declare analysis_shape='pointwise_profile' "
            "for a per-coordinate profile comparison"
        )


def _normalize_analysis_families(
    families: Mapping[str, AnalysisFamily | Mapping[str, object]],
) -> dict[str, AnalysisFamily]:
    if not isinstance(families, Mapping):
        raise TypeError("analyses_by_family must be a mapping")
    if not families:
        raise ValueError("analyses_by_family must contain at least one family")
    normalized: dict[str, AnalysisFamily] = {}
    for family_id, family in families.items():
        require_text(family_id, "analysis family id")
        if isinstance(family, AnalysisFamily):
            normalized[family_id] = family
        elif isinstance(family, Mapping):
            normalized[family_id] = AnalysisFamily.from_dict(family)
        else:
            raise TypeError(
                "analyses_by_family values must be AnalysisFamily or mapping, "
                f"got {type(family).__name__}"
            )
    return normalized


def _normalize_project_lead_approval(
    approval: ProjectLeadApprovalToken | Mapping[str, object] | None,
) -> ProjectLeadApprovalToken | None:
    if approval is None:
        return None
    if isinstance(approval, ProjectLeadApprovalToken):
        return approval
    if isinstance(approval, Mapping):
        return ProjectLeadApprovalToken.from_dict(approval)
    raise TypeError(
        "project_lead_approval must be ProjectLeadApprovalToken or mapping, "
        f"got {type(approval).__name__}"
    )


def _validate_other_modality_approval(
    approval: ProjectLeadApprovalToken | None,
    *,
    cohort_name: str,
    expected_project_lead_email: str | None,
) -> None:
    if approval is None:
        raise ValueError("biological_unit_modality='other' requires a project-lead approval token")
    if approval.approval_kind != "biological_unit_modality_other":
        raise ValueError(
            "project_lead_approval approval_kind must be 'biological_unit_modality_other'"
        )
    if approval.cohort_name != cohort_name:
        raise ValueError("project_lead_approval cohort_name must match the cohort manifest")
    if expected_project_lead_email is not None:
        _validate_provenance_text(
            expected_project_lead_email,
            "expected_project_lead_email",
        )
        if approval.project_lead_email != expected_project_lead_email:
            raise ValueError(
                "project_lead_approval project_lead_email must match the "
                "workspace project_lead_email"
            )


def _validate_provenance_text(value: str, field_name: str) -> None:
    require_text(value, field_name)
    if is_placeholder_provenance_text(value):
        raise ValueError(f"{field_name} must be absent when unknown, not placeholder {value!r}")


def _require_utc_timestamp(value: str, field_name: str) -> None:
    """Refuse anything but a UTC timestamp written with the ``Z`` suffix.

    Approval and acquisition records are compared as text, so one spelling of
    UTC is required on top of the shared UTC check.
    """

    _validate_provenance_text(value, field_name)
    if not value.endswith("Z"):
        raise ValueError(f"{field_name} must be an ISO-8601 UTC timestamp ending in 'Z'")
    require_utc_timestamp(value, field_name)
