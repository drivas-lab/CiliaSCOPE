"""Cohort analysis manifest contracts."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import Literal, cast

from ciliascope.knowledge.markers import MarkerLibraryEntry

from .serde import (
    fingerprint_payload,
    stringify_path,
)
from .validators import (
    present_text_or_none,
    require_finite,
    require_int,
    require_real_number,
    require_sha256,
    require_text,
)
from .analysis_families import (
    AnalysisFamily,
    ProjectLeadApprovalToken,
    _normalize_analysis_families,
    _normalize_project_lead_approval,
    _require_utc_timestamp,
    _validate_other_modality_approval,
    _validate_provenance_text,
    require_recipe_for_confirmatory_families,
)
from .analysis_recipe import AnalysisRecipe
from .channels import ChannelLayoutBinding
from .experimental_hierarchy import (
    ExperimentalHierarchy,
    RandomizationSpecification,
    validate_experimental_structure,
)
from .provenance import is_unacceptable_annotator_identity

# The version of the study (cohort manifest) this build writes and reads.
COHORT_MANIFEST_SCHEMA_VERSION = "1.7"


def refuse_unread_cohort_manifest_schema(version: object) -> None:
    """Refuse a study of any version but the one this build writes."""

    if version != COHORT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"This study is at version {version}, which this version of CiliaSCOPE "
            "does not read; build the study again."
        )


TopologyStatus = Literal[
    "verified_independent",
    "verified_blocked",
    "unverifiable",
]

TOPOLOGY_STATUSES: tuple[str, ...] = (
    "verified_independent",
    "verified_blocked",
    "unverifiable",
)

ExperimentalDesign = Literal[
    "nested_biological_replicates",
    "independent_images",
    "other",
]
BiologicalUnitModality = Literal[
    "separate_animals",
    "separate_organoids",
    "separate_patient_lines",
    "separate_differentiations",
    "independent_wells",
    "other",
]

EXPERIMENTAL_DESIGNS: tuple[str, ...] = (
    "nested_biological_replicates",
    "independent_images",
    "other",
)
BIOLOGICAL_UNIT_MODALITIES: tuple[str, ...] = (
    "separate_animals",
    "separate_organoids",
    "separate_patient_lines",
    "separate_differentiations",
    "independent_wells",
    "other",
)


@dataclass(frozen=True)
class TopologyDisposition:
    """Privacy-safe cohort topology verdict bound to its reviewed receipt."""

    status: TopologyStatus
    reason_code: str
    inference_eligible: bool
    topology_receipt_semantic_sha256: str

    def __post_init__(self) -> None:
        status = require_text(self.status, "topology_disposition.status")
        if status not in TOPOLOGY_STATUSES:
            raise ValueError(
                f"topology_disposition.status must be one of {TOPOLOGY_STATUSES}, got {status!r}"
            )
        require_text(self.reason_code, "topology_disposition.reason_code")
        if not isinstance(self.inference_eligible, bool):
            raise TypeError(
                "topology_disposition.inference_eligible must be a bool, got "
                f"{type(self.inference_eligible).__name__}"
            )
        expected_eligible = status == "verified_independent"
        if self.inference_eligible is not expected_eligible:
            raise ValueError(
                "topology_disposition.inference_eligible must be true only for "
                "status='verified_independent'"
            )
        require_text(
            self.topology_receipt_semantic_sha256,
            "topology_disposition.topology_receipt_semantic_sha256",
        )
        require_sha256(
            self.topology_receipt_semantic_sha256,
            "topology_disposition.topology_receipt_semantic_sha256",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "inference_eligible": self.inference_eligible,
            "topology_receipt_semantic_sha256": (self.topology_receipt_semantic_sha256),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> TopologyDisposition:
        required = {
            "status",
            "reason_code",
            "inference_eligible",
            "topology_receipt_semantic_sha256",
        }
        unknown = set(payload) - required
        if unknown:
            raise ValueError(f"topology_disposition contains unknown field(s): {sorted(unknown)}")
        missing = required - set(payload)
        if missing:
            raise ValueError(f"topology_disposition is missing field(s): {sorted(missing)}")
        return cls(
            status=cast(TopologyStatus, payload["status"]),
            reason_code=cast(str, payload["reason_code"]),
            inference_eligible=cast(bool, payload["inference_eligible"]),
            topology_receipt_semantic_sha256=cast(
                str,
                payload["topology_receipt_semantic_sha256"],
            ),
        )


@dataclass(frozen=True)
class CohortManifestRow:
    """One sample row in a cohort analysis manifest.

    ``sample_id`` is the row's identity in the cohort and is unique across
    it. ``measured_sample_id`` is the image's sample id in the measurement
    run that produced it, given when the cohort identifies the image by
    something more than that: images from different runs may share a name,
    so a cohort drawn from several runs names each by its run and its name.
    When it is absent the two are the same.
    """

    sample_id: str
    package_dir: Path | str | None
    condition: str
    measurement_run_manifest_path: Path | str
    biological_replicate_id: str | None = None
    animal_id: str | None = None
    organoid_id: str | None = None
    patient_line_id: str | None = None
    well_id: str | None = None
    technical_replicate_id: int | None = None
    microscope: str | None = None
    annotator: str | None = None
    batch_id: str | None = None
    cell_line: str | None = None
    differentiation_batch_id: str | None = None
    reference_axis_deg: float | None = None
    acquisition_timestamp_utc: str | None = None
    condition_order: int | None = None
    notes: str | None = None
    measured_sample_id: str | None = None

    def __post_init__(self) -> None:
        require_text(self.sample_id, "sample_id")
        if self.measured_sample_id is not None:
            require_text(self.measured_sample_id, "measured_sample_id")
        package_dir = _require_package_dir(self.package_dir)
        measurement_run_manifest_path = _require_absolute_manifest_path(
            self.measurement_run_manifest_path
        )
        require_text(self.condition, "condition")
        if self.acquisition_timestamp_utc is not None:
            _require_utc_timestamp(
                self.acquisition_timestamp_utc,
                "acquisition_timestamp_utc",
            )
        object.__setattr__(self, "package_dir", package_dir)
        object.__setattr__(
            self,
            "measurement_run_manifest_path",
            measurement_run_manifest_path,
        )
        for field_name in (
            "biological_replicate_id",
            "animal_id",
            "organoid_id",
            "patient_line_id",
            "well_id",
            "microscope",
            "annotator",
            "batch_id",
            "cell_line",
            "differentiation_batch_id",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _validate_provenance_text(value, field_name)
        if self.notes is not None:
            require_text(self.notes, "notes")
        if is_unacceptable_annotator_identity(self.annotator):
            raise ValueError(
                f"annotator must be absent when unknown, not placeholder {self.annotator!r}"
            )
        if self.technical_replicate_id is not None:
            require_int(self.technical_replicate_id, "technical_replicate_id")
            if self.technical_replicate_id <= 0:
                raise ValueError("technical_replicate_id must be > 0")
        if self.condition_order is not None:
            require_int(self.condition_order, "condition_order")
        if self.reference_axis_deg is not None:
            require_real_number(self.reference_axis_deg, "reference_axis_deg")
            axis = float(self.reference_axis_deg)
            require_finite(axis, "reference_axis_deg")
            if not 0.0 <= axis < 180.0:
                raise ValueError("reference_axis_deg must be in [0, 180)")
            object.__setattr__(self, "reference_axis_deg", axis)

    @property
    def producer_sample_id(self) -> str:
        """The sample id the producing measurement run records for this image."""

        return self.sample_id if self.measured_sample_id is None else self.measured_sample_id

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict[str, object]:
        root = None if relative_to is None else Path(relative_to)
        payload: dict[str, object] = {
            "sample_id": self.sample_id,
            "condition": self.condition,
            "measurement_run_manifest_path": _serialize_manifest_path(
                self.measurement_run_manifest_path,
                root,
            ),
            "condition_order": self.condition_order,
            "biological_replicate_id": self.biological_replicate_id,
            "animal_id": self.animal_id,
            "organoid_id": self.organoid_id,
            "patient_line_id": self.patient_line_id,
            "well_id": self.well_id,
            "technical_replicate_id": self.technical_replicate_id,
            "microscope": self.microscope,
            "annotator": self.annotator,
            "batch_id": self.batch_id,
            "cell_line": self.cell_line,
            "differentiation_batch_id": self.differentiation_batch_id,
            "reference_axis_deg": self.reference_axis_deg,
            "acquisition_timestamp_utc": self.acquisition_timestamp_utc,
            "notes": self.notes,
        }
        if self.package_dir is not None:
            payload["package_dir"] = _serialize_manifest_path(self.package_dir, root)
        if self.measured_sample_id is not None:
            payload["measured_sample_id"] = self.measured_sample_id
        return payload


@dataclass(frozen=True)
class CohortManifest:
    """Cohort-level analysis manifest contract."""

    cohort_name: str
    experimental_design: ExperimentalDesign
    analyses_by_family: Mapping[str, AnalysisFamily | Mapping[str, object]]
    samples: tuple[CohortManifestRow, ...]
    hierarchy: ExperimentalHierarchy
    randomization: RandomizationSpecification
    topology_disposition: TopologyDisposition | Mapping[str, object]
    manifest_schema_version: str = COHORT_MANIFEST_SCHEMA_VERSION
    biological_unit_modality: BiologicalUnitModality | None = None
    reference_condition: str | None = None
    ordered_condition: bool = False
    paper_family_id: str | None = None
    pseudoreplication_rationale: str | None = None
    project_lead_approval: ProjectLeadApprovalToken | Mapping[str, object] | None = None
    measurement_profile_fingerprint: str | None = None
    measurement_profile_path: Path | str | None = None
    analysis_recipe: AnalysisRecipe | Mapping[str, object] | None = None
    analysis_recipe_path: Path | str | None = None
    mixed_measurement_profile: bool = False
    profile_partition: Mapping[str, tuple[str, ...] | list[str]] | None = None
    profile_paths: Mapping[str, Path | str] | None = None
    markers: tuple[MarkerLibraryEntry, ...] = ()
    default_channel_bindings: tuple[ChannelLayoutBinding, ...] = ()
    expected_project_lead_email: InitVar[str | None] = None

    def __post_init__(self, expected_project_lead_email: str | None) -> None:
        require_text(self.cohort_name, "cohort_name")
        require_text(self.manifest_schema_version, "manifest_schema_version")
        refuse_unread_cohort_manifest_schema(self.manifest_schema_version)
        require_text(self.experimental_design, "experimental_design")
        if self.experimental_design not in EXPERIMENTAL_DESIGNS:
            raise ValueError(
                "experimental_design must be one of "
                f"{EXPERIMENTAL_DESIGNS}, got {self.experimental_design!r}"
            )
        if not isinstance(self.ordered_condition, bool):
            raise TypeError(
                f"ordered_condition must be a bool, got {type(self.ordered_condition).__name__}"
            )
        if not isinstance(self.mixed_measurement_profile, bool):
            raise TypeError(
                "mixed_measurement_profile must be a bool, got "
                f"{type(self.mixed_measurement_profile).__name__}"
            )
        if self.measurement_profile_fingerprint is not None:
            require_sha256(
                self.measurement_profile_fingerprint,
                "measurement_profile_fingerprint",
            )
        profile_partition = _normalize_profile_partition(self.profile_partition)
        object.__setattr__(self, "profile_partition", profile_partition)
        measurement_profile_path = _normalize_optional_path(
            self.measurement_profile_path,
            "measurement_profile_path",
        )
        object.__setattr__(self, "measurement_profile_path", measurement_profile_path)
        analysis_recipe = _normalize_analysis_recipe(self.analysis_recipe)
        object.__setattr__(self, "analysis_recipe", analysis_recipe)
        analysis_recipe_path = _normalize_optional_path(
            self.analysis_recipe_path,
            "analysis_recipe_path",
        )
        object.__setattr__(self, "analysis_recipe_path", analysis_recipe_path)
        profile_paths = _normalize_profile_paths(self.profile_paths)
        object.__setattr__(self, "profile_paths", profile_paths)
        if self.pseudoreplication_rationale is not None:
            raise ValueError(
                "pseudoreplication_rationale free text is not accepted; use the "
                "constrained biological_unit_modality field"
            )
        project_lead_approval = _normalize_project_lead_approval(self.project_lead_approval)
        object.__setattr__(self, "project_lead_approval", project_lead_approval)
        normalized_families = _normalize_analysis_families(self.analyses_by_family)
        object.__setattr__(self, "analyses_by_family", normalized_families)
        require_recipe_for_confirmatory_families(
            normalized_families,
            has_analysis_recipe=analysis_recipe is not None,
        )
        if analysis_recipe is not None:
            declared_properties = {
                property_id
                for family in normalized_families.values()
                for property_id in family.properties
            }
            recipe_properties = {
                binding.property_id for binding in analysis_recipe.endpoint_bindings
            }
            uncovered_properties = sorted(declared_properties - recipe_properties)
            if uncovered_properties:
                raise ValueError(
                    "analysis recipe does not cover manifest analysis properties: "
                    f"{uncovered_properties}"
                )
        samples = tuple(self.samples)
        if not samples:
            raise ValueError("samples must be non-empty")
        _require_unique_sample_ids(samples)
        object.__setattr__(self, "samples", samples)
        if not isinstance(self.hierarchy, ExperimentalHierarchy):
            raise TypeError("hierarchy must be an ExperimentalHierarchy")
        if not isinstance(self.randomization, RandomizationSpecification):
            raise TypeError("randomization must be a RandomizationSpecification")
        topology_disposition = _normalize_topology_disposition(self.topology_disposition)
        object.__setattr__(self, "topology_disposition", topology_disposition)
        validate_experimental_structure(
            hierarchy=self.hierarchy,
            randomization=self.randomization,
            samples=samples,
            allow_cross_condition_randomized_identities=(
                not topology_disposition.inference_eligible
            ),
        )
        if self.ordered_condition:
            _validate_condition_order(samples)
        _validate_profile_partition(
            samples,
            mixed_measurement_profile=self.mixed_measurement_profile,
            measurement_profile_fingerprint=self.measurement_profile_fingerprint,
            measurement_profile_path=measurement_profile_path,
            profile_partition=profile_partition,
            profile_paths=profile_paths,
        )
        present_text_or_none(self.reference_condition, "reference_condition")
        present_text_or_none(self.paper_family_id, "paper_family_id")
        _validate_optional_biological_unit_modality(
            self.biological_unit_modality,
            approval=project_lead_approval,
            cohort_name=self.cohort_name,
            expected_project_lead_email=expected_project_lead_email,
        )
        if self.experimental_design == "nested_biological_replicates":
            for row in samples:
                if row.biological_replicate_id is None:
                    raise ValueError(
                        "nested_biological_replicates requires "
                        "biological_replicate_id on every sample"
                    )
        else:
            if self.biological_unit_modality is None:
                if self.experimental_design != "independent_images":
                    raise ValueError(
                        "biological_unit_modality is required when experimental_design "
                        "is not nested_biological_replicates or independent_images"
                    )
            elif self.biological_unit_modality != "other":
                _validate_structural_evidence(samples, self.biological_unit_modality)
        if self.reference_condition is not None and self.reference_condition not in {
            row.condition for row in samples
        }:
            raise ValueError("reference_condition must match at least one sample condition")
        if (
            any(family.requires_reference_condition for family in normalized_families.values())
            and self.reference_condition is None
        ):
            raise ValueError("reference_condition is required by at least one analysis family")
        normalized_markers = _normalize_cohort_markers(self.markers)
        object.__setattr__(self, "markers", normalized_markers)
        normalized_bindings = _normalize_default_channel_bindings(self.default_channel_bindings)
        object.__setattr__(self, "default_channel_bindings", normalized_bindings)

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict[str, object]:
        return {
            "cohort_name": self.cohort_name,
            "manifest_schema_version": self.manifest_schema_version,
            "experimental_design": self.experimental_design,
            "hierarchy": [level.to_dict() for level in self.hierarchy.levels],
            "randomization": self.randomization.to_dict(),
            "topology_disposition": self.topology_disposition.to_dict(),
            "biological_unit_modality": self.biological_unit_modality,
            "reference_condition": self.reference_condition,
            "ordered_condition": self.ordered_condition,
            "paper_family_id": self.paper_family_id,
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "measurement_profile_path": _serialize_optional_manifest_path(
                self.measurement_profile_path,
                relative_to,
            ),
            "analysis_recipe": (
                None if self.analysis_recipe is None else self.analysis_recipe.to_dict()
            ),
            "analysis_recipe_path": _serialize_optional_manifest_path(
                self.analysis_recipe_path,
                relative_to,
            ),
            "mixed_measurement_profile": self.mixed_measurement_profile,
            "profile_partition": (
                None
                if self.profile_partition is None
                else {
                    profile: list(sample_ids)
                    for profile, sample_ids in self.profile_partition.items()
                }
            ),
            "profile_paths": (
                None
                if self.profile_paths is None
                else {
                    profile: _serialize_manifest_path(
                        path,
                        None if relative_to is None else Path(relative_to),
                    )
                    for profile, path in self.profile_paths.items()
                }
            ),
            "analyses_by_family": {
                family_id: family.to_dict() for family_id, family in self.analyses_by_family.items()
            },
            "samples": [row.to_dict(relative_to=relative_to) for row in self.samples],
            "markers": [entry.to_dict() for entry in self.markers],
            "default_channel_bindings": [
                {
                    "signature": binding.signature,
                    "bindings": {
                        int(index): marker_id for index, marker_id in binding.bindings.items()
                    },
                }
                for binding in self.default_channel_bindings
            ],
        }

    def fingerprint(self) -> str:
        """Hash the manifest as held in memory, with paths as stored on the object.

        The manifest is read and written only through
        ``ciliascope.analysis.manifest_run.cohort_manifest``, which validates the schema and
        the project-lead approval, so it has no ``read_yaml`` of its own.
        """
        return fingerprint_payload(self.to_dict())


def _normalize_topology_disposition(
    value: TopologyDisposition | Mapping[str, object],
) -> TopologyDisposition:
    if isinstance(value, TopologyDisposition):
        return value
    if isinstance(value, Mapping):
        return TopologyDisposition.from_dict(value)
    raise TypeError(
        f"topology_disposition must be a TopologyDisposition or mapping, got {type(value).__name__}"
    )


def _normalize_analysis_recipe(
    value: AnalysisRecipe | Mapping[str, object] | None,
) -> AnalysisRecipe | None:
    if value is None:
        return None
    if isinstance(value, AnalysisRecipe):
        return value
    if isinstance(value, Mapping):
        return AnalysisRecipe.from_dict(value)
    raise TypeError("analysis_recipe must be an AnalysisRecipe, mapping, or None")


def _normalize_cohort_markers(
    markers: object,
) -> tuple[MarkerLibraryEntry, ...]:
    if markers is None:
        return ()
    if not isinstance(markers, (list, tuple)):
        raise TypeError(
            f"markers must be a list or tuple of MarkerLibraryEntry, got {type(markers).__name__}"
        )
    normalized: list[MarkerLibraryEntry] = []
    seen: set[str] = set()
    for index, entry in enumerate(markers):
        if not isinstance(entry, MarkerLibraryEntry):
            raise TypeError(
                f"markers[{index}] must be a MarkerLibraryEntry, got {type(entry).__name__}"
            )
        if entry.marker_id in seen:
            raise ValueError(f"markers contains duplicate marker_id {entry.marker_id!r}")
        seen.add(entry.marker_id)
        normalized.append(entry)
    return tuple(normalized)


def _normalize_default_channel_bindings(
    bindings: object,
) -> tuple[ChannelLayoutBinding, ...]:
    if bindings is None:
        return ()
    if not isinstance(bindings, (list, tuple)):
        raise TypeError(
            "default_channel_bindings must be a list or tuple of "
            f"ChannelLayoutBinding, got {type(bindings).__name__}"
        )
    normalized: list[ChannelLayoutBinding] = []
    seen: set[str] = set()
    for index, binding in enumerate(bindings):
        if not isinstance(binding, ChannelLayoutBinding):
            raise TypeError(
                f"default_channel_bindings[{index}] must be a "
                f"ChannelLayoutBinding, got {type(binding).__name__}"
            )
        if binding.signature in seen:
            raise ValueError(
                f"default_channel_bindings contains duplicate signature {binding.signature!r}"
            )
        seen.add(binding.signature)
        normalized.append(binding)
    return tuple(normalized)


def _normalize_profile_partition(
    profile_partition: Mapping[str, tuple[str, ...] | list[str]] | None,
) -> dict[str, tuple[str, ...]] | None:
    if profile_partition is None:
        return None
    if not isinstance(profile_partition, Mapping):
        raise TypeError("profile_partition must be a mapping")
    normalized: dict[str, tuple[str, ...]] = {}
    for profile_fingerprint, sample_ids in profile_partition.items():
        require_text(profile_fingerprint, "profile_partition profile fingerprint")
        require_sha256(profile_fingerprint, "profile_partition profile fingerprint")
        if not isinstance(sample_ids, (list, tuple)):
            raise TypeError("profile_partition sample ids must be a list or tuple")
        sample_ids_tuple = tuple(sample_ids)
        if not sample_ids_tuple:
            raise ValueError("profile_partition sample ids must be non-empty")
        for index, sample_id in enumerate(sample_ids_tuple):
            require_text(sample_id, f"profile_partition[{profile_fingerprint}][{index}]")
        normalized[profile_fingerprint] = sample_ids_tuple
    return normalized


def _validate_profile_partition(
    samples: tuple[CohortManifestRow, ...],
    *,
    mixed_measurement_profile: bool,
    measurement_profile_fingerprint: str | None,
    measurement_profile_path: Path | None,
    profile_partition: Mapping[str, tuple[str, ...]] | None,
    profile_paths: Mapping[str, Path] | None,
) -> None:
    if not mixed_measurement_profile:
        if profile_partition is not None:
            raise ValueError("profile_partition requires mixed_measurement_profile=True")
        if profile_paths is not None:
            raise ValueError("profile_paths requires mixed_measurement_profile=True")
        return
    if measurement_profile_fingerprint is not None:
        raise ValueError(
            "measurement_profile_fingerprint must be absent when mixed_measurement_profile=True"
        )
    if measurement_profile_path is not None:
        raise ValueError(
            "measurement_profile_path must be absent when mixed_measurement_profile=True"
        )
    if profile_partition is None:
        raise ValueError("mixed_measurement_profile=True requires profile_partition")
    if profile_paths is None:
        raise ValueError("mixed_measurement_profile=True requires profile_paths")
    if set(profile_paths) != set(profile_partition):
        raise ValueError("profile_paths must match profile_partition keys")
    expected_sample_ids = {row.sample_id for row in samples}
    observed_sample_ids: set[str] = set()
    for sample_ids in profile_partition.values():
        for sample_id in sample_ids:
            if sample_id in observed_sample_ids:
                raise ValueError("profile_partition sample ids must be unique")
            observed_sample_ids.add(sample_id)
    if observed_sample_ids != expected_sample_ids:
        raise ValueError("profile_partition must cover manifest sample_id values")


def _normalize_optional_path(value: Path | str | None, field_name: str) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str):
        require_text(value, field_name)
        return Path(value)
    if isinstance(value, Path):
        return value
    raise TypeError(f"{field_name} must be a path string, got {type(value).__name__}")


def _normalize_profile_paths(
    profile_paths: Mapping[str, Path | str] | None,
) -> dict[str, Path] | None:
    if profile_paths is None:
        return None
    if not isinstance(profile_paths, Mapping):
        raise TypeError("profile_paths must be a mapping")
    normalized: dict[str, Path] = {}
    for profile_fingerprint, path in profile_paths.items():
        require_text(profile_fingerprint, "profile_paths profile fingerprint")
        require_sha256(profile_fingerprint, "profile_paths profile fingerprint")
        if path is None:
            raise TypeError("profile_paths values must be path strings")
        normalized[profile_fingerprint] = _normalize_optional_path(
            path,
            f"profile_paths[{profile_fingerprint}]",
        )
    return normalized


def _require_unique_sample_ids(samples: tuple[CohortManifestRow, ...]) -> None:
    seen: set[str] = set()
    for row in samples:
        if row.sample_id in seen:
            raise ValueError(f"duplicate sample_id {row.sample_id!r}")
        seen.add(row.sample_id)


def _validate_condition_order(samples: tuple[CohortManifestRow, ...]) -> None:
    order_by_condition: dict[str, int] = {}
    condition_by_order: dict[int, str] = {}
    for row in samples:
        if row.condition_order is None:
            raise ValueError("ordered_condition=True requires condition_order on every sample")
        existing_order = order_by_condition.get(row.condition)
        if existing_order is not None and existing_order != row.condition_order:
            raise ValueError("ordered_condition=True requires one condition_order per condition")
        existing_condition = condition_by_order.get(row.condition_order)
        if existing_condition is not None and existing_condition != row.condition:
            raise ValueError("ordered_condition=True requires unique condition_order values")
        order_by_condition[row.condition] = row.condition_order
        condition_by_order[row.condition_order] = row.condition


def _validate_optional_biological_unit_modality(
    value: str | None,
    *,
    approval: ProjectLeadApprovalToken | None,
    cohort_name: str,
    expected_project_lead_email: str | None,
) -> None:
    if value is None:
        return
    require_text(value, "biological_unit_modality")
    if value not in BIOLOGICAL_UNIT_MODALITIES:
        raise ValueError(
            f"biological_unit_modality must be one of {BIOLOGICAL_UNIT_MODALITIES}, got {value!r}"
        )
    if value == "other":
        _validate_other_modality_approval(
            approval,
            cohort_name=cohort_name,
            expected_project_lead_email=expected_project_lead_email,
        )


def _require_package_dir(value: Path | str | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str):
        require_text(value, "package_dir")
        path = Path(value)
    elif isinstance(value, Path):
        path = value
    else:
        raise TypeError(f"package_dir must be a path string, got {type(value).__name__}")
    if path == Path("."):
        raise ValueError("package_dir must name a sample package directory, not '.'")
    return path


def _serialize_manifest_path(path: Path, root: Path | None) -> str:
    if root is None:
        return stringify_path(path)
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return stringify_path(path)


def _serialize_optional_manifest_path(
    path: Path | None,
    root: str | Path | None,
) -> str | None:
    if path is None:
        return None
    return _serialize_manifest_path(path, None if root is None else Path(root))


def _require_absolute_manifest_path(value: Path | str) -> Path:
    if isinstance(value, str):
        require_text(value, "measurement_run_manifest_path")
        path = Path(value)
    elif isinstance(value, Path):
        path = value
    else:
        raise TypeError(
            f"measurement_run_manifest_path must be a path string, got {type(value).__name__}"
        )
    if not path.is_absolute():
        raise ValueError("measurement_run_manifest_path must be an absolute path")
    return path.resolve(strict=False)


def _validate_structural_evidence(
    samples: tuple[CohortManifestRow, ...],
    biological_unit_modality: str,
) -> None:
    field_by_modality = {
        "separate_animals": "animal_id",
        "separate_organoids": "organoid_id",
        "separate_patient_lines": "patient_line_id",
        "separate_differentiations": "differentiation_batch_id",
        "independent_wells": "well_id",
    }
    field_name = field_by_modality[biological_unit_modality]
    seen: set[tuple[str, ...]] = set()
    for row in samples:
        value = getattr(row, field_name)
        if value is None:
            raise ValueError(f"{biological_unit_modality} requires {field_name} on every sample")
        if biological_unit_modality == "separate_patient_lines":
            key = (row.condition, value)
        else:
            key = (value,)
        if key in seen:
            raise ValueError(f"{biological_unit_modality} requires non-duplicate {field_name}")
        seen.add(key)
