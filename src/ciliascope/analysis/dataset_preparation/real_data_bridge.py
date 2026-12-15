"""Headless bridge from annotated dataset manifests to cohort analysis inputs.

A dataset manifest lists sample packages; a cohort manifest needs, for each
sample, measured tables and the grouping a statistical analysis depends on
(condition, biological replicate, hierarchy, randomization). The bridge
carries that grouping in a cohort sidecar, a YAML file of schema
``ciliascope-analysis-bridge-v3`` holding the study design, measurement
profile, analysis families, topology disposition and per-sample metadata.
Exploratory analyses can omit both the recipe and the validation contract.
A draft sidecar leaves the four study-design fields null and lists them
under ``review_required``. From a reviewed sidecar the bridge measures
copies of the packages, never the received originals, in a resumable
transaction (:mod:`ciliascope.analysis.dataset_preparation.preparation_transaction`)
and publishes a measured dataset and a loadable cohort manifest together. It
also assembles cohorts from package-free measurement results.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

import ciliascope
from ciliascope.analysis.cohort_loader import CohortLoader
from ciliascope.analysis.manifest_run.cohort_manifest import (
    load_cohort_manifest,
    validate_cohort_measurement_run_manifests,
    write_cohort_manifest,
)
from ciliascope.analysis.dataset_preparation.preparation_transaction import (
    PreparationCancellationToken,
    PreparationCancelledError,
    PreparationOwnerLock,
    discard_incomplete_preparation,
    preparation_tool_source_fingerprint,
    prepare_next_sample,
    publish_prepared_cohort,
    resume_preparation,
    start_preparation,
)
from ciliascope.analysis.recipe_catalog import (
    register_analysis_recipe,
    resolve_analysis_recipe,
)
from ciliascope.analysis.dataset_preparation.sample_id_metadata import (
    parse_operator_prefixed_sample_id as _parse_operator_prefixed_sample_id,
)
from ciliascope.analysis.study_design import StudyDesignRequest
from ciliascope.contracts.serde import (
    fingerprint_payload,
    stringify_path,
)
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.validators import (
    optional_bool,
    optional_positive_int,
    optional_text,
    present_text_or_none,
    require_string_keyed_mapping,
    require_text,
)
from ciliascope.contracts.analysis_endpoints import EndpointCapabilityRequest
from ciliascope.contracts.analysis_families import (
    AnalysisFamily,
    require_recipe_for_confirmatory_families,
)
from ciliascope.contracts.analysis_recipe import AnalysisRecipe
from ciliascope.contracts.cohort_manifest import (
    BIOLOGICAL_UNIT_MODALITIES,
    EXPERIMENTAL_DESIGNS,
    CohortManifest,
    CohortManifestRow,
    TopologyDisposition,
)
from ciliascope.contracts.experimental_hierarchy import (
    ExperimentalHierarchy,
    ExperimentalHierarchyLevel,
    RandomizationSpecification,
    validate_randomization,
)
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.contracts.measurement_run import MeasurementRunManifest
from ciliascope.contracts.preparation_run import (
    PreparationRunManifest,
    PreparationRunSpec,
    PreparationSourceSample,
    opaque_sample_id_for,
    reviewed_sidecar_scientific_fingerprint,
)
from ciliascope.contracts.sample_catalog import (
    NAMED_BY_IMAGE_KEY,
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.contracts.training_datasets import SampleMetadataEntry
from ciliascope.contracts.validation_identity import (
    canonical_validation_contract_sha256,
    validate_analysis_real_data_validation_contract,
)
from ciliascope.io.workspace.copy_integrity import require_tree_copy_integrity
from ciliascope.runtime.child_env import with_child_source_roots
from ciliascope.io.package.image_key import image_key_of
from ciliascope.io.package.reader import (
    current_payload_fingerprint,
    load_sample_package,
    load_sample_payload,
)
from ciliascope.measurement.output_files import (
    MEASUREMENT_OUTPUT_FILENAMES,
    measurement_output_files_exist,
)
from ciliascope.measurement.profile_rows import measurement_columns_for_profile
from ciliascope.measurement.run_manifest import MEASUREMENT_RUN_MANIFEST_FILENAME

# Format tag of the cohort sidecar; frozen. A sidecar with any other tag is
# refused when read.
BRIDGE_SIDECAR_SCHEMA = "ciliascope-analysis-bridge-v3"
_REVIEW_REQUIRED_DESIGN_FIELDS = (
    "experimental_design",
    "biological_unit_modality",
    "hierarchy",
    "randomization",
)
DEFAULT_MEASUREMENT_TIMEOUT_SECONDS = 300.0
_BASELINE_AVAILABILITY_REQUESTS = (
    EndpointCapabilityRequest(endpoint_id="length_um"),
    EndpointCapabilityRequest(
        endpoint_id="percent_ciliated",
        ciliation_edge_policy="include_edge_touching_nuclei",
    ),
    EndpointCapabilityRequest(
        endpoint_id="percent_ciliated",
        ciliation_edge_policy="exclude_edge_touching_nuclei",
    ),
)

_TOP_LEVEL_SIDECAR_FIELDS = frozenset(
    {
        "schema",
        "review_required",
        "cohort_name",
        "experimental_design",
        "biological_unit_modality",
        "reference_condition",
        "ordered_condition",
        "measurement_profile_path",
        "analysis_recipe_path",
        "analysis_recipe",
        "analysis_recipe_fingerprint",
        "validation_contract_path",
        "validation_contract_sha256",
        "analysis_families",
        "topology_disposition",
        "hierarchy",
        "randomization",
        "samples",
    }
)
_ANALYSIS_FAMILY_FIELDS = frozenset(
    {
        "family_id",
        "properties",
        "analysis_intent",
        "analysis_shape",
        "mtc_method",
        "requires_reference_condition",
    }
)
_SIDECAR_SAMPLE_FIELDS = frozenset(
    {
        "condition",
        "condition_order",
        "biological_replicate_id",
        "animal_id",
        "organoid_id",
        "patient_line_id",
        "well_id",
        "technical_replicate_id",
        "microscope",
        "annotator",
        "batch_id",
        "cell_line",
        "differentiation_batch_id",
        "reference_axis_deg",
        "acquisition_date",
        "acquisition_date_source",
        "acquisition_date_source_recipe_id",
        "acquisition_timestamp_utc",
        "notes",
    }
)


@dataclass(frozen=True)
class AnalysisPackageReadiness:
    """Report grouping, provenance and availability of length and percent ciliated with
    and without edge nuclei. For package-free results both source paths point to the
    measurement manifest. Scans leave the acquisition time unset.
    """

    sample_id: str
    package_dir: Path | None
    sample_manifest_path: Path
    payload_path: Path
    sample_manifest_present: bool
    payload_present: bool
    per_cilium_csv_present: bool
    per_field_summary_csv_present: bool
    measurement_evidence_verified: bool = False
    measurement_readiness_detail: str | None = None
    measurement_availability: tuple[tuple[str, str], ...] = ()
    condition: str | None = None
    biological_replicate_id: str | None = None
    animal_id: str | None = None
    organoid_id: str | None = None
    patient_line_id: str | None = None
    well_id: str | None = None
    differentiation_batch_id: str | None = None
    technical_replicate_id: int | None = None
    batch_id: str | None = None
    cell_line: str | None = None
    microscope: str | None = None
    annotator: str | None = None
    acquisition_date: str | None = None
    acquisition_date_source: str | None = None
    acquisition_date_source_recipe_id: str | None = None
    acquisition_timestamp_utc: str | None = None


@dataclass(frozen=True)
class AnalysisDatasetReadiness:
    """Readiness of every selected sample, with id lists derived from it.

    Attributes
    ----------
    dataset_path : Path
        The first dataset manifest, or the first searched root for
        package-free results.
    dataset_id : str
        The dataset ids joined with ``+``, or ``measurement-results``.
    samples : tuple[AnalysisPackageReadiness, ...]
        One entry per selected sample, in dataset order.
    """

    dataset_path: Path
    dataset_id: str
    samples: tuple[AnalysisPackageReadiness, ...]

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def sample_manifest_missing_sample_ids(self) -> tuple[str, ...]:
        return tuple(
            sample.sample_id for sample in self.samples if not sample.sample_manifest_present
        )

    @property
    def payload_missing_sample_ids(self) -> tuple[str, ...]:
        return tuple(sample.sample_id for sample in self.samples if not sample.payload_present)

    @property
    def measurement_evidence_verified_sample_ids(self) -> tuple[str, ...]:
        return tuple(
            sample.sample_id for sample in self.samples if sample.measurement_evidence_verified
        )

    @property
    def measurement_evidence_invalid_sample_ids(self) -> tuple[str, ...]:
        return tuple(
            sample.sample_id for sample in self.samples if not sample.measurement_evidence_verified
        )


@dataclass(frozen=True)
class MeasurementRunProgress:
    """Progress of one sample's measurement during cohort preparation.

    Attributes
    ----------
    phase : str
        ``started`` or ``finished``.
    sample_id : str
        The sample's opaque id within the preparation run.
    index, total : int
        One-based position of the sample and number of samples.
    package_dir : Path
        The attempt directory being measured.
    """

    phase: str
    sample_id: str
    index: int
    total: int
    package_dir: Path


@dataclass(frozen=True)
class PreparedCohortBridgeResult:
    """Files and counts of a published cohort preparation.

    Attributes
    ----------
    measured_dataset_manifest_path : Path
        ``<measured_root>/dataset.yaml``.
    cohort_manifest_path : Path
        The published cohort manifest.
    sidecar_path : Path
        ``<measured_root>/cohort-sidecar.yaml``, the published copy of the
        reviewed sidecar.
    sample_count : int
        Rows of the cohort manifest.
    measurement_evidence_verified_sample_ids : tuple[str, ...]
        Samples of the measured dataset whose evidence verified.
    acquisition_timestamp_utc_present_count : int
        Cohort rows that carry an acquisition timestamp.
    """

    measured_dataset_manifest_path: Path
    cohort_manifest_path: Path
    sidecar_path: Path
    sample_count: int
    measurement_evidence_verified_sample_ids: tuple[str, ...]
    acquisition_timestamp_utc_present_count: int


@dataclass(frozen=True)
class CohortSidecarSampleReview:
    """Reviewed metadata of one sample for the cohort sidecar.

    Attributes
    ----------
    sample_id : str
        Sample identifier shared with the measurement run.
    condition : str
        Group to which the sample belongs.
    biological_replicate_id, animal_id, organoid_id, patient_line_id : str | None
        Biological units identified by the study design.
    well_id, differentiation_batch_id : str | None
        Well and differentiation batch containing the sample.
    technical_replicate_id : int | None
        Positive technical replicate number, when supplied.
    batch_id, microscope, cell_line, annotator : str | None
        Batch, instrument, cell line and annotation provenance.
    acquisition_date, acquisition_date_source : str | None
        Date of acquisition and how it was established.
    acquisition_date_source_recipe_id : str | None
        Identifier of the rule used to derive the acquisition date.
    acquisition_timestamp_utc : str | None
        :func:`write_reviewed_cohort_sidecar` writes null in this field
        regardless of the supplied value.
    notes : str | None
        Additional sample metadata.
    """

    sample_id: str
    condition: str
    biological_replicate_id: str | None = None
    animal_id: str | None = None
    organoid_id: str | None = None
    patient_line_id: str | None = None
    well_id: str | None = None
    differentiation_batch_id: str | None = None
    technical_replicate_id: int | None = None
    batch_id: str | None = None
    microscope: str | None = None
    cell_line: str | None = None
    annotator: str | None = None
    acquisition_date: str | None = None
    acquisition_date_source: str | None = None
    acquisition_date_source_recipe_id: str | None = None
    acquisition_timestamp_utc: str | None = None
    notes: str | None = None


def scan_dataset_for_analysis(
    dataset_path: str | Path | Sequence[str | Path],
    *,
    sidecar_path: str | Path | None = None,
    sample_ids: Sequence[str] | None = None,
) -> AnalysisDatasetReadiness:
    """Report whether each dataset package has measurement output a cohort can load.

    Parameters
    ----------
    dataset_path : str | Path | Sequence[str | Path]
        One or more dataset manifests; a sample id may appear in only one.
    sidecar_path : str | Path | None, optional
        Cohort sidecar whose per-sample values take precedence; a field the
        sidecar sample does not name uses the dataset entry first, then the sample id
        (:func:`~ciliascope.analysis.dataset_preparation.sample_id_metadata.parse_operator_prefixed_sample_id`),
        and the package's acquisition date.
    sample_ids : Sequence[str] | None, optional
        Samples to report; ``None`` reports all.

    Returns
    -------
    AnalysisDatasetReadiness
        One entry per selected sample. Nothing is written.

    Raises
    ------
    ValueError
        If a sample id repeats across manifests, a requested id is absent, or
        the sidecar is malformed (see :func:`build_cohort_manifest_from_dataset`).
    """

    dataset_paths, manifests = _load_dataset_manifests(dataset_path)
    requested_ids = None if sample_ids is None else set(sample_ids)
    sidecar_samples = _read_sidecar_samples(sidecar_path) if sidecar_path else {}
    samples: list[AnalysisPackageReadiness] = []
    for entry in _selected_entries(manifests, sample_ids=requested_ids):
        defaults = _draft_sample_metadata(entry)
        sidecar_sample = sidecar_samples.get(entry.sample_id, {})
        evidence_verified, readiness_detail, availability = _inspect_package_availability(
            entry.sample_id,
            entry.package_dir / MEASUREMENT_RUN_MANIFEST_FILENAME,
            entry.package_dir,
        )
        samples.append(
            AnalysisPackageReadiness(
                sample_id=entry.sample_id,
                package_dir=entry.package_dir,
                sample_manifest_path=entry.manifest_path,
                payload_path=entry.payload_path,
                sample_manifest_present=entry.manifest_path.exists(),
                payload_present=entry.payload_path.exists(),
                per_cilium_csv_present=(entry.package_dir / "per_cilium.csv").exists(),
                per_field_summary_csv_present=(
                    entry.package_dir / "per_field_summary.csv"
                ).exists(),
                measurement_evidence_verified=evidence_verified,
                measurement_readiness_detail=readiness_detail,
                measurement_availability=availability,
                condition=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "condition",
                ),
                biological_replicate_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "biological_replicate_id",
                ),
                animal_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "animal_id",
                ),
                organoid_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "organoid_id",
                ),
                patient_line_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "patient_line_id",
                ),
                well_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "well_id",
                ),
                differentiation_batch_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "differentiation_batch_id",
                ),
                technical_replicate_id=_sidecar_or_default_int(
                    sidecar_sample,
                    defaults,
                    "technical_replicate_id",
                ),
                batch_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "batch_id",
                ),
                cell_line=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "cell_line",
                ),
                microscope=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "microscope",
                ),
                annotator=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "annotator",
                ),
                acquisition_date=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "acquisition_date",
                ),
                acquisition_date_source=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "acquisition_date_source",
                ),
                acquisition_date_source_recipe_id=_sidecar_or_default_text(
                    sidecar_sample,
                    defaults,
                    "acquisition_date_source_recipe_id",
                ),
                acquisition_timestamp_utc=None,
            )
        )
    return AnalysisDatasetReadiness(
        dataset_path=dataset_paths[0],
        dataset_id="+".join(manifest.dataset_id for manifest in manifests),
        samples=tuple(samples),
    )


def _inspect_package_availability(
    sample_id: str,
    run_manifest_path: Path,
    package_dir: Path | None,
) -> tuple[bool, str, tuple[tuple[str, str], ...]]:
    try:
        producer = MeasurementRunManifest.read_yaml(run_manifest_path)
        if producer.measurement_profile_fingerprint is None:
            raise ValueError("measurement run has no measurement profile fingerprint")
        scan_manifest = CohortManifest(
            cohort_name=f"availability-scan-{sample_id}",
            experimental_design="independent_images",
            hierarchy=ExperimentalHierarchy(
                levels=(ExperimentalHierarchyLevel("fov", "sample_id"),)
            ),
            randomization=RandomizationSpecification("fov"),
            topology_disposition=TopologyDisposition(
                status="verified_independent",
                reason_code="single_package_availability_scan",
                inference_eligible=True,
                topology_receipt_semantic_sha256=fingerprint_payload(
                    {
                        "sample_id": sample_id,
                        "measurement_profile_fingerprint": (
                            producer.measurement_profile_fingerprint
                        ),
                    }
                ),
            ),
            measurement_profile_fingerprint=producer.measurement_profile_fingerprint,
            analyses_by_family={
                "scan": AnalysisFamily(
                    properties=("length_um", "percent_ciliated"),
                    analysis_intent="exploratory",
                    analysis_shape="scalar_family",
                    mtc_method="holm",
                )
            },
            samples=(
                CohortManifestRow(
                    sample_id=sample_id,
                    package_dir=package_dir,
                    measurement_run_manifest_path=run_manifest_path,
                    condition="availability-scan",
                ),
            ),
        )
        snapshot = CohortLoader().inspect_availability(
            scan_manifest,
            _BASELINE_AVAILABILITY_REQUESTS,
        )
        availability = tuple(
            (
                _availability_request_label(request),
                snapshot.entries_for(request)[0].status,
            )
            for request in _BASELINE_AVAILABILITY_REQUESTS
        )
    except (
        FileNotFoundError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        return False, f"typed measurement evidence is invalid: {exc}", ()
    status_text = ", ".join(f"{name}={status}" for name, status in availability)
    return True, f"typed measurement evidence verified ({status_text})", availability


def _availability_request_label(request: EndpointCapabilityRequest) -> str:
    if request.ciliation_edge_policy is None:
        return request.endpoint_id
    return f"{request.endpoint_id}:{request.ciliation_edge_policy}"


def scan_measurement_results_for_analysis(
    root: str | Path | Sequence[str | Path],
    *,
    sample_ids: Sequence[str] | None = None,
) -> AnalysisDatasetReadiness:
    """Report the package-free measurement results found under one or more trees.

    A package-free measurement result is a directory holding a measurement
    run manifest (``measurement_run.yaml``) beside its tables, with no sample
    package.

    Parameters
    ----------
    root : str | Path | Sequence[str | Path]
        Directories searched recursively for run manifests, in sorted order.
    sample_ids : Sequence[str] | None, optional
        Samples to report; ``None`` reports every sample a run manifest
        names.

    Returns
    -------
    AnalysisDatasetReadiness
        One entry per sample named by each run manifest, with
        ``package_dir=None`` and the run manifest's ``annotator``. A sample
        named by two results appears twice. Nothing is written.

    Notes
    -----
    Eligibility uses the same evidence check as
    :func:`scan_dataset_for_analysis`, without a package directory: the
    completeness of the run manifest and its tables stands in for checking a
    package's identity. A run manifest that cannot be read raises.
    """

    roots = (
        [Path(root)]
        if isinstance(root, (str, Path))
        else [Path(base) for base in root]
    )
    requested = None if sample_ids is None else set(sample_ids)
    samples: list[AnalysisPackageReadiness] = []
    for base in roots:
        for run_path in sorted(base.rglob(MEASUREMENT_RUN_MANIFEST_FILENAME)):
            producer = MeasurementRunManifest.read_yaml(run_path)
            tables_dir = run_path.parent
            for producer_sample in producer.samples:
                sample_id = producer_sample.sample_id
                if requested is not None and sample_id not in requested:
                    continue
                verified, detail, availability = _inspect_package_availability(
                    sample_id, run_path, None
                )
                samples.append(
                    AnalysisPackageReadiness(
                        sample_id=sample_id,
                        package_dir=None,
                        sample_manifest_path=run_path,
                        payload_path=run_path,
                        sample_manifest_present=run_path.exists(),
                        payload_present=run_path.exists(),
                        per_cilium_csv_present=(tables_dir / "per_cilium.csv").exists(),
                        per_field_summary_csv_present=(
                            tables_dir / "per_field_summary.csv"
                        ).exists(),
                        measurement_evidence_verified=verified,
                        measurement_readiness_detail=detail,
                        measurement_availability=availability,
                        annotator=producer_sample.annotator,
                    )
                )
    return AnalysisDatasetReadiness(
        dataset_path=roots[0],
        dataset_id="measurement-results",
        samples=tuple(samples),
    )


def write_cohort_sidecar_draft(
    dataset_path: str | Path | Sequence[str | Path],
    output_path: str | Path,
    *,
    cohort_name: str,
    measurement_profile_path: str | Path,
    analysis_families_path: str | Path,
    analysis_recipe_path: str | Path | None = None,
    validation_contract_path: str | Path | None = None,
    topology_disposition_path: str | Path,
    sample_ids: Sequence[str] | None = None,
) -> Path:
    """Write a draft outside the source trees, replacing any existing output. Review the
    inferred sample metadata and supply the design, biological unit, hierarchy and
    randomization before analysis. Confirmatory families require a matching recipe.
    """

    _dataset_paths, manifests = _load_dataset_manifests(dataset_path)
    validate_bridge_output_path(dataset_path, output_path, output_kind="sidecar path")
    requested_ids = None if sample_ids is None else set(sample_ids)
    samples = {
        entry.sample_id: _draft_sample_metadata(entry)
        for entry in _selected_entries(manifests, sample_ids=requested_ids)
    }
    analysis_payload = _sidecar_analysis_payload(
        _analysis_families_from_sidecar(read_yaml(analysis_families_path)),
        analysis_recipe_path=analysis_recipe_path,
        validation_contract_path=validation_contract_path,
        draft_profile=MeasurementProfile.read_yaml(measurement_profile_path),
    )
    topology_disposition = TopologyDisposition.from_dict(
        require_string_keyed_mapping(
            read_yaml(topology_disposition_path),
            "topology_disposition",
        )
    )
    payload = {
        "schema": BRIDGE_SIDECAR_SCHEMA,
        "review_required": list(_REVIEW_REQUIRED_DESIGN_FIELDS),
        "cohort_name": cohort_name,
        "experimental_design": None,
        "biological_unit_modality": None,
        "reference_condition": None,
        "ordered_condition": False,
        "measurement_profile_path": stringify_path(Path(measurement_profile_path)),
        **analysis_payload,
        "topology_disposition": topology_disposition.to_dict(),
        "hierarchy": None,
        "randomization": None,
        "samples": samples,
    }
    output_path = Path(output_path)
    write_yaml(output_path, payload)
    return output_path


def write_reviewed_cohort_sidecar(
    *,
    output_path: str | Path,
    cohort_name: str,
    measurement_profile_path: str | Path,
    analysis_recipe_path: str | Path | None = None,
    validation_contract_path: str | Path | None = None,
    analysis_families: Mapping[str, AnalysisFamily] | None = None,
    topology_disposition: TopologyDisposition | None = None,
    reviews: Sequence[CohortSidecarSampleReview],
    reference_condition: str | None,
    study_design: StudyDesignRequest,
) -> Path:
    """Write the reviewed design with unordered conditions and unset acquisition times.
    The default exploratory family uses Holm for tip_to_tip_length_um and requires
    that output in the profile. Omitting topology_disposition declares the groups
    independent on the evidence of the supplied design and grouping.
    """

    cohort_name = _required_nonblank_text(cohort_name, "cohort_name")
    _validate_study_design_request(study_design)
    if not reviews:
        raise ValueError("at least one reviewed sample row is required")

    samples: dict[str, dict[str, object]] = {}
    conditions: set[str] = set()
    for review in reviews:
        sample_id = _required_nonblank_text(review.sample_id, "sample_id")
        if sample_id in samples:
            raise ValueError(f"duplicate sample_id {sample_id!r}")
        condition = _required_nonblank_text(
            review.condition,
            f"samples[{sample_id!r}].condition",
        )
        conditions.add(condition)
        samples[sample_id] = {
            "condition": condition,
            "condition_order": None,
            "biological_replicate_id": optional_text(review.biological_replicate_id, "biological_replicate_id"),
            "animal_id": optional_text(review.animal_id, "animal_id"),
            "organoid_id": optional_text(review.organoid_id, "organoid_id"),
            "patient_line_id": optional_text(review.patient_line_id, "patient_line_id"),
            "well_id": optional_text(review.well_id, "well_id"),
            "differentiation_batch_id": optional_text(review.differentiation_batch_id, "differentiation_batch_id"),
            "technical_replicate_id": optional_positive_int(
                review.technical_replicate_id,
                f"samples[{sample_id!r}].technical_replicate_id",
            ),
            "cell_line": optional_text(review.cell_line, "cell_line"),
            "microscope": optional_text(review.microscope, "microscope"),
            "batch_id": optional_text(review.batch_id, "batch_id"),
            "annotator": optional_text(review.annotator, "annotator"),
            "acquisition_date": optional_text(review.acquisition_date, "acquisition_date"),
            "acquisition_date_source": optional_text(review.acquisition_date_source, "acquisition_date_source"),
            "acquisition_date_source_recipe_id": optional_text(
                review.acquisition_date_source_recipe_id,
                "acquisition_date_source_recipe_id",
            ),
            "acquisition_timestamp_utc": None,
            "notes": optional_text(review.notes, "notes"),
        }

    reference_condition = optional_text(reference_condition, "reference_condition")
    if reference_condition is not None and reference_condition not in conditions:
        raise ValueError("reference_condition must match one reviewed sample condition")

    if analysis_families is None:
        _require_profile_writes_default_property(
            measurement_profile_path, sidecar_path=Path(output_path)
        )
    analysis_payload = _sidecar_analysis_payload(
        analysis_families,
        analysis_recipe_path=analysis_recipe_path,
        validation_contract_path=validation_contract_path,
    )
    if topology_disposition is None:
        topology_disposition = _reviewed_topology_disposition(
            study_design=study_design,
            samples=samples,
        )

    payload = {
        "schema": BRIDGE_SIDECAR_SCHEMA,
        "review_required": [],
        "cohort_name": cohort_name,
        "experimental_design": study_design.experimental_design,
        "biological_unit_modality": study_design.biological_unit_modality,
        "reference_condition": reference_condition,
        "ordered_condition": False,
        "measurement_profile_path": stringify_path(Path(measurement_profile_path)),
        **analysis_payload,
        "topology_disposition": topology_disposition.to_dict(),
        "hierarchy": [level.to_dict() for level in study_design.hierarchy.levels],
        "randomization": study_design.randomization.to_dict(),
        "samples": samples,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(output_path, payload)
    return output_path


def build_cohort_manifest_from_dataset(
    dataset_path: str | Path | Sequence[str | Path],
    sidecar_path: str | Path,
    *,
    sample_ids: Sequence[str] | None = None,
    require_measurement_evidence: bool = True,
) -> CohortManifest:
    """Build a cohort in memory from dataset packages and a reviewed sidecar.

    Parameters
    ----------
    dataset_path : str | Path | Sequence[str | Path]
        One or more source dataset manifests.
    sidecar_path : str | Path
        Reviewed sample metadata and analysis configuration.
    sample_ids : Sequence[str] | None
        Samples to include in manifest order, or all samples.
    require_measurement_evidence : bool
        Validate the measurement run manifests against the assembled cohort.
        Disable this check to inspect the design before measurement.

    Returns
    -------
    CohortManifest
        One row per selected package, pointing to its measurement run.

    Raises
    ------
    ValueError
        If there are no input paths, sample identifiers repeat across inputs,
        a requested sample is absent, reviewed metadata is missing or the
        design, recipe, measurement profile or validation evidence disagrees.
    """

    _dataset_paths, manifests = _load_dataset_manifests(dataset_path)
    return _build_cohort_manifest_from_manifests(
        manifests,
        sidecar_path,
        sample_ids=sample_ids,
        require_measurement_evidence=require_measurement_evidence,
    )


def build_cohort_manifest_from_measurement_results(
    root: str | Path | Sequence[str | Path],
    sidecar_path: str | Path,
    *,
    sample_ids: Sequence[str] | None = None,
    require_measurement_evidence: bool = True,
) -> CohortManifest:
    """Build a sample-ID-ordered cohort from existing measurement tables and a reviewed
    sidecar. Always check producer evidence, table identity and unique sample IDs.
    With require_measurement_evidence, also check runs and baseline endpoints against
    the profile.
    """

    readiness = scan_measurement_results_for_analysis(root, sample_ids=sample_ids)
    if not readiness.samples:
        raise ValueError(
            "no package-free measurement results were found to assemble a cohort from"
        )
    # Refuse at assembly rather than write a manifest that only fails when a
    # loader re-checks it: a result whose producer evidence did not verify (no
    # annotator or cilium-mask model on record, or tables that do not match its
    # producer manifest) is not cohort-eligible.
    invalid_sample_ids = readiness.measurement_evidence_invalid_sample_ids
    if invalid_sample_ids:
        raise ValueError(
            "cannot assemble a cohort from measurement results whose producer "
            f"evidence did not verify: {', '.join(invalid_sample_ids)}; each result "
            "needs an annotator or a cilium-mask model on record and tables that "
            "match its producer manifest"
        )
    discovered: dict[str, AnalysisPackageReadiness] = {}
    for sample in readiness.samples:
        if sample.sample_id in discovered:
            raise ValueError(
                f"sample_id {sample.sample_id!r} appears in more than one measurement "
                "result; a cohort needs exactly one result per sample"
            )
        discovered[sample.sample_id] = sample

    def build_rows(
        sidecar_samples: Mapping[str, Mapping[str, object]],
    ) -> list[CohortManifestRow]:
        rows: list[CohortManifestRow] = []
        for sample_id in sorted(discovered):
            metadata = sidecar_samples.get(sample_id)
            if metadata is None:
                raise ValueError(
                    f"sidecar samples missing reviewed metadata for sample_id {sample_id!r}"
                )
            rows.append(
                _row_from_sidecar_sample(
                    sample_id,
                    None,
                    metadata,
                    measurement_run_manifest_path=Path(
                        discovered[sample_id].sample_manifest_path
                    ).resolve(strict=False),
                )
            )
        return rows

    cohort_manifest = _assemble_reviewed_cohort(
        sidecar_path,
        build_rows,
        require_measurement_evidence=require_measurement_evidence,
    )
    if require_measurement_evidence:
        # Verify the assembled cohort against its producer evidence before
        # returning it, the way the package-backed prepare path does. This
        # catches a sidecar whose measurement profile does not match the
        # fingerprint the discovered producers recorded, a mismatch that would
        # otherwise only surface when a loader re-checks the written manifest,
        # long after the operator saw the assembly report success.
        CohortLoader().inspect_availability(
            cohort_manifest,
            _BASELINE_AVAILABILITY_REQUESTS,
        )
    return cohort_manifest


def write_cohort_manifest_from_measurement_results(
    root: str | Path | Sequence[str | Path],
    sidecar_path: str | Path,
    output_path: str | Path,
    *,
    sample_ids: Sequence[str] | None = None,
) -> CohortManifest:
    """Write the cohort as YAML, atomically replacing any existing file.

    Parameters
    ----------
    root : str | Path | Sequence[str | Path]
        Directory trees searched for measurement run manifests.
    sidecar_path : str | Path
        Reviewed grouping, study design and analysis configuration.
    output_path : str | Path
        Destination for the cohort manifest.
    sample_ids : Sequence[str] | None
        Restrict discovery to these samples, or take all results.

    Returns
    -------
    CohortManifest
        The manifest written by :func:`write_cohort_manifest`.

    Raises
    ------
    ValueError
        If :func:`build_cohort_manifest_from_measurement_results` rejects
        the inputs or the manifest fails validation.
    FileNotFoundError
        If a required run manifest is missing.
    """

    cohort_manifest = build_cohort_manifest_from_measurement_results(
        root,
        sidecar_path,
        sample_ids=sample_ids,
    )
    write_cohort_manifest(cohort_manifest, output_path)
    return cohort_manifest


def _build_cohort_manifest_from_manifests(
    manifests: Sequence[DatasetManifest],
    sidecar_path: str | Path,
    *,
    sample_ids: Sequence[str] | None = None,
    require_measurement_evidence: bool = True,
    recipe_evidence_root: Path | None = None,
) -> CohortManifest:
    """Materialize a cohort from already-resolved dataset manifests."""

    requested_ids = None if sample_ids is None else set(sample_ids)

    def build_rows(
        sidecar_samples: Mapping[str, Mapping[str, object]],
    ) -> list[CohortManifestRow]:
        entries = _selected_entries(manifests, sample_ids=requested_ids)
        rows: list[CohortManifestRow] = []
        for entry in entries:
            metadata = sidecar_samples.get(entry.sample_id)
            if metadata is None:
                raise ValueError(
                    f"sidecar samples missing reviewed metadata for sample_id {entry.sample_id!r}"
                )
            rows.append(
                _row_from_sidecar_sample(
                    entry.sample_id,
                    entry.package_dir,
                    metadata,
                    measurement_run_manifest_path=(
                        entry.package_dir / MEASUREMENT_RUN_MANIFEST_FILENAME
                    ).resolve(strict=False),
                )
            )
        return rows

    return _assemble_reviewed_cohort(
        sidecar_path,
        build_rows,
        require_measurement_evidence=require_measurement_evidence,
        recipe_evidence_root=recipe_evidence_root,
    )


def _assemble_reviewed_cohort(
    sidecar_path: str | Path,
    build_rows: Callable[
        [Mapping[str, Mapping[str, object]]], list[CohortManifestRow]
    ],
    *,
    require_measurement_evidence: bool = True,
    recipe_evidence_root: Path | None = None,
) -> CohortManifest:
    """Assemble a cohort from a reviewed sidecar and a caller-built row list.

    The sidecar carries the study design, measurement profile, analysis
    families, topology disposition and any supplied recipe or validation
    contract. ``build_rows`` supplies the per-sample rows from
    whichever source produced them (dataset packages or package-free
    measurement results), so both intakes share one configuration-assembly and
    one validation path.
    """

    sidecar_path = Path(sidecar_path)
    sidecar = _load_sidecar(sidecar_path)
    study_design = _study_design_from_reviewed_sidecar(sidecar)
    sidecar_samples = _validated_sidecar_samples(sidecar)
    profile_path = _resolve_profile_path(sidecar["measurement_profile_path"], sidecar_path)
    profile = MeasurementProfile.read_yaml(profile_path)
    recipe_path = _resolve_analysis_recipe_path(
        sidecar.get("analysis_recipe_path"),
        sidecar_path,
    )
    recipe = None if recipe_path is None else AnalysisRecipe.read_yaml(recipe_path)
    if recipe is not None and recipe.release_status == "validated_reported":
        registered_recipe = _registered_recipe(
            recipe,
            recipe_path,
            evidence_root=recipe_evidence_root,
        )
        if registered_recipe.recipe_fingerprint != recipe.recipe_fingerprint:
            raise ValueError("analysis recipe file does not match the registered validated recipe")
        recipe = registered_recipe
    sidecar_recipe_snapshot = sidecar.get("analysis_recipe")
    sidecar_recipe_fingerprint = sidecar.get("analysis_recipe_fingerprint")
    if recipe is None:
        if sidecar_recipe_snapshot is not None or sidecar_recipe_fingerprint is not None:
            raise ValueError("analysis recipe snapshot requires an analysis recipe path")
    else:
        if sidecar_recipe_snapshot != recipe.scientific_payload():
            raise ValueError("analysis recipe file does not match the reviewed snapshot")
        if sidecar_recipe_fingerprint != recipe.fingerprint():
            raise ValueError("analysis recipe fingerprint does not match the reviewed snapshot")
    if recipe is not None and recipe.measurement_profile_fingerprint != profile.fingerprint():
        raise ValueError(
            "analysis recipe measurement profile does not match the reviewed "
            "sidecar measurement profile"
        )
    analyses_by_family = _analysis_families_from_sidecar(sidecar["analysis_families"])
    if recipe is not None:
        _validate_family_recipe_properties(
            {family_id: family.to_dict() for family_id, family in analyses_by_family.items()},
            recipe,
        )
    topology_disposition = TopologyDisposition.from_dict(
        require_string_keyed_mapping(
            sidecar["topology_disposition"],
            "topology_disposition",
        )
    )
    _contract_path, validation_contract = _validated_contract_from_sidecar(sidecar, sidecar_path)

    rows = build_rows(sidecar_samples)
    if validation_contract is not None:
        raw_group_order = validation_contract.get("group_order")
        if not isinstance(raw_group_order, list) or not all(
            isinstance(group_id, str) for group_id in raw_group_order
        ):
            raise ValueError("validation contract group_order must be a list of group ids")
        unknown_conditions = sorted({row.condition for row in rows} - set(raw_group_order))
        if unknown_conditions:
            raise ValueError(
                "reviewed samples contain group ids absent from the validation contract: "
                f"{unknown_conditions}"
            )

    cohort_manifest = CohortManifest(
        cohort_name=require_text(sidecar["cohort_name"], "cohort_name"),
        experimental_design=study_design.experimental_design,
        biological_unit_modality=study_design.biological_unit_modality,
        hierarchy=study_design.hierarchy,
        randomization=study_design.randomization,
        reference_condition=present_text_or_none(
            sidecar.get("reference_condition"), "reference_condition"
        ),
        ordered_condition=optional_bool(sidecar.get("ordered_condition"), "ordered_condition", default=False),
        measurement_profile_fingerprint=profile.fingerprint(),
        measurement_profile_path=profile_path,
        analysis_recipe=recipe,
        analysis_recipe_path=recipe_path,
        analyses_by_family=analyses_by_family,
        topology_disposition=topology_disposition,
        samples=tuple(rows),
    )
    if require_measurement_evidence:
        validate_cohort_measurement_run_manifests(cohort_manifest)
    return cohort_manifest


def prepare_cohort_from_reviewed_sidecar(
    *,
    dataset_paths: Sequence[str | Path],
    profile_path: str | Path,
    sidecar_path: str | Path,
    measured_root: str | Path,
    cohort_manifest_path: str | Path,
    sample_ids: Sequence[str] | None = None,
    force: bool = False,
    image_channel_index: int | None = None,
    measurement_timeout_seconds: float | None = DEFAULT_MEASUREMENT_TIMEOUT_SECONDS,
    cancellation_token: PreparationCancellationToken | None = None,
    termination_grace_seconds: float = 2.0,
    progress_callback: Callable[[MeasurementRunProgress], None] | None = None,
    preparation_run_id: str | None = None,
    resume: bool = False,
) -> PreparedCohortBridgeResult:
    """Measure isolated copies of the selected packages and publish the cohort
    atomically under an exclusive lock. Place the cohort manifest directly under
    measured_root. Progress uses opaque sample IDs. Resume requires matching inputs
    and run ID. Even with force, a new run needs an absent destination.
    """

    run_id = preparation_run_id or uuid.uuid4().hex
    destination = Path(measured_root).resolve(strict=False)
    preparation_root = destination.parent / f".ciliascope-preparation-{run_id}.incomplete"
    with PreparationOwnerLock(preparation_root, destination) as owner:
        return _prepare_cohort_from_reviewed_sidecar_owned(
            dataset_paths=dataset_paths,
            profile_path=profile_path,
            sidecar_path=sidecar_path,
            measured_root=measured_root,
            cohort_manifest_path=cohort_manifest_path,
            sample_ids=sample_ids,
            force=force,
            image_channel_index=image_channel_index,
            measurement_timeout_seconds=measurement_timeout_seconds,
            cancellation_token=cancellation_token,
            termination_grace_seconds=termination_grace_seconds,
            progress_callback=progress_callback,
            preparation_run_id=run_id,
            resume=resume,
            owner_lock=owner,
        )


def _prepare_cohort_from_reviewed_sidecar_owned(
    *,
    dataset_paths: Sequence[str | Path],
    profile_path: str | Path,
    sidecar_path: str | Path,
    measured_root: str | Path,
    cohort_manifest_path: str | Path,
    sample_ids: Sequence[str] | None,
    force: bool,
    image_channel_index: int | None,
    measurement_timeout_seconds: float | None,
    cancellation_token: PreparationCancellationToken | None,
    termination_grace_seconds: float,
    progress_callback: Callable[[MeasurementRunProgress], None] | None,
    preparation_run_id: str,
    resume: bool,
    owner_lock: PreparationOwnerLock,
) -> PreparedCohortBridgeResult:
    """Execute one preparation while its exclusive owner lock is held."""

    sidecar_path = Path(sidecar_path)
    profile_path = Path(profile_path)
    measured_root = Path(measured_root)
    cohort_manifest_path = Path(cohort_manifest_path)
    selected_sample_ids = (
        tuple(sample_ids) if sample_ids is not None else _sample_ids_from_sidecar(sidecar_path)
    )
    validate_prepare_cohort_outputs(
        dataset_paths,
        sidecar_path=sidecar_path,
        measured_root=measured_root,
        cohort_manifest_path=cohort_manifest_path,
        sample_ids=selected_sample_ids,
        force=force or resume,
        sidecar_is_output=False,
    )
    if cohort_manifest_path.resolve(strict=False).parent != measured_root.resolve(strict=False):
        raise ValueError("cohort manifest must be a direct child of measured_root")

    preflight_manifest = build_cohort_manifest_from_dataset(
        dataset_paths,
        sidecar_path,
        sample_ids=selected_sample_ids,
        require_measurement_evidence=False,
    )
    _require_profile_fingerprint_match(
        profile_path,
        preflight_manifest.measurement_profile_fingerprint,
    )

    run_id = preparation_run_id
    spec, entries, source_manifests = _build_preparation_run_spec(
        run_id=run_id,
        dataset_paths=dataset_paths,
        profile_path=profile_path,
        sidecar_path=sidecar_path,
        measured_root=measured_root,
        selected_sample_ids=selected_sample_ids,
        preflight_manifest=preflight_manifest,
        termination_grace_seconds=termination_grace_seconds,
    )
    preparation_root = Path(spec.destination_parent) / (
        f".ciliascope-preparation-{spec.run_id}.incomplete"
    )
    entry_by_id = {entry.sample_id: entry for entry in entries}

    def verify_sample(source: PreparationSourceSample, package_dir: Path) -> Mapping[str, str]:
        entry = entry_by_id[source.source_sample_id]
        _verify_measurement_child_evidence(entry, package_dir, profile_path)
        package = load_sample_payload(package_dir).package
        return {
            "output_package_sha256": package.fingerprint(),
            "output_payload_sha256": current_payload_fingerprint(package_dir),
            "producer_manifest_sha256": sha256_of_file(
                package_dir / MEASUREMENT_RUN_MANIFEST_FILENAME
            ),
        }

    if resume:
        run_manifest = resume_preparation(
            preparation_root,
            expected_spec=spec,
            verify_sample=verify_sample,
            _owner_lock=owner_lock,
        )
    else:
        run_manifest = start_preparation(spec, _owner_lock=owner_lock)

    total = len(entries)
    while any(state.status != "published" for state in run_manifest.samples):
        pending = next(state for state in run_manifest.samples if state.status != "published")
        entry = entry_by_id[pending.source_sample_id]
        source = spec.source_samples[spec.selected_sample_ids.index(entry.sample_id)]
        index = spec.selected_sample_ids.index(entry.sample_id) + 1

        def prepare_sample(_source: PreparationSourceSample, attempt_dir: Path) -> None:
            source_dir = _validated_source_package_dir(entry)
            shutil.copytree(source_dir, attempt_dir, dirs_exist_ok=True)
            _require_package_payload_copy_integrity(source_dir, attempt_dir)
            _remove_known_measurement_outputs(attempt_dir)

            def emit_opaque(event: MeasurementRunProgress) -> None:
                if progress_callback is None:
                    return
                progress_callback(
                    MeasurementRunProgress(
                        phase=event.phase,
                        sample_id=source.opaque_sample_id,
                        index=index,
                        total=total,
                        package_dir=attempt_dir,
                    )
                )

            _run_measurement_for_entry(
                entry,
                measure_dir=attempt_dir,
                final_dir=attempt_dir,
                profile_path=profile_path,
                force=True,
                image_channel_index=image_channel_index,
                measurement_timeout_seconds=measurement_timeout_seconds,
                cancellation_token=cancellation_token,
                termination_grace_seconds=termination_grace_seconds,
                progress_callback=emit_opaque,
                index=index,
                total=total,
            )
            _require_package_payload_copy_integrity(source_dir, attempt_dir)

        run_manifest = prepare_next_sample(
            preparation_root,
            prepare_sample=prepare_sample,
            verify_sample=verify_sample,
            cancellation_token=cancellation_token,
            _owner_lock=owner_lock,
        )
        if run_manifest.status == "cancelled":
            raise PreparationCancelledError("cohort preparation was cancelled")

    publication_spec, _publication_entries, _publication_manifests = _build_preparation_run_spec(
        run_id=run_id,
        dataset_paths=dataset_paths,
        profile_path=profile_path,
        sidecar_path=sidecar_path,
        measured_root=measured_root,
        selected_sample_ids=selected_sample_ids,
        preflight_manifest=build_cohort_manifest_from_dataset(
            dataset_paths,
            sidecar_path,
            sample_ids=selected_sample_ids,
            require_measurement_evidence=False,
        ),
        termination_grace_seconds=termination_grace_seconds,
    )
    if publication_spec != spec:
        raise ValueError("preparation inputs changed before cohort publication")

    measured_dataset_path = measured_root / "dataset.yaml"

    def write_dataset(path: Path, manifest: PreparationRunManifest) -> None:
        publication_root = path.parent
        package_dirs = tuple(
            publication_root / "packages" / state.opaque_sample_id for state in manifest.samples
        )
        _write_measured_dataset_manifest(
            entries,
            package_dirs,
            publication_root,
            source_manifests,
            manifest_path=path,
            serialization_root=publication_root,
        )

    def load_staged_dataset(path: Path) -> DatasetManifest:
        return DatasetManifest.from_dict(read_yaml(path), root_dir=path.parent)

    def write_cohort(
        path: Path,
        _final_dataset_path: Path,
        _manifest: PreparationRunManifest,
    ) -> None:
        measured_manifest = load_staged_dataset(_final_dataset_path)
        recipe_evidence_root = None
        if _manifest.spec.analysis_recipe_snapshot.get("release_status") == "validated_reported":
            recipe_evidence_root = _recipe_evidence_root(
                Path(_manifest.spec.analysis_recipe_path)
            )
        cohort = _build_cohort_manifest_from_manifests(
            (measured_manifest,),
            path.parent / "cohort-sidecar.yaml",
            sample_ids=selected_sample_ids,
            recipe_evidence_root=recipe_evidence_root,
        )
        write_cohort_manifest(cohort, path)

    def verify_publication(
        dataset_path: Path,
        cohort_path: Path,
        _manifest: PreparationRunManifest,
    ) -> Mapping[str, str]:
        dataset = load_staged_dataset(dataset_path)
        invalid = [
            entry.sample_id
            for entry in dataset.entries
            if not _inspect_package_availability(
                entry.sample_id,
                entry.package_dir / MEASUREMENT_RUN_MANIFEST_FILENAME,
                entry.package_dir,
            )[0]
        ]
        if invalid:
            raise ValueError(
                "published dataset contains invalid measurement evidence for: " + ", ".join(invalid)
            )
        cohort = load_cohort_manifest(cohort_path)
        if tuple(row.sample_id for row in cohort.samples) != tuple(
            entry.sample_id for entry in dataset.entries
        ):
            raise ValueError("cohort membership differs from the measured dataset")
        CohortLoader().inspect_availability(cohort, _BASELINE_AVAILABILITY_REQUESTS)
        return {
            "dataset_sha256": sha256_of_file(dataset_path),
            "cohort_sha256": sha256_of_file(cohort_path),
        }

    run_manifest = publish_prepared_cohort(
        preparation_root,
        final_dataset_path=measured_dataset_path,
        final_cohort_manifest_path=cohort_manifest_path,
        write_dataset=write_dataset,
        write_cohort_manifest=write_cohort,
        verify_publication=verify_publication,
        cancellation_token=cancellation_token,
        _owner_lock=owner_lock,
    )
    if run_manifest.status != "completed":
        raise RuntimeError("cohort preparation did not reach completed state")

    readiness = scan_dataset_for_analysis(measured_dataset_path)
    if readiness.measurement_evidence_invalid_sample_ids:
        invalid = ", ".join(readiness.measurement_evidence_invalid_sample_ids)
        raise RuntimeError(f"measurement evidence invalid for sample_id(s): {invalid}")

    manifest = load_cohort_manifest(cohort_manifest_path)
    CohortLoader().inspect_availability(manifest, _BASELINE_AVAILABILITY_REQUESTS)
    _remove_generated_reviewed_sidecar(spec)
    return PreparedCohortBridgeResult(
        measured_dataset_manifest_path=measured_dataset_path,
        cohort_manifest_path=cohort_manifest_path,
        sidecar_path=measured_root / "cohort-sidecar.yaml",
        sample_count=len(manifest.samples),
        measurement_evidence_verified_sample_ids=(
            readiness.measurement_evidence_verified_sample_ids
        ),
        acquisition_timestamp_utc_present_count=sum(
            1 for row in manifest.samples if row.acquisition_timestamp_utc is not None
        ),
    )


def discard_cohort_preparation(*, preparation_run_id: str, measured_root: str | Path) -> None:
    """Delete an incomplete preparation and its generated temporary sidecar.

    Parameters
    ----------
    preparation_run_id : str
        Identifier recorded in the pending run manifest.
    measured_root : str | Path
        Expected destination. The pending directory is its sibling.

    Raises
    ------
    ValueError
        If the run id, pending path or destination disagrees with the
        manifest, or the run has completed.
    PreparationOwnedElsewhereError
        If another process holds the destination lock.

    Notes
    -----
    Only the generated reviewed sidecar path for this run is eligible
    for deletion alongside the pending tree.
    """

    destination = Path(measured_root).resolve(strict=False)
    preparation_root = destination.parent / (
        f".ciliascope-preparation-{preparation_run_id}.incomplete"
    )
    manifest = PreparationRunManifest.read_yaml(preparation_root / "preparation-run.yaml")
    discard_incomplete_preparation(
        preparation_run_id,
        preparation_root,
        expected_destination_root=destination,
    )
    _remove_generated_reviewed_sidecar(manifest.spec)


def _remove_generated_reviewed_sidecar(spec: PreparationRunSpec) -> None:
    destination = Path(spec.destination_root).resolve(strict=False)
    generated_sidecar = destination.parent / (
        f".ciliascope-preparation-{spec.run_id}.reviewed-sidecar.yaml"
    )
    if Path(spec.reviewed_sidecar_path).resolve(strict=False) == generated_sidecar:
        generated_sidecar.unlink(missing_ok=True)


def _build_preparation_run_spec(
    *,
    run_id: str,
    dataset_paths: Sequence[str | Path],
    profile_path: Path,
    sidecar_path: Path,
    measured_root: Path,
    selected_sample_ids: Sequence[str],
    preflight_manifest: CohortManifest,
    termination_grace_seconds: float,
) -> tuple[PreparationRunSpec, tuple[DatasetEntry, ...], tuple[DatasetManifest, ...]]:
    """Freeze every current scientific input before any output is created."""

    resolved_dataset_paths, manifests = _load_dataset_manifests(dataset_paths)
    entries = _selected_entries(manifests, sample_ids=set(selected_sample_ids))
    sidecar = _load_sidecar(sidecar_path)
    profile = MeasurementProfile.read_yaml(profile_path)
    recipe = preflight_manifest.analysis_recipe

    if recipe is None:
        recipe_snapshot: Mapping[str, object] = {
            "analysis_recipe": None,
            "analysis_families": require_string_keyed_mapping(
                sidecar["analysis_families"],
                "analysis_families",
            ),
        }
        recipe_path = sidecar_path
    else:
        recipe_snapshot = require_string_keyed_mapping(
            sidecar["analysis_recipe"],
            "analysis_recipe",
        )
        recipe_path = preflight_manifest.analysis_recipe_path
        if recipe_path is None:
            raise ValueError("analysis recipe identity has no reviewed locator")

    validation_path, validation_snapshot = _validated_contract_from_sidecar(
        sidecar,
        sidecar_path,
    )
    if validation_snapshot is None:
        validation_snapshot = {
            "contract_id": "measurement-output-evidence",
            "contract_version": "1.0.0",
            "measurement_profile_fingerprint": profile.fingerprint(),
            "required_output_files": list(MEASUREMENT_OUTPUT_FILENAMES),
            "producer_manifest_filename": MEASUREMENT_RUN_MANIFEST_FILENAME,
        }
        validation_path = sidecar_path

    source_samples: list[PreparationSourceSample] = []
    source_identities: list[dict[str, object]] = []
    for entry in entries:
        source_dir = _validated_source_package_dir(entry)
        package = load_sample_payload(source_dir).package
        source_samples.append(
            PreparationSourceSample(
                source_sample_id=entry.sample_id,
                opaque_sample_id=opaque_sample_id_for(run_id, entry.sample_id),
                source_package_sha256=package.fingerprint(),
                source_payload_sha256=current_payload_fingerprint(source_dir),
                source_package_path=str(source_dir),
            )
        )
        source_identities.append(
            {
                "sample_id": entry.sample_id,
                "source_fingerprint": package.source_fingerprint,
                "sample_fingerprint": package.fingerprint(),
                "payload_fingerprint": current_payload_fingerprint(source_dir),
            }
        )

    resolved_root = measured_root.resolve(strict=False)
    spec = PreparationRunSpec(
        run_id=run_id,
        source_dataset_sha256s=tuple(sha256_of_file(path) for path in resolved_dataset_paths),
        selected_sample_ids=tuple(entry.sample_id for entry in entries),
        source_samples=tuple(source_samples),
        measurement_profile_fingerprint=profile.fingerprint(),
        analysis_recipe_fingerprint=fingerprint_payload(recipe_snapshot),
        validation_contract_fingerprint=canonical_validation_contract_sha256(validation_snapshot),
        analysis_recipe_snapshot=recipe_snapshot,
        validation_contract_snapshot=validation_snapshot,
        reviewed_sidecar_snapshot=sidecar,
        reviewed_sidecar_sha256=reviewed_sidecar_scientific_fingerprint(sidecar),
        source_identity_fingerprint=fingerprint_payload(
            {
                "datasets": [manifest.fingerprint() for manifest in manifests],
                "samples": source_identities,
            }
        ),
        tool_version=ciliascope.provenance_version,
        tool_source_fingerprint=preparation_tool_source_fingerprint(),
        termination_grace_seconds=termination_grace_seconds,
        source_dataset_paths=tuple(
            str(path.resolve(strict=False)) for path in resolved_dataset_paths
        ),
        measurement_profile_path=str(profile_path.resolve(strict=False)),
        analysis_recipe_path=str(Path(recipe_path).resolve(strict=False)),
        validation_contract_path=str(Path(validation_path).resolve(strict=False)),
        reviewed_sidecar_path=str(sidecar_path.resolve(strict=False)),
        destination_parent=str(resolved_root.parent),
        destination_root=str(resolved_root),
    )
    return spec, entries, manifests


def _read_sidecar_samples(sidecar_path: str | Path) -> dict[str, Mapping[str, object]]:
    sidecar = _load_sidecar(Path(sidecar_path))
    return _validated_sidecar_samples(sidecar)


def _sample_ids_from_sidecar(sidecar_path: Path) -> tuple[str, ...]:
    sidecar = _load_sidecar(sidecar_path)
    return tuple(_validated_sidecar_samples(sidecar))


def _require_profile_fingerprint_match(
    profile_path: Path,
    expected_fingerprint: str | None,
) -> None:
    if expected_fingerprint is None:
        raise ValueError("reviewed sidecar did not resolve a measurement profile fingerprint")
    actual_fingerprint = MeasurementProfile.read_yaml(profile_path).fingerprint()
    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "measurement profile fingerprint from profile_path does not match "
            "the reviewed sidecar measurement_profile_path"
        )


def _load_sidecar(sidecar_path: Path) -> dict[str, object]:
    payload = read_yaml(sidecar_path)
    _validate_allowed_keys(payload, _TOP_LEVEL_SIDECAR_FIELDS, "bridge sidecar")
    schema = require_text(payload.get("schema"), "schema")
    if schema != BRIDGE_SIDECAR_SCHEMA:
        raise ValueError(
            f"{sidecar_path} is an analysis bridge sidecar of schema {schema}, which "
            "this version of CiliaSCOPE does not read; generate the sidecar again."
        )
    required_fields = _TOP_LEVEL_SIDECAR_FIELDS
    missing = sorted(required_fields - set(payload))
    if missing:
        raise ValueError("bridge sidecar missing required field(s): " + ", ".join(missing))
    _validate_sidecar_review_state(payload)
    return payload


def _validate_sidecar_review_state(sidecar: Mapping[str, object]) -> None:
    raw_review_required = sidecar["review_required"]
    if not isinstance(raw_review_required, list):
        raise TypeError("review_required must be a list")
    review_required: list[str] = []
    for index, field_name in enumerate(raw_review_required):
        if not isinstance(field_name, str):
            raise TypeError(f"review_required[{index}] must be text")
        if field_name not in _REVIEW_REQUIRED_DESIGN_FIELDS:
            raise ValueError(f"review_required contains unknown design field {field_name!r}")
        if field_name in review_required:
            raise ValueError(f"review_required repeats design field {field_name!r}")
        review_required.append(field_name)

    if not review_required:
        return
    if tuple(review_required) != _REVIEW_REQUIRED_DESIGN_FIELDS:
        raise ValueError(
            "review_required must be empty for a reviewed sidecar or list all "
            "four unresolved study-design fields"
        )
    for field_name in _REVIEW_REQUIRED_DESIGN_FIELDS:
        if sidecar[field_name] is not None:
            raise ValueError(f"unresolved draft field {field_name!r} must be null until reviewed")


def _study_design_from_reviewed_sidecar(
    sidecar: Mapping[str, object],
) -> StudyDesignRequest:
    review_required = sidecar["review_required"]
    if review_required:
        unresolved = ", ".join(str(field) for field in review_required)
        raise ValueError(
            "reviewed sidecar still requires review for study-design field(s): " + unresolved
        )
    if sidecar.get("ordered_condition") is not False:
        raise ValueError("reviewed cohort analysis requires unordered conditions")

    experimental_design = require_text(
        sidecar["experimental_design"],
        "experimental_design",
    )
    biological_unit_modality = present_text_or_none(
        sidecar["biological_unit_modality"], "biological_unit_modality"
    )
    hierarchy_levels = sidecar["hierarchy"]
    if not isinstance(hierarchy_levels, list):
        raise TypeError("hierarchy must be a list of experimental hierarchy levels")
    hierarchy = ExperimentalHierarchy.from_dict({"levels": hierarchy_levels})
    randomization_payload = require_string_keyed_mapping(
        sidecar["randomization"],
        "randomization",
    )
    randomization = RandomizationSpecification.from_dict(randomization_payload)
    study_design = StudyDesignRequest(
        experimental_design=experimental_design,
        biological_unit_modality=biological_unit_modality,
        hierarchy=hierarchy,
        randomization=randomization,
    )
    _validate_study_design_request(study_design)
    return study_design


def _validate_study_design_request(study_design: StudyDesignRequest) -> None:
    if not isinstance(study_design, StudyDesignRequest):
        raise TypeError(
            f"study_design must be a StudyDesignRequest, got {type(study_design).__name__}"
        )
    experimental_design = require_text(
        study_design.experimental_design,
        "study_design.experimental_design",
    )
    if experimental_design not in EXPERIMENTAL_DESIGNS:
        raise ValueError(
            "study_design.experimental_design must be one of "
            f"{EXPERIMENTAL_DESIGNS}, got {experimental_design!r}"
        )
    modality = study_design.biological_unit_modality
    if modality is not None:
        modality = require_text(modality, "study_design.biological_unit_modality")
        if modality not in BIOLOGICAL_UNIT_MODALITIES:
            raise ValueError(
                "study_design.biological_unit_modality must be one of "
                f"{BIOLOGICAL_UNIT_MODALITIES}, got {modality!r}"
            )
    if not isinstance(study_design.hierarchy, ExperimentalHierarchy):
        raise TypeError("study_design.hierarchy must be an ExperimentalHierarchy")
    if not isinstance(study_design.randomization, RandomizationSpecification):
        raise TypeError("study_design.randomization must be a RandomizationSpecification")
    validate_randomization(study_design.hierarchy, study_design.randomization)


def _validated_sidecar_samples(
    sidecar: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    raw_samples = require_string_keyed_mapping(
        sidecar.get("samples"),
        "samples",
        non_empty=True,
    )
    validated: dict[str, Mapping[str, object]] = {}
    for sample_id, sample_payload in raw_samples.items():
        sample = require_string_keyed_mapping(sample_payload, f"samples[{sample_id!r}]")
        _validate_allowed_keys(sample, _SIDECAR_SAMPLE_FIELDS, f"sample {sample_id!r}")
        validated[sample_id] = sample
    return validated


def _load_dataset_manifests(
    dataset_path: str | Path | Sequence[str | Path],
) -> tuple[tuple[Path, ...], tuple[DatasetManifest, ...]]:
    paths = _dataset_path_tuple(dataset_path)
    return paths, tuple(DatasetManifest.read_yaml(path) for path in paths)


def _dataset_path_tuple(
    dataset_path: str | Path | Sequence[str | Path],
) -> tuple[Path, ...]:
    if isinstance(dataset_path, (str, Path)):
        return (Path(dataset_path),)
    paths = tuple(Path(path) for path in dataset_path)
    if not paths:
        raise ValueError("at least one dataset manifest path is required")
    return paths


def validate_bridge_output_path(
    dataset_path: str | Path | Sequence[str | Path],
    output_path: str | Path,
    *,
    output_kind: str,
) -> None:
    """Check that a proposed output lies outside the input trees.

    Parameters
    ----------
    dataset_path : str | Path | Sequence[str | Path]
        One or more source dataset manifests.
    output_path : str | Path
        Proposed output file.
    output_kind : str
        Name of the output in error messages.

    Raises
    ------
    ValueError
        If no input path is given or the resolved output is at or below
        a source dataset directory or source sample package.
    """

    dataset_paths, manifests = _load_dataset_manifests(dataset_path)
    _validate_bridge_output_path_against_manifests(
        dataset_paths,
        manifests,
        output_path,
        output_kind=output_kind,
    )


def _validate_measured_output_root_against_manifests(
    dataset_paths: Sequence[Path],
    manifests: Sequence[DatasetManifest],
    measured_root: str | Path,
) -> None:
    """Reject measured-output roots that would mutate received source data."""

    output_root = Path(measured_root).resolve(strict=False)
    output_manifest = (output_root / "dataset.yaml").resolve(strict=False)
    for source_path, manifest in zip(dataset_paths, manifests, strict=True):
        source_manifest = source_path.resolve(strict=False)
        source_dataset_dir = source_manifest.parent.resolve(strict=False)
        if (
            _same_path_or_child(output_root, source_dataset_dir)
            or output_manifest == source_manifest
        ):
            raise ValueError(
                "measured package root overlaps a source dataset; "
                "choose a separate measured package root"
            )
        for entry in manifest.entries:
            source_package_dir = entry.package_dir.resolve(strict=False)
            target_dir = _package_copy_target_dir(entry, output_root)
            if _same_path_or_child(
                output_root,
                source_package_dir,
            ) or _same_path_or_child(target_dir, source_package_dir):
                raise ValueError(
                    "measured package root overlaps a source sample package; "
                    "choose a separate measured package root"
                )


def validate_prepare_cohort_outputs(
    dataset_path: str | Path | Sequence[str | Path],
    *,
    sidecar_path: str | Path,
    measured_root: str | Path,
    cohort_manifest_path: str | Path,
    sample_ids: Sequence[str] | None = None,
    force: bool = False,
    sidecar_is_output: bool = True,
) -> None:
    """Check output paths and package identities without writing. Force permits existing
    output files but never aliases, overlaps with sources or mismatched package
    copies.
    """

    dataset_paths, manifests = _load_dataset_manifests(dataset_path)
    _validate_measured_output_root_against_manifests(
        dataset_paths,
        manifests,
        measured_root,
    )
    _validate_bridge_output_path_against_manifests(
        dataset_paths,
        manifests,
        sidecar_path,
        output_kind="reviewed sidecar path",
    )
    _validate_bridge_output_path_against_manifests(
        dataset_paths,
        manifests,
        cohort_manifest_path,
        output_kind="cohort manifest path",
    )

    requested_ids = None if sample_ids is None else set(sample_ids)
    entries = _selected_entries(manifests, sample_ids=requested_ids)
    output_root = Path(measured_root).resolve(strict=False)
    _validate_prepare_artifact_layout(
        entries,
        sidecar_path=sidecar_path,
        measured_root=output_root,
        cohort_manifest_path=cohort_manifest_path,
    )
    _validate_prepare_artifact_collisions(
        sidecar_path=sidecar_path,
        measured_root=output_root,
        cohort_manifest_path=cohort_manifest_path,
        force=force,
        sidecar_is_output=sidecar_is_output,
    )
    for entry in entries:
        source_dir = _validated_source_package_dir(entry)
        target_dir = _package_copy_target_dir(entry, output_root)
        _validate_package_copy_destination(
            entry,
            source_dir,
            target_dir,
            force=force,
        )


def _validate_bridge_output_path_against_manifests(
    dataset_paths: Sequence[Path],
    manifests: Sequence[DatasetManifest],
    output_path: str | Path,
    *,
    output_kind: str,
) -> None:
    resolved_output = Path(output_path).resolve(strict=False)
    for source_path, manifest in zip(dataset_paths, manifests, strict=True):
        source_manifest = source_path.resolve(strict=False)
        source_dataset_dir = source_manifest.parent.resolve(strict=False)
        if _same_path_or_child(resolved_output, source_dataset_dir):
            raise ValueError(
                f"{output_kind} overlaps a source dataset; choose a separate output path"
            )
        for entry in manifest.entries:
            source_package_dir = entry.package_dir.resolve(strict=False)
            if _same_path_or_child(resolved_output, source_package_dir):
                raise ValueError(
                    f"{output_kind} overlaps a source sample package; choose a separate output path"
                )


def _validate_prepare_artifact_layout(
    entries: Sequence[DatasetEntry],
    *,
    sidecar_path: str | Path,
    measured_root: Path,
    cohort_manifest_path: str | Path,
) -> None:
    sidecar = Path(sidecar_path).resolve(strict=False)
    cohort_manifest = Path(cohort_manifest_path).resolve(strict=False)
    measured_dataset_manifest = (measured_root / "dataset.yaml").resolve(strict=False)

    if sidecar == cohort_manifest:
        raise ValueError(
            "cohort manifest path overlaps reviewed sidecar; choose separate output paths"
        )
    _reject_measured_dataset_manifest_alias(
        sidecar,
        output_kind="reviewed sidecar path",
        measured_dataset_manifest=measured_dataset_manifest,
    )
    _reject_measured_dataset_manifest_alias(
        cohort_manifest,
        output_kind="cohort manifest path",
        measured_dataset_manifest=measured_dataset_manifest,
    )

    for entry in entries:
        target_dir = _package_copy_target_dir(entry, measured_root)
        _reject_measured_package_copy_child(
            sidecar,
            output_kind="reviewed sidecar path",
            target_dir=target_dir,
        )
        _reject_measured_package_copy_child(
            cohort_manifest,
            output_kind="cohort manifest path",
            target_dir=target_dir,
        )


def _reject_measured_dataset_manifest_alias(
    path: Path,
    *,
    output_kind: str,
    measured_dataset_manifest: Path,
) -> None:
    if path == measured_dataset_manifest:
        raise ValueError(
            f"{output_kind} overlaps measured dataset manifest; choose a separate output path"
        )


def _reject_measured_package_copy_child(
    path: Path,
    *,
    output_kind: str,
    target_dir: Path,
) -> None:
    if _same_path_or_child(path, target_dir):
        raise ValueError(
            f"{output_kind} overlaps a measured package copy; choose a separate output path"
        )


def _validate_prepare_artifact_collisions(
    *,
    sidecar_path: str | Path,
    measured_root: Path,
    cohort_manifest_path: str | Path,
    force: bool,
    sidecar_is_output: bool,
) -> None:
    if force:
        return
    candidates: list[tuple[Path, str]] = [
        (measured_root / "dataset.yaml", "measured dataset manifest"),
        (Path(cohort_manifest_path), "cohort manifest"),
    ]
    if sidecar_is_output:
        candidates.append((Path(sidecar_path), "reviewed sidecar"))
    for path, label in candidates:
        if path.exists():
            raise ValueError(
                f"{label} already exists at {path}; pass force=True to replace "
                "cohort preparation outputs"
            )


def _same_path_or_child(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _selected_entries(
    manifests: Sequence[DatasetManifest],
    *,
    sample_ids: set[str] | None,
) -> tuple[DatasetEntry, ...]:
    entries: list[DatasetEntry] = []
    by_id: dict[str, DatasetEntry] = {}
    for manifest in manifests:
        for entry in manifest.entries:
            if entry.sample_id in by_id:
                # A cohort is prepared and measured by sample id, so two images
                # sharing one cannot both enter it.
                raise ValueError(
                    f"duplicate sample_id {entry.sample_id!r} across dataset manifests"
                )
            by_id[entry.sample_id] = entry
            entries.append(entry)
    if sample_ids is None:
        return tuple(entries)
    missing = sorted(sample_ids - set(by_id))
    if missing:
        raise ValueError(
            "dataset manifest does not contain requested sample_id(s): " + ", ".join(missing)
        )
    return tuple(entry for entry in entries if entry.sample_id in sample_ids)


def _draft_sample_metadata(entry: DatasetEntry) -> dict[str, object]:
    parsed = _parse_operator_prefixed_sample_id(entry.sample_id)
    sample = {
        "condition": entry.extra.get("condition", parsed.get("condition")),
        "condition_order": None,
        "biological_replicate_id": entry.extra.get("biological_replicate_id", parsed.get("biological_replicate_id")),
        "animal_id": entry.extra.get("animal_id"),
        "organoid_id": entry.extra.get("organoid_id"),
        "patient_line_id": entry.extra.get("patient_line_id"),
        "well_id": entry.extra.get("well_id", parsed.get("well_id")),
        "differentiation_batch_id": entry.extra.get("differentiation_batch_id"),
        "technical_replicate_id": entry.extra.get("technical_replicate_id"),
        "cell_line": entry.cell_line or parsed.get("cell_line"),
        "microscope": entry.microscope,
        "batch_id": entry.extra.get("batch_id"),
        "annotator": entry.annotator,
        "acquisition_timestamp_utc": None,
    }
    sample.update(_package_acquisition_date_context(entry))
    return sample


# The per-cilium column the default analysis family compares: the cilium's
# tip-to-tip length, the fitted centerline extended to the mask boundary at
# both ends. ``length_um`` is the arclength of the fitted centerline alone,
# which stops short of the mask ends and so under-reads the cilium; the
# tip-to-tip length is the one reported as the cilium's length.
_DEFAULT_FAMILY_PROPERTY = "tip_to_tip_length_um"


def _default_analysis_family_payload(*, include_family_id: bool = True) -> dict[str, object]:
    payload: dict[str, object] = {
        "properties": [_DEFAULT_FAMILY_PROPERTY],
        "analysis_intent": "exploratory",
        "analysis_shape": "scalar_family",
        "mtc_method": "holm",
        "requires_reference_condition": False,
    }
    if include_family_id:
        payload = {"family_id": "primary_length", **payload}
    return payload


def _require_profile_writes_default_property(
    measurement_profile_path: str | Path, *, sidecar_path: Path
) -> None:
    """Refuse a default family whose property the measurement profile never writes.

    Only some length estimators extend the centerline to the mask boundary and
    write the tip-to-tip length; the per-cilium tables of a profile with any
    other length estimator carry ``length_um`` alone. A sidecar whose family
    names a column those tables lack declares a comparison the cohort cannot
    make, so the mismatch is refused before anything is written.

    The profile read is the file a reader of the sidecar at ``sidecar_path``
    will resolve the recorded path to: beside the sidecar when one is there,
    otherwise relative to the working directory.
    """

    profile = MeasurementProfile.read_yaml(
        _resolve_profile_path(stringify_path(Path(measurement_profile_path)), sidecar_path)
    )
    if _DEFAULT_FAMILY_PROPERTY in measurement_columns_for_profile(profile):
        return
    length_estimator = profile.estimators.get("length")
    estimator_text = (
        "has no length estimator"
        if length_estimator is None
        else f"measures length with estimator {length_estimator.estimator_id!r}"
    )
    raise ValueError(
        f"the default analysis family compares {_DEFAULT_FAMILY_PROPERTY!r}, the "
        f"cilium's tip-to-tip length, but measurement profile "
        f"{profile.profile_id!r} {estimator_text}, which does not report it; "
        "measure with a profile whose length estimator reports the tip-to-tip "
        "length, or pass analysis_families naming the properties to compare"
    )


def _sidecar_analysis_payload(
    analysis_families: Mapping[str, AnalysisFamily] | None,
    *,
    analysis_recipe_path: str | Path | None,
    validation_contract_path: str | Path | None,
    draft_profile: MeasurementProfile | None = None,
) -> dict[str, object]:
    """Freeze only the recipe and validation evidence supplied for these families."""

    family_payload = _reviewed_analysis_families_payload(analysis_families)
    if analysis_families is not None:
        require_recipe_for_confirmatory_families(
            analysis_families,
            has_analysis_recipe=analysis_recipe_path is not None,
        )
    recipe_path = None if analysis_recipe_path is None else Path(analysis_recipe_path)
    recipe = None
    if recipe_path is not None:
        recipe = _registered_recipe(AnalysisRecipe.read_yaml(recipe_path), recipe_path)
        if (
            draft_profile is not None
            and recipe.measurement_profile_fingerprint != draft_profile.fingerprint()
        ):
            raise ValueError("analysis recipe measurement profile does not match the draft profile")
        _validate_family_recipe_properties(family_payload, recipe)
    contract_path = None if validation_contract_path is None else Path(validation_contract_path)
    validation_sha256 = None
    if contract_path is not None:
        validation_snapshot = read_yaml(contract_path)
        validate_analysis_real_data_validation_contract(validation_snapshot)
        validation_sha256 = canonical_validation_contract_sha256(validation_snapshot)
    return {
        "analysis_recipe_path": stringify_path(recipe_path),
        "analysis_recipe": None if recipe is None else recipe.scientific_payload(),
        "analysis_recipe_fingerprint": None if recipe is None else recipe.fingerprint(),
        "validation_contract_path": stringify_path(contract_path),
        "validation_contract_sha256": validation_sha256,
        "analysis_families": family_payload,
    }


def _reviewed_analysis_families_payload(
    analyses_by_family: Mapping[str, AnalysisFamily] | None,
) -> dict[str, dict[str, object]]:
    if analyses_by_family is None:
        return {"primary_length": _default_analysis_family_payload(include_family_id=False)}
    if not isinstance(analyses_by_family, Mapping) or not analyses_by_family:
        raise ValueError("analysis_families must be a non-empty mapping")
    payload: dict[str, dict[str, object]] = {}
    for family_id, family in analyses_by_family.items():
        validated_id = require_text(family_id, "analysis_families family id")
        if not isinstance(family, AnalysisFamily):
            raise TypeError("analysis_families values must be AnalysisFamily values")
        payload[validated_id] = family.to_dict()
    return payload


def _reviewed_topology_disposition(
    *,
    study_design: StudyDesignRequest,
    samples: Mapping[str, Mapping[str, object]],
) -> TopologyDisposition:
    receipt_identity = fingerprint_payload(
        {
            "source": "reviewed_cohort_sidecar",
            "study_design": {
                "experimental_design": study_design.experimental_design,
                "biological_unit_modality": study_design.biological_unit_modality,
                "hierarchy": [level.to_dict() for level in study_design.hierarchy.levels],
                "randomization": study_design.randomization.to_dict(),
            },
            "sample_topology": {
                sample_id: {
                    "condition": metadata.get("condition"),
                    "biological_replicate_id": metadata.get("biological_replicate_id"),
                    "animal_id": metadata.get("animal_id"),
                    "organoid_id": metadata.get("organoid_id"),
                    "patient_line_id": metadata.get("patient_line_id"),
                    "well_id": metadata.get("well_id"),
                    "differentiation_batch_id": metadata.get("differentiation_batch_id"),
                }
                for sample_id, metadata in samples.items()
            },
        }
    )
    return TopologyDisposition(
        status="verified_independent",
        reason_code="reviewed_sidecar_source_declaration",
        inference_eligible=True,
        topology_receipt_semantic_sha256=receipt_identity,
    )


def _validate_family_recipe_properties(
    family_payload: Mapping[str, Mapping[str, object]],
    recipe: AnalysisRecipe,
) -> None:
    declared: list[str] = []
    for family_id, raw_family in family_payload.items():
        family = AnalysisFamily.from_dict(raw_family)
        for property_id in family.properties:
            if property_id in declared:
                raise ValueError(
                    f"analysis property {property_id!r} occurs in more than one family"
                )
            declared.append(property_id)
    expected = [binding.property_id for binding in recipe.endpoint_bindings]
    if set(declared) != set(expected):
        raise ValueError(
            "analysis family properties must exactly match the recipe endpoint bindings"
        )


def _registered_recipe(
    recipe: AnalysisRecipe,
    recipe_path: Path,
    *,
    evidence_root: Path | None = None,
) -> AnalysisRecipe:
    """Resolve a reported recipe against its evidence or return other recipes as read.

    With no explicit evidence root, reuse a matching registration or
    register the recipe against the ledger above its file. An explicit
    root binds the registration to the evidence at that location.
    """

    if recipe.release_status != "validated_reported":
        return recipe
    if evidence_root is None:
        try:
            registered = resolve_analysis_recipe(
                recipe.recipe_id,
                recipe.recipe_version,
            )
        except KeyError:
            pass
        else:
            if registered.recipe_fingerprint != recipe.recipe_fingerprint:
                raise ValueError(
                    "analysis recipe file does not match the registered validated recipe"
                )
            return registered
    resolved_evidence_root = (
        _recipe_evidence_root(recipe_path) if evidence_root is None else evidence_root
    )
    register_analysis_recipe(recipe, repo_root=resolved_evidence_root)
    return resolve_analysis_recipe(
        recipe.recipe_id,
        recipe.recipe_version,
        repo_root=resolved_evidence_root,
    )


def _recipe_evidence_root(recipe_path: Path) -> Path:
    resolved = recipe_path.resolve(strict=False)
    for candidate in (resolved.parent, *resolved.parents):
        if (candidate / "verification" / "analytical_contracts" / "ledger.yaml").is_file():
            return candidate
    raise ValueError(
        "validated analysis recipe must live beneath a repository containing its evidence ledger"
    )


def _package_acquisition_date_context(entry: DatasetEntry) -> dict[str, object]:
    try:
        package = load_sample_payload(entry.package_dir).package
    except (FileNotFoundError, OSError, ValueError):
        return {}
    if package.acquisition_date is None:
        return {}
    context: dict[str, object] = {
        "acquisition_date": package.acquisition_date,
    }
    if package.acquisition_date_source is not None:
        context["acquisition_date_source"] = package.acquisition_date_source
    if package.acquisition_date_source_recipe_id is not None:
        context["acquisition_date_source_recipe_id"] = package.acquisition_date_source_recipe_id
    return context


def _analysis_families_from_sidecar(raw: object) -> dict[str, AnalysisFamily]:
    payload = require_string_keyed_mapping(raw, "analysis_families")
    if not payload:
        raise ValueError("analysis_families must be a non-empty mapping")
    families: dict[str, AnalysisFamily] = {}
    for raw_family_id, raw_family in payload.items():
        family_id = require_text(raw_family_id, "analysis_families family id")
        family_payload = require_string_keyed_mapping(
            raw_family,
            f"analysis_families[{family_id!r}]",
        )
        _validate_allowed_keys(
            family_payload,
            _ANALYSIS_FAMILY_FIELDS - {"family_id"},
            f"analysis_families[{family_id!r}]",
        )
        families[family_id] = AnalysisFamily.from_dict(family_payload)
    return families


def _validated_contract_from_sidecar(
    sidecar: Mapping[str, object],
    sidecar_path: Path,
) -> tuple[Path | None, Mapping[str, object] | None]:
    raw_path = sidecar.get("validation_contract_path")
    expected_sha = sidecar.get("validation_contract_sha256")
    if raw_path is None:
        if expected_sha is not None:
            raise ValueError("validation contract hash requires a validation contract path")
        return None, None
    path = _resolve_sidecar_input_path(
        raw_path,
        sidecar_path,
        field_name="validation_contract_path",
    )
    payload = read_yaml(path)
    validate_analysis_real_data_validation_contract(payload)
    actual_sha = canonical_validation_contract_sha256(payload)
    if expected_sha != actual_sha:
        raise ValueError("validation contract file does not match the reviewed canonical hash")
    return path, payload


def _row_from_sidecar_sample(
    sample_id: str,
    package_dir: Path | None,
    metadata: Mapping[str, object],
    *,
    measurement_run_manifest_path: Path,
) -> CohortManifestRow:
    condition = metadata.get("condition")
    if condition is None:
        raise ValueError(f"condition is required for sample_id {sample_id!r}")
    return CohortManifestRow(
        sample_id=sample_id,
        package_dir=None if package_dir is None else package_dir.resolve(strict=False),
        measurement_run_manifest_path=measurement_run_manifest_path,
        condition=require_text(condition, f"samples[{sample_id!r}].condition"),
        biological_replicate_id=present_text_or_none(
            metadata.get("biological_replicate_id"), "biological_replicate_id"
        ),
        animal_id=present_text_or_none(metadata.get("animal_id"), "animal_id"),
        organoid_id=present_text_or_none(metadata.get("organoid_id"), "organoid_id"),
        patient_line_id=present_text_or_none(metadata.get("patient_line_id"), "patient_line_id"),
        well_id=present_text_or_none(metadata.get("well_id"), "well_id"),
        technical_replicate_id=_optional_int(metadata.get("technical_replicate_id")),
        microscope=present_text_or_none(metadata.get("microscope"), "microscope"),
        annotator=present_text_or_none(metadata.get("annotator"), "annotator"),
        batch_id=present_text_or_none(metadata.get("batch_id"), "batch_id"),
        cell_line=present_text_or_none(metadata.get("cell_line"), "cell_line"),
        differentiation_batch_id=present_text_or_none(
            metadata.get("differentiation_batch_id"), "differentiation_batch_id"
        ),
        reference_axis_deg=_optional_float(metadata.get("reference_axis_deg")),
        acquisition_timestamp_utc=None,
        condition_order=_optional_int(metadata.get("condition_order")),
        notes=present_text_or_none(metadata.get("notes"), "notes"),
    )


def _resolve_profile_path(raw_path: object, sidecar_path: Path) -> Path:
    return _resolve_sidecar_input_path(
        raw_path,
        sidecar_path,
        field_name="measurement_profile_path",
    )


def _resolve_analysis_recipe_path(
    raw_path: object,
    sidecar_path: Path,
) -> Path | None:
    if raw_path is None:
        return None
    return _resolve_sidecar_input_path(
        raw_path,
        sidecar_path,
        field_name="analysis_recipe_path",
    )


def _resolve_sidecar_input_path(
    raw_path: object,
    sidecar_path: Path,
    *,
    field_name: str,
) -> Path:
    path = Path(require_text(raw_path, field_name))
    if path.is_absolute():
        return path
    sidecar_relative = sidecar_path.parent / path
    if sidecar_relative.exists():
        return sidecar_relative
    cwd_relative = Path.cwd() / path
    if cwd_relative.exists():
        return cwd_relative
    return sidecar_relative


def _run_measurement_for_entry(
    entry: DatasetEntry,
    *,
    measure_dir: Path,
    final_dir: Path,
    profile_path: str | Path,
    force: bool,
    image_channel_index: int | None,
    measurement_timeout_seconds: float | None,
    cancellation_token: PreparationCancellationToken | None,
    termination_grace_seconds: float,
    progress_callback: Callable[[MeasurementRunProgress], None] | None,
    index: int,
    total: int,
) -> None:
    argv = [
        "--profile",
        str(profile_path),
        "--output",
        str(measure_dir),
    ]
    if force:
        argv.append("--force")
    if image_channel_index is not None:
        argv.extend(["--image-channel-index", str(image_channel_index)])
    argv.append(str(measure_dir))
    _emit_measurement_progress(
        progress_callback,
        phase="started",
        entry=entry,
        index=index,
        total=total,
        target_dir=final_dir,
    )
    try:
        completed = _run_measurement_command(
            argv,
            timeout_seconds=measurement_timeout_seconds,
            cancellation_token=cancellation_token,
            termination_grace_seconds=termination_grace_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "measurement run for sample_id "
            f"{entry.sample_id!r} timed out after "
            f"{_format_timeout_seconds(measurement_timeout_seconds)}"
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            "measurement run failed for sample_id "
            f"{entry.sample_id!r} with exit code {completed.returncode}"
            f"{_child_diagnostics(completed)}"
        )
    try:
        _verify_measurement_child_evidence(entry, measure_dir, profile_path)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"measurement producer evidence invalid for sample_id {entry.sample_id!r}: {exc}"
        ) from exc
    _emit_measurement_progress(
        progress_callback,
        phase="finished",
        entry=entry,
        index=index,
        total=total,
        target_dir=final_dir,
    )


def _verify_measurement_child_evidence(
    entry: DatasetEntry,
    measure_dir: Path,
    profile_path: str | Path,
) -> None:
    producer_path = measure_dir / MEASUREMENT_RUN_MANIFEST_FILENAME
    producer = MeasurementRunManifest.read_yaml(producer_path)
    expected_profile = MeasurementProfile.read_yaml(profile_path).fingerprint()
    if producer.measurement_profile_fingerprint != expected_profile:
        raise ValueError("measurement profile fingerprint mismatch")
    if tuple(sample.sample_id for sample in producer.samples) != (entry.sample_id,):
        raise ValueError("measurement producer sample identity mismatch")

    verified, detail, _availability = _inspect_package_availability(
        entry.sample_id,
        producer_path,
        measure_dir,
    )
    if not verified:
        raise ValueError(detail)


def _child_diagnostics(completed: subprocess.CompletedProcess[str]) -> str:
    """What the measurement child said before it failed.

    The measurement CLI reports most refusals by printing one line and
    exiting non-zero, so an exit code without the captured streams leaves a
    caller with only a number and a child to re-run by hand.
    """

    sections = [
        (label, text.strip())
        for label, text in (("stderr", completed.stderr), ("stdout", completed.stdout))
        if text and text.strip()
    ]
    if not sections:
        return "; the measurement child wrote nothing to stderr or stdout"
    return "".join(f"; {label}: {_truncated_stream(text)}" for label, text in sections)


def _truncated_stream(text: str, *, limit: int = 4000) -> str:
    """One captured stream, bounded so a verbose child cannot bury the cause."""

    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}... [{omitted} further characters omitted]"


def _run_measurement_command(
    argv: Sequence[str],
    *,
    timeout_seconds: float | None,
    cancellation_token: PreparationCancellationToken | None,
    termination_grace_seconds: float,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "ciliascope.cli.tools.measure", *argv]
    return _run_owned_process(
        command,
        timeout_seconds=timeout_seconds,
        cancellation_token=cancellation_token,
        termination_grace_seconds=termination_grace_seconds,
    )


def _run_owned_process(
    command: Sequence[str],
    *,
    timeout_seconds: float | None,
    cancellation_token: PreparationCancellationToken | None,
    termination_grace_seconds: float,
) -> subprocess.CompletedProcess[str]:
    """Own one child process, polling promptly for timeout or cancellation."""

    if cancellation_token is not None and cancellation_token.is_cancelled():
        raise PreparationCancelledError("cohort preparation was cancelled")
    started_at = time.monotonic()
    deadline = None if timeout_seconds is None else started_at + timeout_seconds
    process = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=with_child_source_roots(os.environ.copy()),
    )
    child_drained = False
    try:
        while True:
            now = time.monotonic()
            cancelled_at = None if cancellation_token is None else cancellation_token.cancelled_at
            timed_out = deadline is not None and now >= deadline
            cancelled = cancelled_at is not None and cancelled_at <= now
            if timed_out or cancelled:
                if timed_out and (cancelled_at is None or deadline <= cancelled_at):
                    reason = "timeout"
                else:
                    reason = "cancelled"
                stdout, stderr = _terminate_and_drain_process(
                    process,
                    termination_grace_seconds=termination_grace_seconds,
                )
                child_drained = True
                if reason == "cancelled":
                    raise PreparationCancelledError(
                        "cohort preparation was cancelled",
                        stdout=stdout,
                        stderr=stderr,
                    )
                raise subprocess.TimeoutExpired(
                    cmd=list(command),
                    timeout=timeout_seconds,
                    output=stdout,
                    stderr=stderr,
                )
            wait_seconds = 0.1
            if deadline is not None:
                wait_seconds = max(0.001, min(wait_seconds, deadline - now))
            try:
                stdout, stderr = process.communicate(timeout=wait_seconds)
            except subprocess.TimeoutExpired:
                continue
            return subprocess.CompletedProcess(
                args=list(command),
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
            )
    except BaseException:
        if not child_drained:
            _terminate_and_drain_process(
                process,
                termination_grace_seconds=termination_grace_seconds,
            )
        raise


def _terminate_and_drain_process(
    process,
    *,
    termination_grace_seconds: float,
) -> tuple[str, str]:
    process.terminate()
    try:
        return process.communicate(timeout=termination_grace_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.communicate()


def _remove_known_measurement_outputs(package_dir: Path) -> None:
    filenames = (*MEASUREMENT_OUTPUT_FILENAMES, MEASUREMENT_RUN_MANIFEST_FILENAME)
    for filename in filenames:
        path = package_dir / filename
        if path.exists():
            path.unlink()


def _require_package_payload_copy_integrity(source_dir: Path, copied_dir: Path) -> None:
    source_package = load_sample_package(source_dir)
    copied_package = load_sample_package(copied_dir)
    if copied_package.payload_path != source_package.payload_path:
        raise ValueError("package payload copy failed integrity verification")
    require_tree_copy_integrity(
        source_dir / source_package.payload_path,
        copied_dir / copied_package.payload_path,
        context="package payload copy",
    )


def _package_copy_target_dir(entry: DatasetEntry, output_root: Path) -> Path:
    return output_root.resolve(strict=False) / _safe_sample_dir_name(entry.sample_id)


def _validate_package_copy_destination(
    entry: DatasetEntry,
    source_dir: Path,
    target_dir: Path,
    *,
    force: bool,
) -> None:
    if target_dir.resolve(strict=False) == source_dir:
        raise ValueError(
            f"package copy target for sample_id {entry.sample_id!r} would target "
            "the source package; choose a separate measured package root"
        )
    if not target_dir.exists():
        return
    _validate_existing_package_copy(entry, source_dir, target_dir)
    if not force and measurement_output_files_exist(target_dir):
        raise ValueError(
            f"measurement output already exists under {target_dir}; pass force=True "
            "to replace measured package copies"
        )


def _emit_measurement_progress(
    callback: Callable[[MeasurementRunProgress], None] | None,
    *,
    phase: str,
    entry: DatasetEntry,
    index: int,
    total: int,
    target_dir: Path,
) -> None:
    if callback is None:
        return
    callback(
        MeasurementRunProgress(
            phase=phase,
            sample_id=entry.sample_id,
            index=index,
            total=total,
            package_dir=target_dir,
        )
    )


def _format_timeout_seconds(timeout_seconds: float | None) -> str:
    if timeout_seconds is None:
        return "the configured timeout"
    return f"{timeout_seconds:g} seconds"


def _validated_source_package_dir(entry: DatasetEntry) -> Path:
    source_dir = entry.package_dir.resolve(strict=True)
    source_payload = load_sample_payload(source_dir)
    _require_dataset_entry_matches_package(entry, source_payload.package, source_dir)
    return source_dir


def _require_dataset_entry_matches_package(
    entry: DatasetEntry,
    package: object,
    source_dir: Path,
) -> None:
    expected_manifest_path = source_dir / "sample.yaml"
    expected_payload_path = source_dir / Path(package.payload_path)
    _require_dataset_entry_value(
        entry,
        "manifest_path",
        entry.manifest_path.resolve(strict=False),
        expected_manifest_path.resolve(strict=False),
    )
    _require_dataset_entry_value(
        entry,
        "payload_path",
        entry.payload_path.resolve(strict=False),
        expected_payload_path.resolve(strict=False),
    )
    _require_dataset_entry_value(entry, "sample_id", entry.sample_id, package.sample_id)
    _require_dataset_entry_value(
        entry,
        "payload_fingerprint",
        entry.payload_fingerprint,
        package.payload_fingerprint,
    )
    # Older received manifests may carry sample_fingerprint values computed by
    # an earlier package-fingerprint algorithm. The explicit fields below are
    # the stable package metadata needed to guard the bridge.
    _require_dataset_entry_value(
        entry,
        "pixel_size_um",
        float(entry.pixel_size_um),
        float(package.pixel_size_um),
    )
    _require_dataset_entry_value(
        entry,
        "pixel_size_um_source",
        entry.pixel_size_um_source,
        package.pixel_size_um_source,
    )
    _require_dataset_entry_value(entry, "annotator", entry.annotator, package.annotator)
    _require_dataset_entry_value(entry, "slide_id", entry.slide_id, package.slide_id)
    _require_dataset_entry_value(
        entry,
        "mask_schema",
        entry.mask_schema,
        package.mask_schema,
    )
    _require_dataset_entry_value(
        entry,
        "pixel_size_um_cross_checked_sources",
        tuple(entry.pixel_size_um_cross_checked_sources),
        tuple(package.pixel_size_um_cross_checked_sources),
    )
    _require_dataset_entry_value(
        entry,
        "pixel_size_um_cross_check_drift_warning_absolute_um_per_px",
        entry.pixel_size_um_cross_check_drift_warning_absolute_um_per_px,
        package.pixel_size_um_cross_check_drift_warning_absolute_um_per_px,
    )
    _require_dataset_entry_value(
        entry,
        "pixel_size_um_cross_checked_stated_um_per_px",
        dict(entry.pixel_size_um_cross_checked_stated_um_per_px),
        dict(package.pixel_size_um_cross_checked_stated_um_per_px),
    )
    _require_dataset_entry_value(
        entry,
        "pixel_size_um_stated_by_channel",
        {
            int(channel): dict(stated)
            for channel, stated in entry.pixel_size_um_stated_by_channel.items()
        },
        {
            int(channel): dict(stated)
            for channel, stated in package.pixel_size_um_stated_by_channel.items()
        },
    )


def _require_dataset_entry_value(
    entry: DatasetEntry,
    field_name: str,
    recorded: object,
    current: object,
) -> None:
    if recorded != current:
        raise ValueError(
            f"dataset manifest {field_name} for sample_id {entry.sample_id!r} "
            "does not match the current source package"
        )


def _validate_existing_package_copy(
    entry: DatasetEntry,
    source_dir: Path,
    target_dir: Path,
) -> None:
    source_payload = load_sample_payload(source_dir)
    target_payload = load_sample_payload(target_dir)
    if target_payload.package.sample_id != entry.sample_id:
        raise ValueError(
            f"existing measured package copy {target_dir} has sample_id "
            f"{target_payload.package.sample_id!r}, expected {entry.sample_id!r}"
        )
    source_fingerprint = source_payload.package.payload_fingerprint
    target_fingerprint = target_payload.package.payload_fingerprint
    if (
        target_fingerprint == source_fingerprint
        and target_payload.package.fingerprint() == source_payload.package.fingerprint()
    ):
        return
    if _is_existing_measured_copy(source_payload.package, target_payload.package, target_dir):
        return
    if source_fingerprint != entry.payload_fingerprint:
        raise ValueError(
            f"dataset manifest payload for sample_id {entry.sample_id!r} "
            "does not match the current source package"
        )
    else:
        raise ValueError(
            f"existing measured package copy {target_dir} does not match "
            f"source payload or package metadata for sample_id {entry.sample_id!r}"
        )


def _is_existing_measured_copy(
    source_package: object,
    target_package: object,
    target_dir: Path,
) -> bool:
    if source_package.cilium_polylines or not target_package.cilium_polylines:
        return False
    if _package_fingerprint_without_cilium_polylines(
        source_package
    ) != _package_fingerprint_without_cilium_polylines(target_package):
        return False
    return _per_cilium_csv_matches_package(target_dir, target_package)


def _package_fingerprint_without_cilium_polylines(package: object) -> str:
    return replace(package, cilium_polylines=()).fingerprint()


def _per_cilium_csv_matches_package(target_dir: Path, package: object) -> bool:
    csv_path = target_dir / "per_cilium.csv"
    if not csv_path.exists():
        return False
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = tuple(reader)
    if not rows:
        return False
    return all(
        row.get("sample_id") == package.sample_id
        and row.get("sample_package_fingerprint") == package.fingerprint()
        and row.get("sample_payload_fingerprint") == package.payload_fingerprint
        for row in rows
    )


def _write_measured_dataset_manifest(
    source_entries: Sequence[DatasetEntry],
    measured_package_dirs: Sequence[Path],
    output_root: Path,
    source_manifests: Sequence[DatasetManifest],
    *,
    manifest_path: Path | None = None,
    serialization_root: Path | None = None,
) -> Path:
    output_root = output_root.resolve(strict=False)
    entries: list[DatasetEntry] = []
    for source_entry, measured_dir in zip(source_entries, measured_package_dirs, strict=True):
        measured_dir = measured_dir.resolve(strict=True)
        package_payload = load_sample_payload(measured_dir)
        package = package_payload.package
        if package.sample_id != source_entry.sample_id:
            raise ValueError(
                f"measured package {measured_dir} has sample_id "
                f"{package.sample_id!r}, expected {source_entry.sample_id!r}"
            )
        entries.append(
            DatasetEntry.from_sample_package(
                package,
                package_dir=measured_dir,
                payload_fingerprint=current_payload_fingerprint(measured_dir),
                image_key=image_key_of(package_payload.image),
                metadata=SampleMetadataEntry(
                    sample_id=source_entry.sample_id,
                    microscope=source_entry.microscope,
                    protocol=source_entry.protocol,
                    cell_line=source_entry.cell_line,
                    extra=dict(source_entry.extra),
                ),
            )
        )
    dataset_id = "+".join(manifest.dataset_id for manifest in source_manifests)
    measured_manifest = DatasetManifest(
        dataset_id=f"{dataset_id}-measured",
        entries=entries,
        named_by=NAMED_BY_IMAGE_KEY,
        root_dir=output_root,
    )
    target_path = output_root / "dataset.yaml" if manifest_path is None else manifest_path
    relative_root = output_root if serialization_root is None else serialization_root
    write_yaml(target_path, measured_manifest.to_dict(relative_to=relative_root))
    return target_path


def _safe_sample_dir_name(sample_id: str) -> str:
    sample_path = Path(sample_id)
    if (
        sample_path.is_absolute()
        or sample_path.drive
        or len(sample_path.parts) != 1
        or sample_id in {".", ".."}
    ):
        raise ValueError(f"sample_id {sample_id!r} is not safe for an output directory")
    return sample_id


def _validate_allowed_keys(
    payload: Mapping[str, object],
    allowed: frozenset[str],
    field_name: str,
) -> None:
    unknown = sorted(str(key) for key in payload if key not in allowed)
    if unknown:
        raise ValueError(f"{field_name} contains unknown field(s): {', '.join(unknown)}")


def _sidecar_or_default_text(
    sidecar_sample: Mapping[str, object],
    defaults: Mapping[str, object],
    field_name: str,
) -> str | None:
    if field_name in sidecar_sample:
        return present_text_or_none(sidecar_sample.get(field_name), field_name)
    return present_text_or_none(defaults.get(field_name), field_name)


def _sidecar_or_default_int(
    sidecar_sample: Mapping[str, object],
    defaults: Mapping[str, object],
    field_name: str,
) -> int | None:
    if field_name in sidecar_sample:
        return _optional_int(sidecar_sample.get(field_name))
    return _optional_int(defaults.get(field_name))


def _required_nonblank_text(value: object, field_name: str) -> str:
    text = require_text(value, field_name).strip()
    if not text:
        raise ValueError(f"{field_name} is required")
    return text


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"optional integer must be an int, got {type(value).__name__}")
    return value


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"optional float must be numeric, got {type(value).__name__}")
    return float(value)
