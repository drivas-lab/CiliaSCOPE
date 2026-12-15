"""Run the declared analysis steps of a cohort manifest into a new run directory.

A run optionally honours a pre-registration: then every pinned digest (cohort
manifest, analysis plan, per-sample tables and annotation sessions), the
sample set and the CiliaSCOPE version must match what is about to run, and a
confirmatory analysis family cannot run without one. The canonical and
multi-group family runners load the verified cohort for each endpoint and
hand it to the analysis service.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import ciliascope
from ciliascope.analysis.manifest_run.analysis_step import (
    STEP_REGISTRY,
    AnalysisStep,
    dispatch_analysis_step,
)
from ciliascope.analysis.cohort_loader import CohortLoader
from ciliascope.analysis.multigroup import MultiGroupAnalysisSpecification
from ciliascope.analysis.manifest_run.pre_registration import (
    PreRegistrationRecord,
    require_annotation_session_package_dir,
    validate_pre_registration_record_against_manifest,
)
from ciliascope.analysis.service import (
    CanonicalAnalysisRun,
    MultiGroupAnalysisRun,
    run_canonical_analysis,
    run_multigroup_analysis,
    topology_refusal_for_manifest,
)
from ciliascope.analysis.specification import CanonicalAnalysisSpecification
from ciliascope.hashing import sha256_of_file
from ciliascope.io.atomic import atomic_write_bytes
from ciliascope.io.yaml_files import (
    read_yaml,
    read_yaml_bytes,
    write_yaml,
)
from ciliascope.contracts.validators import require_sha256, require_text
from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity

_DIR_NAMES = ("tables", "figures", "captions")
_PER_CILIUM_CSV = "per_cilium.csv"
_ANALYSIS_PLAN_YAML = "analysis_plan.yaml"
_ANNOTATION_SESSION_YAML = "blinded_annotation_session.yaml"


@dataclass(frozen=True)
class AnalysisRunResult:
    """Result metadata for one completed cohort analysis run.

    Attributes
    ----------
    run_dir : Path
        ``<output_dir>/<analysis_run_id>``.
    analysis_run_id : str
        Name of the run directory.
    ciliascope_version : str | None
        ``ciliascope.provenance_version`` of the code that ran the analysis.
    step_results : tuple[dict[str, object], ...]
        Each step's returned mapping, in step order.
    analysis_run_payload : dict[str, object]
        The content written to ``analysis_run.yaml``.
    """

    run_dir: Path
    analysis_run_id: str
    ciliascope_version: str | None
    """``ciliascope.provenance_version`` of the code that ran the analysis;
    ``None`` when that code names no version."""
    step_results: tuple[dict[str, object], ...]
    analysis_run_payload: dict[str, object]


def run_canonical_family(
    manifest: CohortManifest,
    specification: CanonicalAnalysisSpecification,
    *,
    loader: CohortLoader | None = None,
    analysis_recipe_fingerprint: str | None = None,
) -> CanonicalAnalysisRun:
    """Load the verified cohort of each endpoint and run one canonical family.

    Parameters
    ----------
    manifest : CohortManifest
        The cohort.
    specification : CanonicalAnalysisSpecification
        Endpoints, two-group design, comparison family and confidence level.
    loader : CohortLoader | None, optional
        Loader to use; ``None`` makes a new ``CohortLoader``.
    analysis_recipe_fingerprint : str | None, optional
        Recorded on the returned run.

    Returns
    -------
    CanonicalAnalysisRun
        The result of ``run_canonical_analysis``, or, when
        ``topology_refusal_for_manifest`` refuses the manifest's topology,
        that refusal without loading any cohort; either way carrying
        `analysis_recipe_fingerprint`.

    Raises
    ------
    TypeError
        If `manifest` or `specification` has the wrong type.
    RuntimeError
        If the topology check returns a run of another type.
    """

    if not isinstance(manifest, CohortManifest):
        raise TypeError("manifest must be a CohortManifest")
    if not isinstance(specification, CanonicalAnalysisSpecification):
        raise TypeError("specification must be a CanonicalAnalysisSpecification")
    topology_refusal = topology_refusal_for_manifest(manifest, specification)
    if topology_refusal is not None:
        if not isinstance(topology_refusal, CanonicalAnalysisRun):
            raise RuntimeError("canonical topology admission returned the wrong run type")
        return replace(
            topology_refusal,
            analysis_recipe_fingerprint=analysis_recipe_fingerprint,
        )
    cohort_loader = loader or CohortLoader()
    cohorts = {
        endpoint.endpoint_id: cohort_loader.load_verified(
            manifest,
            endpoint.endpoint_request,
        )
        for endpoint in specification.endpoints
    }
    return replace(
        run_canonical_analysis(cohorts, specification),
        analysis_recipe_fingerprint=analysis_recipe_fingerprint,
    )


def run_multigroup_family(
    manifest: CohortManifest,
    specification: MultiGroupAnalysisSpecification,
    *,
    loader: CohortLoader | None = None,
    analysis_recipe_fingerprint: str | None = None,
) -> MultiGroupAnalysisRun:
    """Load the verified cohort of one endpoint and run one multi-group family.

    Parameters
    ----------
    manifest : CohortManifest
        The cohort.
    specification : MultiGroupAnalysisSpecification
        Endpoint, groups and planned contrast family.
    loader : CohortLoader | None, optional
        Loader to use; ``None`` makes a new ``CohortLoader``.
    analysis_recipe_fingerprint : str | None, optional
        Recorded on the returned run.

    Returns
    -------
    MultiGroupAnalysisRun
        The result of ``run_multigroup_analysis``, or the topology refusal of
        ``topology_refusal_for_manifest`` without loading the cohort; either
        way carrying `analysis_recipe_fingerprint`.

    Raises
    ------
    TypeError
        If `manifest` or `specification` has the wrong type.
    RuntimeError
        If the topology check returns a run of another type.
    """

    if not isinstance(manifest, CohortManifest):
        raise TypeError("manifest must be a CohortManifest")
    if not isinstance(specification, MultiGroupAnalysisSpecification):
        raise TypeError("specification must be a MultiGroupAnalysisSpecification")
    topology_refusal = topology_refusal_for_manifest(manifest, specification)
    if topology_refusal is not None:
        if not isinstance(topology_refusal, MultiGroupAnalysisRun):
            raise RuntimeError("multi-group topology admission returned the wrong run type")
        return replace(
            topology_refusal,
            analysis_recipe_fingerprint=analysis_recipe_fingerprint,
        )
    cohort_loader = loader or CohortLoader()
    cohort = cohort_loader.load_verified(
        manifest,
        specification.endpoint.endpoint_request,
    )
    return replace(
        run_multigroup_analysis(cohort, specification),
        analysis_recipe_fingerprint=analysis_recipe_fingerprint,
    )


def run(
    manifest: CohortManifest,
    steps: Sequence[AnalysisStep],
    *,
    output_dir: str | Path,
    analysis_run_id: str = "analysis_run",
    pre_registration_path: str | Path | None = None,
    analysis_plan_path: str | Path | None = None,
    annotator_ids: Sequence[str] | None = None,
) -> AnalysisRunResult:
    """Run steps in order in a new analysis directory. Allow one comparison per family
    and no pointwise profiles. A failed step leaves its partial output.

    Confirmatory families require pre-registration and a plan. Before creating
    output, check the recorded version, cohort fingerprint, sample IDs and
    acquisition times, table and annotation digests, annotator identities, plan
    digest and exact step specifications. Archive the manifest, registration and plan
    with the run.
    """

    if not isinstance(manifest, CohortManifest):
        raise TypeError("manifest must be a CohortManifest")
    _refuse_unsupported_analysis_shapes(manifest)
    step_tuple = _validated_steps(steps)
    _validate_comparison_family_steps(step_tuple)
    run_id = _validated_run_id(analysis_run_id)
    archive_metadata = _validated_archive_metadata(
        manifest,
        steps=step_tuple,
        pre_registration_path=pre_registration_path,
        analysis_plan_path=analysis_plan_path,
        annotator_ids=annotator_ids,
    )
    output_root = Path(output_dir)
    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"analysis run directory already exists: {run_dir}")

    output_root.mkdir(parents=True, exist_ok=True)
    for directory_name in _DIR_NAMES:
        (run_dir / directory_name).mkdir(parents=True, exist_ok=False)
    if archive_metadata is not None:
        _write_archived_inputs(run_dir, manifest, archive_metadata)

    context = {
        "manifest": manifest,
        "run_dir": run_dir,
        "tables_dir": run_dir / "tables",
        "figures_dir": run_dir / "figures",
        "captions_dir": run_dir / "captions",
    }
    step_results: list[dict[str, object]] = []
    analyses: list[dict[str, object]] = []
    for step in step_tuple:
        result = dispatch_analysis_step(step, context)
        result_payload = _require_step_result_mapping(result, step.step_id)
        step_results.append(result_payload)
        analyses.append({"step_id": step.step_id, "result": result_payload})

    payload = _analysis_run_payload(
        manifest,
        analysis_run_id=run_id,
        analyses=analyses,
        archive_metadata=archive_metadata,
    )
    write_yaml(run_dir / "analysis_run.yaml", payload)
    return AnalysisRunResult(
        run_dir=run_dir,
        analysis_run_id=run_id,
        ciliascope_version=ciliascope.provenance_version,
        step_results=tuple(step_results),
        analysis_run_payload=payload,
    )


def _refuse_confirmatory_without_pre_registration(manifest: CohortManifest) -> None:
    confirmatory = sorted(
        family_id
        for family_id, family in manifest.analyses_by_family.items()
        if family.analysis_intent == "confirmatory"
    )
    if confirmatory:
        raise ValueError(
            "a confirmatory analysis family requires a pre-registration: "
            f"{confirmatory}; supply pre_registration_path, analysis_plan_path, and "
            "annotator_ids to run a confirmatory analysis"
        )


def _refuse_unsupported_analysis_shapes(manifest: CohortManifest) -> None:
    pointwise = sorted(
        family_id
        for family_id, family in manifest.analyses_by_family.items()
        if family.analysis_shape == "pointwise_profile"
    )
    if pointwise:
        raise NotImplementedError(
            "pointwise_profile analysis families are not yet executable: "
            f"{pointwise}; a per-coordinate profile comparison step is not available"
        )


def _validated_steps(steps: Sequence[AnalysisStep]) -> tuple[AnalysisStep, ...]:
    if not isinstance(steps, Sequence):
        raise TypeError("steps must be a sequence")
    step_tuple = tuple(steps)
    if not step_tuple:
        raise ValueError("steps must be non-empty")
    for step in step_tuple:
        if not isinstance(step, AnalysisStep):
            raise TypeError("steps must contain AnalysisStep values")
        require_text(step.step_id, "step_id")
    step_ids = [step.step_id for step in step_tuple]
    if len(set(step_ids)) != len(step_ids):
        raise ValueError("steps must have unique step_id values")
    return step_tuple


def _validated_run_id(analysis_run_id: str) -> str:
    run_id = require_text(analysis_run_id, "analysis_run_id")
    if Path(run_id).name != run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise ValueError("analysis_run_id must be a directory name, not a path")
    return run_id


def _validate_comparison_family_steps(steps: tuple[AnalysisStep, ...]) -> None:
    seen_families: set[str] = set()
    for step in steps:
        if _registered_step_kind_or_none(step) != "comparison":
            continue
        analysis_family_id = getattr(step, "analysis_family_id", None)
        if not isinstance(analysis_family_id, str):
            raise TypeError("comparison step must expose an analysis_family_id")
        if analysis_family_id in seen_families:
            raise ValueError("run accepts at most one comparison step per analysis family")
        seen_families.add(analysis_family_id)


def _registered_step_kind_or_none(step: AnalysisStep) -> str | None:
    for kind, step_class in STEP_REGISTRY.items():
        if isinstance(step, step_class):
            return kind
    return None


def _validated_archive_metadata(
    manifest: CohortManifest,
    *,
    steps: tuple[AnalysisStep, ...],
    pre_registration_path: str | Path | None,
    analysis_plan_path: str | Path | None,
    annotator_ids: Sequence[str] | None,
) -> dict[str, object] | None:
    if pre_registration_path is None:
        if analysis_plan_path is not None:
            raise ValueError(
                "pre_registration_path is required when analysis_plan_path is supplied"
            )
        if annotator_ids is not None:
            raise ValueError("pre_registration_path is required when annotator_ids is supplied")
        _refuse_confirmatory_without_pre_registration(manifest)
        return None
    if analysis_plan_path is None:
        raise ValueError("analysis_plan_path is required when pre_registration_path is supplied")

    path = Path(pre_registration_path)
    if not path.is_file():
        raise FileNotFoundError(f"pre_registration_path not found: {path}")
    pre_registration_bytes = path.read_bytes()
    pre_registration = PreRegistrationRecord.from_dict(
        read_yaml_bytes(pre_registration_bytes, source=path)
    )
    validate_pre_registration_record_against_manifest(pre_registration, manifest)
    running_version = ciliascope.provenance_version
    if running_version is None:
        raise ValueError(
            "a pre-registered analysis cannot run from a ciliascope source checkout "
            "with no built version; the analysis must run on the pre-registered "
            f"version {pre_registration.ciliascope_version!r}"
        )
    if pre_registration.ciliascope_version != running_version:
        raise ValueError(
            "pre_registration ciliascope_version must match the running package version "
            f"{running_version!r}; the analysis must run on the pre-registered version"
        )
    if pre_registration.cohort_name != manifest.cohort_name:
        raise ValueError("pre_registration cohort_name must match the cohort manifest")
    declared_manifest_sha = require_sha256(
        pre_registration.manifest_sha256,
        "pre_registration manifest_sha256",
    )
    if declared_manifest_sha != manifest.fingerprint():
        raise ValueError("pre_registration manifest_sha256 must match the cohort manifest")
    manifest_sample_ids = {row.sample_id for row in manifest.samples}
    pre_registration_sample_ids = {sample.sample_id for sample in pre_registration.samples}
    if pre_registration_sample_ids != manifest_sample_ids:
        raise ValueError("pre_registration samples must match the cohort manifest")
    _validate_pre_registration_sample_artifacts(manifest, pre_registration)
    plan_path, plan_bytes = _validated_analysis_plan(
        analysis_plan_path,
        expected_sha256=pre_registration.plan_sha256,
        steps=steps,
    )
    observed_annotators = _annotator_ids_from_pinned_sessions(manifest)
    if annotator_ids is not None:
        declared_annotators = _validated_annotator_ids(annotator_ids)
        if set(declared_annotators) != set(observed_annotators):
            raise ValueError("annotator_ids must match pinned annotation-session provenance")
    return {
        "pre_registration_path": path,
        "pre_registration_bytes": pre_registration_bytes,
        "pre_registration_sha256": hashlib.sha256(pre_registration_bytes).hexdigest(),
        "analysis_plan_path": plan_path,
        "analysis_plan_bytes": plan_bytes,
        "plan_sha256": pre_registration.plan_sha256,
        "annotator_ids": list(observed_annotators),
    }


def _write_archived_inputs(
    run_dir: Path,
    manifest: CohortManifest,
    archive_metadata: Mapping[str, object],
) -> None:
    write_yaml(run_dir / "cohort_manifest.yaml", manifest.to_dict())
    pre_registration_bytes = archive_metadata["pre_registration_bytes"]
    if not isinstance(pre_registration_bytes, bytes):
        raise TypeError("pre_registration_bytes must be bytes")
    atomic_write_bytes(run_dir / "pre_registration.yaml", pre_registration_bytes)
    analysis_plan_bytes = archive_metadata["analysis_plan_bytes"]
    if not isinstance(analysis_plan_bytes, bytes):
        raise TypeError("analysis_plan_bytes must be bytes")
    atomic_write_bytes(run_dir / _ANALYSIS_PLAN_YAML, analysis_plan_bytes)


def _validate_pre_registration_sample_artifacts(
    manifest: CohortManifest,
    pre_registration: PreRegistrationRecord,
) -> None:
    signatures = {signature.sample_id: signature for signature in pre_registration.samples}
    rows = {row.sample_id: row for row in manifest.samples}
    for sample_id in sorted(rows):
        row = rows[sample_id]
        signature = signatures[sample_id]
        if row.acquisition_timestamp_utc != signature.acquisition_timestamp_utc:
            raise ValueError(
                "pre_registration acquisition_timestamp_utc must match the cohort manifest"
            )
        tables_dir = Path(row.measurement_run_manifest_path).parent
        _require_matching_sha256(
            tables_dir / _PER_CILIUM_CSV,
            signature.per_cilium_csv_sha256,
            _PER_CILIUM_CSV,
        )
        _require_matching_sha256(
            require_annotation_session_package_dir(row) / _ANNOTATION_SESSION_YAML,
            signature.annotation_session_sha256,
            _ANNOTATION_SESSION_YAML,
        )


def _require_matching_sha256(path: Path, expected: str, field_name: str) -> None:
    require_sha256(expected, field_name)
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} not found: {path}")
    observed = sha256_of_file(path)
    if observed != expected:
        raise ValueError(f"{field_name} SHA256 does not match pre_registration.yaml")


def _validated_analysis_plan(
    analysis_plan_path: str | Path,
    *,
    expected_sha256: str,
    steps: tuple[AnalysisStep, ...],
) -> tuple[Path, bytes]:
    require_sha256(expected_sha256, "plan_sha256")
    path = Path(analysis_plan_path)
    if not path.is_file():
        raise FileNotFoundError(f"analysis_plan_path not found: {path}")
    plan_bytes = path.read_bytes()
    observed_sha = hashlib.sha256(plan_bytes).hexdigest()
    if observed_sha != expected_sha256:
        raise ValueError("analysis_plan_path SHA256 does not match pre_registration.yaml")
    payload = read_yaml_bytes(plan_bytes, source=path)
    if not isinstance(payload, Mapping):
        raise TypeError("analysis plan must be a mapping")
    _validate_analysis_plan_keys(payload)
    _validate_plan_steps(payload.get("steps"), steps)
    return path, plan_bytes


def _validate_analysis_plan_keys(payload: Mapping[object, object]) -> None:
    unexpected: list[str] = []
    for key in payload:
        if not isinstance(key, str):
            raise TypeError("analysis plan keys must be strings")
        if key != "steps":
            unexpected.append(key)
    if unexpected:
        raise ValueError(f"unexpected analysis plan fields: {sorted(unexpected)}")


def _validate_plan_steps(value: object, steps: tuple[AnalysisStep, ...]) -> None:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("analysis plan steps must be a sequence")
    plan_steps = tuple(value)
    if len(plan_steps) != len(steps):
        raise ValueError("analysis plan steps must match executed steps")
    for index, (plan_step, executed_step) in enumerate(zip(plan_steps, steps, strict=True)):
        if not isinstance(plan_step, Mapping):
            raise TypeError(f"analysis plan steps[{index}] must be a complete step mapping")
        _validate_plan_step_mapping(plan_step, executed_step, index)


def _validate_plan_step_mapping(
    plan_step: Mapping[object, object],
    executed_step: AnalysisStep,
    index: int,
) -> None:
    expected_keys = _complete_step_keys(executed_step)
    observed_keys: set[str] = set()
    for key in plan_step:
        if not isinstance(key, str):
            raise TypeError(f"analysis plan steps[{index}] keys must be strings")
        observed_keys.add(key)
    if observed_keys != expected_keys:
        raise ValueError(f"analysis plan steps[{index}] must be a complete step spec")
    step_id = plan_step["step_id"]
    if step_id != executed_step.step_id:
        raise ValueError(f"analysis plan steps[{index}] step_id must match executed step")
    kind = plan_step["kind"]
    if kind != _step_kind(executed_step):
        raise ValueError(f"analysis plan steps[{index}] kind must match executed step")
    for key, expected in plan_step.items():
        if key in {"step_id", "kind"}:
            continue
        observed = _normalize_plan_value(getattr(executed_step, key))
        if _normalize_plan_value(expected) != observed:
            raise ValueError(f"analysis plan steps[{index}] field {key!r} must match executed step")


def _complete_step_keys(step: AnalysisStep) -> set[str]:
    if not is_dataclass(step):
        raise TypeError("pre-registered analysis steps must be dataclass instances")
    return {"kind"} | {field.name for field in fields(step)}


def _step_kind(step: AnalysisStep) -> str:
    for kind, step_class in STEP_REGISTRY.items():
        if isinstance(step, step_class):
            return kind
    raise ValueError(f"analysis step {step.step_id!r} is not registered")


def _normalize_plan_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_normalize_plan_value(item) for item in value]
    if isinstance(value, list):
        return [_normalize_plan_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalize_plan_value(item) for key, item in value.items()}
    return value


def _require_step_result_mapping(
    result: object,
    step_id: str,
) -> dict[str, object]:
    if not isinstance(result, Mapping):
        raise TypeError(f"analysis step {step_id!r} must return a mapping")
    payload: dict[str, object] = {}
    for key, value in result.items():
        if not isinstance(key, str) or not key.strip():
            raise TypeError(f"analysis step {step_id!r} returned a non-string key")
        _require_yaml_safe(value, f"analysis step {step_id!r} result {key!r}")
        payload[key] = value
    return payload


def _require_yaml_safe(value: object, field_name: str) -> None:
    if value is None or isinstance(value, str | bool | int | float):
        return
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _require_yaml_safe(item, f"{field_name}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise TypeError(f"{field_name} contains a non-string YAML key")
            _require_yaml_safe(item, f"{field_name}.{key}")
        return
    raise TypeError(f"{field_name} must contain only YAML-safe scalar/list/mapping values")


def _analysis_run_payload(
    manifest: CohortManifest,
    *,
    analysis_run_id: str,
    analyses: list[dict[str, object]],
    archive_metadata: Mapping[str, object] | None,
) -> dict[str, object]:
    manifest_payload = manifest.to_dict()
    payload: dict[str, object] = {
        "analysis_run_id": analysis_run_id,
        "cohort_name": manifest.cohort_name,
        "experimental_design": manifest.experimental_design,
        "biological_unit_modality": manifest.biological_unit_modality,
        "hierarchy": manifest_payload["hierarchy"],
        "randomization": manifest_payload["randomization"],
        "manifest_sha256": manifest.fingerprint(),
        "manifest_schema_version": manifest.manifest_schema_version,
        "analyses_by_family": {
            family_id: family.to_dict() for family_id, family in manifest.analyses_by_family.items()
        },
        "ciliascope_version": ciliascope.provenance_version,
        "analyses": analyses,
    }
    if archive_metadata is not None:
        payload["pre_registration_sha256"] = archive_metadata["pre_registration_sha256"]
        payload["plan_sha256"] = archive_metadata["plan_sha256"]
        payload["annotator_ids"] = archive_metadata["annotator_ids"]
    return payload


def _validated_annotator_ids(value: object) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("annotator_ids must be a non-empty sequence")
    annotator_ids = tuple(require_text(item, "annotator_ids") for item in value)
    if not annotator_ids:
        raise ValueError("annotator_ids must be non-empty")
    if len(set(annotator_ids)) != len(annotator_ids):
        raise ValueError("annotator_ids must be unique")
    return annotator_ids


def _annotator_ids_from_pinned_sessions(manifest: CohortManifest) -> tuple[str, ...]:
    annotator_ids: set[str] = set()
    for row in manifest.samples:
        session_path = require_annotation_session_package_dir(row) / _ANNOTATION_SESSION_YAML
        session = read_yaml(session_path)
        annotator_id = _session_annotator_id(session, session_path)
        if row.annotator is not None and row.annotator != annotator_id:
            raise ValueError("manifest annotator must match pinned annotation-session provenance")
        annotator_ids.add(annotator_id)
    if not annotator_ids:
        raise ValueError("annotator_ids must be recoverable from pinned annotation sessions")
    return tuple(sorted(annotator_ids))


def _session_annotator_id(
    session: Mapping[str, object],
    session_path: Path,
) -> str:
    value = session.get("annotator_id")
    if value is None:
        value = session.get("annotator")
    if value is None:
        raise ValueError("annotation-session annotator_id is required")
    annotator_id = require_text(value, f"{session_path.name} annotator_id")
    if is_unacceptable_annotator_identity(annotator_id):
        raise ValueError("annotation-session annotator_id must identify a real annotator")
    return annotator_id
