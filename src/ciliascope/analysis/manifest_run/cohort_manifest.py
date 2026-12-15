"""YAML loading and writing for cohort analysis manifests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.validators import (
    require_string_keyed_mapping,
    require_text,
)
from ciliascope.contracts.analysis_families import (
    AnalysisFamily,
    ProjectLeadApprovalToken,
)
from ciliascope.contracts.channels import ChannelLayoutBinding
from ciliascope.contracts.cohort_manifest import (
    CohortManifest,
    CohortManifestRow,
    refuse_unread_cohort_manifest_schema,
)
from ciliascope.contracts.experimental_hierarchy import (
    ExperimentalHierarchy,
    RandomizationSpecification,
)
from ciliascope.contracts.measurement_run import MeasurementRunManifest, TableVersionNotRead
from ciliascope.knowledge.markers import MarkerLibraryEntry, marker_library_entry_from_dict


def cohort_manifest_schema_path() -> Path:
    """Return the path of the bundled cohort-manifest schema descriptor.

    Returns
    -------
    Path
        ``schema/cohort_manifest.schema.yaml`` beside this module. The
        descriptor lists, per manifest section, the required and allowed keys
        that :func:`load_cohort_manifest` enforces.
    """

    return Path(__file__).with_name("schema") / "cohort_manifest.schema.yaml"


def load_cohort_manifest_schema() -> dict[str, object]:
    """Load the bundled cohort-manifest schema descriptor.

    Returns
    -------
    dict[str, object]
        The parsed YAML at :func:`cohort_manifest_schema_path`.
    """

    return read_yaml(cohort_manifest_schema_path())


def load_cohort_manifest(
    path: str | Path,
    *,
    workspace: str | Path | None = None,
    project_lead_email: str | None = None,
) -> CohortManifest:
    """Resolve paths beside the manifest and check each row against its measurement run.
    Biological unit "other" requires workspace, project_lead_email and a
    cohort-specific approval token in .cohort_overrides.
    """

    payload = read_yaml(path)
    schema = load_cohort_manifest_schema()
    _validate_payload_against_schema(payload, schema)
    approval = _load_project_lead_approval_if_needed(
        payload,
        workspace=workspace,
        project_lead_email=project_lead_email,
    )
    manifest = _manifest_from_payload(
        payload,
        manifest_root=Path(path).resolve(strict=False).parent,
        project_lead_approval=approval,
        expected_project_lead_email=project_lead_email,
    )
    validate_cohort_measurement_run_manifests(manifest)
    return manifest


def write_cohort_manifest(manifest: CohortManifest, path: str | Path) -> None:
    """Write a cohort analysis manifest as YAML.

    Paths in the manifest are written relative to the target's directory
    where ``CohortManifest.to_dict`` makes them so. An existing file at
    `path` is replaced atomically.

    Parameters
    ----------
    manifest : CohortManifest
        Manifest to write.
    path : str | Path
        Target YAML file.

    Raises
    ------
    ValueError
        If the manifest's schema version is not the one this build writes, or
        a measurement run manifest omits a cohort row's sample.
    FileNotFoundError
        If a row's measurement run manifest does not exist.
    TableVersionNotRead
        If a measurement run manifest's tables are of an unread version.
    """

    refuse_unread_cohort_manifest_schema(manifest.manifest_schema_version)
    validate_cohort_measurement_run_manifests(manifest)
    target = Path(path)
    write_yaml(target, manifest.to_dict(relative_to=target.resolve(strict=False).parent))


def write_cohort_condition_subset(
    manifest: CohortManifest,
    path: str | Path,
    *,
    condition_ids: tuple[str, ...],
) -> CohortManifest:
    """Write a named subset in original row order, preserving the rest of the design.
    Require at least one condition and reject unknown or repeated IDs.
    """

    if not condition_ids or len(set(condition_ids)) != len(condition_ids):
        raise ValueError("condition_ids must be a non-empty unique tuple")
    selected = tuple(row for row in manifest.samples if row.condition in condition_ids)
    observed = {row.condition for row in selected}
    if observed != set(condition_ids):
        raise ValueError("cohort subset must contain every declared condition")
    subset = replace(
        manifest,
        cohort_name=f"{manifest.cohort_name}:subset:{','.join(condition_ids)}",
        samples=selected,
    )
    write_cohort_manifest(subset, path)
    return subset


def validate_cohort_measurement_run_manifests(manifest: CohortManifest) -> None:
    """Require each row's sample to appear in its measurement run manifest.

    Parameters
    ----------
    manifest : CohortManifest
        Cohort whose rows name a ``measurement_run_manifest_path`` and a
        ``producer_sample_id``.

    Raises
    ------
    FileNotFoundError
        If a named measurement run manifest does not exist.
    TableVersionNotRead
        If its tables are of a version this build does not read.
    ValueError
        If a manifest omits a ``producer_sample_id`` that a row assigns to it.
    """

    sample_ids_by_path: dict[Path, set[str]] = {}
    for row in manifest.samples:
        path = Path(row.measurement_run_manifest_path)
        sample_ids_by_path.setdefault(path, set()).add(row.producer_sample_id)
    for path, required_sample_ids in sample_ids_by_path.items():
        if not path.is_file():
            raise FileNotFoundError(f"measurement run manifest does not exist: {path}")
        try:
            producer_manifest = MeasurementRunManifest.read_yaml(path)
        except TableVersionNotRead as refusal:
            raise refusal.naming(str(path.parent / refusal.subject)) from refusal
        producer_sample_ids = {sample.sample_id for sample in producer_manifest.samples}
        missing = sorted(required_sample_ids - producer_sample_ids)
        if missing:
            raise ValueError(
                f"measurement run manifest {path} omits cohort sample_id(s): " + ", ".join(missing)
            )


def _manifest_from_payload(
    payload: Mapping[str, object],
    *,
    manifest_root: Path | None = None,
    project_lead_approval: ProjectLeadApprovalToken | None = None,
    expected_project_lead_email: str | None = None,
) -> CohortManifest:
    payload = _resolve_manifest_locators(payload, manifest_root)
    raw_families = payload["analyses_by_family"]
    if not isinstance(raw_families, Mapping):
        raise TypeError("analyses_by_family must be a mapping")
    raw_samples = payload["samples"]
    if not isinstance(raw_samples, list):
        raise TypeError("samples must be a list")
    families = {
        family_id: AnalysisFamily.from_dict(require_string_keyed_mapping(family, family_id))
        for family_id, family in raw_families.items()
    }
    samples = tuple(
        CohortManifestRow(
            **_resolve_sample_locators(
                require_string_keyed_mapping(sample, f"samples[{index}]"),
                manifest_root,
            )
        )
        for index, sample in enumerate(raw_samples)
    )
    markers = _markers_from_payload(payload.get("markers", []))
    default_channel_bindings = _bindings_from_payload(payload.get("default_channel_bindings", []))
    raw_hierarchy = payload["hierarchy"]
    if not isinstance(raw_hierarchy, list):
        raise TypeError("hierarchy must be a list")
    hierarchy = ExperimentalHierarchy.from_dict({"levels": raw_hierarchy})
    randomization = RandomizationSpecification.from_dict(
        require_string_keyed_mapping(payload["randomization"], "randomization")
    )
    return CohortManifest(
        cohort_name=payload["cohort_name"],
        manifest_schema_version=payload["manifest_schema_version"],
        experimental_design=payload["experimental_design"],
        hierarchy=hierarchy,
        randomization=randomization,
        topology_disposition=payload["topology_disposition"],
        biological_unit_modality=payload.get("biological_unit_modality"),
        reference_condition=payload.get("reference_condition"),
        ordered_condition=payload.get("ordered_condition", False),
        paper_family_id=payload.get("paper_family_id"),
        measurement_profile_fingerprint=payload.get("measurement_profile_fingerprint"),
        measurement_profile_path=payload.get("measurement_profile_path"),
        analysis_recipe=payload.get("analysis_recipe"),
        analysis_recipe_path=payload.get("analysis_recipe_path"),
        mixed_measurement_profile=payload.get("mixed_measurement_profile", False),
        profile_partition=payload.get("profile_partition"),
        profile_paths=payload.get("profile_paths"),
        analyses_by_family=families,
        samples=samples,
        pseudoreplication_rationale=payload.get("pseudoreplication_rationale"),
        project_lead_approval=project_lead_approval,
        markers=markers,
        default_channel_bindings=default_channel_bindings,
        expected_project_lead_email=expected_project_lead_email,
    )


def _resolve_manifest_locators(
    payload: Mapping[str, object],
    manifest_root: Path | None,
) -> dict[str, object]:
    resolved = dict(payload)
    if manifest_root is None:
        return resolved
    for field_name in ("measurement_profile_path", "analysis_recipe_path"):
        value = resolved.get(field_name)
        if value is not None:
            path = Path(str(value))
            if not path.is_absolute():
                resolved[field_name] = (manifest_root / path).resolve(strict=False)
    raw_profile_paths = resolved.get("profile_paths")
    if isinstance(raw_profile_paths, Mapping):
        resolved["profile_paths"] = {
            fingerprint: (
                Path(str(path))
                if Path(str(path)).is_absolute()
                else (manifest_root / str(path)).resolve(strict=False)
            )
            for fingerprint, path in raw_profile_paths.items()
        }
    return resolved


def _resolve_sample_locators(
    payload: Mapping[str, object],
    manifest_root: Path | None,
) -> dict[str, object]:
    resolved = dict(payload)
    # A package-free row omits package_dir; the field is required-positional on
    # the row, so restore it as None here rather than leaving it absent.
    resolved.setdefault("package_dir", None)
    if manifest_root is None:
        return resolved
    fields = ["measurement_run_manifest_path"]
    if resolved["package_dir"] is not None:
        fields.append("package_dir")
    for field_name in fields:
        path = Path(str(resolved[field_name]))
        if not path.is_absolute():
            resolved[field_name] = (manifest_root / path).resolve(strict=False)
    return resolved


def _markers_from_payload(raw: object) -> tuple[MarkerLibraryEntry, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise TypeError("markers must be a list")
    return tuple(
        marker_library_entry_from_dict(entry, source=f"cohort manifest markers[{index}]")
        for index, entry in enumerate(raw)
    )


def _bindings_from_payload(
    raw: object,
) -> tuple[ChannelLayoutBinding, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise TypeError("default_channel_bindings must be a list")
    parsed: list[ChannelLayoutBinding] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"default_channel_bindings[{index}] must be a mapping, got {type(entry).__name__}"
            )
        signature = entry.get("signature")
        bindings_raw = entry.get("bindings")
        if not isinstance(bindings_raw, Mapping):
            raise TypeError(
                f"default_channel_bindings[{index}].bindings must be a mapping, "
                f"got {type(bindings_raw).__name__}"
            )
        bindings: dict[int, str] = {}
        for binding_index, marker_id in bindings_raw.items():
            try:
                int_index = int(binding_index)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"default_channel_bindings[{index}].bindings keys must be "
                    f"int-convertible, got {binding_index!r}"
                ) from exc
            bindings[int_index] = marker_id  # type: ignore[assignment]
        parsed.append(
            ChannelLayoutBinding(signature=signature, bindings=bindings)  # type: ignore[arg-type]
        )
    return tuple(parsed)


def _load_project_lead_approval_if_needed(
    payload: Mapping[str, object],
    *,
    workspace: str | Path | None,
    project_lead_email: str | None,
) -> ProjectLeadApprovalToken | None:
    if payload.get("biological_unit_modality") != "other":
        return None
    cohort_name = require_text(payload.get("cohort_name"), "cohort_name")
    if workspace is None:
        raise ValueError(
            "biological_unit_modality='other' requires a project-lead "
            "approval token and a workspace path"
        )
    if project_lead_email is None:
        raise ValueError("biological_unit_modality='other' requires workspace project_lead_email")
    override_path = _project_lead_approval_path(workspace, cohort_name)
    if not override_path.exists():
        raise ValueError(
            "biological_unit_modality='other' requires project-lead approval "
            f"token at {override_path}"
        )
    return ProjectLeadApprovalToken.from_dict(read_yaml(override_path))


def _project_lead_approval_path(workspace: str | Path, cohort_name: str) -> Path:
    file_name = f"{cohort_name}.yaml"
    if Path(file_name).name != file_name:
        raise ValueError(
            "cohort_name must not contain path separators when resolving "
            "project-lead approval tokens"
        )
    return Path(workspace) / ".cohort_overrides" / file_name


def _validate_payload_against_schema(
    payload: Mapping[str, object],
    schema: Mapping[str, object],
) -> None:
    # The version is judged before any field: a study of another version may
    # lack or add fields, and the person is better told to build it again than
    # which field differs.
    refuse_unread_cohort_manifest_schema(
        require_text(payload.get("manifest_schema_version"), "manifest_schema_version")
    )
    required = _require_string_list(schema.get("required"), "schema.required")
    allowed = _require_string_list(schema.get("allowed"), "schema.allowed")
    _validate_allowed_keys(payload, allowed, "cohort manifest")
    for field_name in required:
        if field_name not in payload:
            raise ValueError(f"cohort manifest missing required field {field_name!r}")

    raw_hierarchy = payload["hierarchy"]
    if not isinstance(raw_hierarchy, list):
        raise TypeError("hierarchy must be a list")
    hierarchy_level_required = _require_string_list(
        schema.get("hierarchy_level_required"),
        "schema.hierarchy_level_required",
    )
    hierarchy_level_allowed = _require_string_list(
        schema.get("hierarchy_level_allowed"),
        "schema.hierarchy_level_allowed",
    )
    for index, raw_level in enumerate(raw_hierarchy):
        level = require_string_keyed_mapping(raw_level, f"hierarchy[{index}]")
        _validate_allowed_keys(level, hierarchy_level_allowed, f"hierarchy[{index}]")
        for field_name in hierarchy_level_required:
            if field_name not in level:
                raise ValueError(f"hierarchy[{index}] missing required field {field_name!r}")
    randomization = require_string_keyed_mapping(
        payload["randomization"],
        "randomization",
    )
    randomization_required = _require_string_list(
        schema.get("randomization_required"),
        "schema.randomization_required",
    )
    randomization_allowed = _require_string_list(
        schema.get("randomization_allowed"),
        "schema.randomization_allowed",
    )
    _validate_allowed_keys(randomization, randomization_allowed, "randomization")
    for field_name in randomization_required:
        if field_name not in randomization:
            raise ValueError(f"randomization missing required field {field_name!r}")

    topology_disposition = require_string_keyed_mapping(
        payload["topology_disposition"],
        "topology_disposition",
    )
    topology_required = _require_string_list(
        schema.get("topology_disposition_required"),
        "schema.topology_disposition_required",
    )
    topology_allowed = _require_string_list(
        schema.get("topology_disposition_allowed"),
        "schema.topology_disposition_allowed",
    )
    _validate_allowed_keys(
        topology_disposition,
        topology_allowed,
        "topology_disposition",
    )
    for field_name in topology_required:
        if field_name not in topology_disposition:
            raise ValueError(f"topology_disposition missing required field {field_name!r}")

    raw_families = require_string_keyed_mapping(
        payload["analyses_by_family"],
        "analyses_by_family",
    )
    raw_samples = payload["samples"]
    if not isinstance(raw_samples, list):
        raise TypeError("samples must be a list")

    family_required = _require_string_list(
        schema.get("analysis_family_required"),
        "schema.analysis_family_required",
    )
    family_allowed = _require_string_list(
        schema.get("analysis_family_allowed"),
        "schema.analysis_family_allowed",
    )
    for family_id, family in raw_families.items():
        family_payload = require_string_keyed_mapping(family, f"analyses_by_family[{family_id!r}]")
        _validate_allowed_keys(
            family_payload,
            family_allowed,
            f"analysis family {family_id!r}",
        )
        for field_name in family_required:
            if field_name not in family_payload:
                raise ValueError(
                    f"analysis family {family_id!r} missing required field {field_name!r}"
                )

    sample_required = _require_string_list(
        schema.get("sample_required"),
        "schema.sample_required",
    )
    sample_allowed = _require_string_list(
        schema.get("sample_allowed"),
        "schema.sample_allowed",
    )
    for index, sample in enumerate(raw_samples):
        sample_payload = require_string_keyed_mapping(sample, f"samples[{index}]")
        _validate_allowed_keys(sample_payload, sample_allowed, f"sample {index}")
        for field_name in sample_required:
            if field_name not in sample_payload:
                raise ValueError(f"sample {index} missing required field {field_name!r}")

    raw_markers = payload.get("markers")
    if raw_markers is not None:
        if not isinstance(raw_markers, list):
            raise TypeError("markers must be a list")
        marker_required = _require_string_list(
            schema.get("marker_required"),
            "schema.marker_required",
        )
        marker_allowed = _require_string_list(
            schema.get("marker_allowed"),
            "schema.marker_allowed",
        )
        for index, entry in enumerate(raw_markers):
            entry_payload = require_string_keyed_mapping(entry, f"markers[{index}]")
            _validate_allowed_keys(entry_payload, marker_allowed, f"markers[{index}]")
            for field_name in marker_required:
                if field_name not in entry_payload:
                    raise ValueError(f"markers[{index}] missing required field {field_name!r}")

    raw_bindings = payload.get("default_channel_bindings")
    if raw_bindings is not None:
        if not isinstance(raw_bindings, list):
            raise TypeError("default_channel_bindings must be a list")
        binding_required = _require_string_list(
            schema.get("default_channel_binding_required"),
            "schema.default_channel_binding_required",
        )
        binding_allowed = _require_string_list(
            schema.get("default_channel_binding_allowed"),
            "schema.default_channel_binding_allowed",
        )
        for index, entry in enumerate(raw_bindings):
            entry_payload = require_string_keyed_mapping(
                entry, f"default_channel_bindings[{index}]"
            )
            _validate_allowed_keys(
                entry_payload,
                binding_allowed,
                f"default_channel_bindings[{index}]",
            )
            for field_name in binding_required:
                if field_name not in entry_payload:
                    raise ValueError(
                        f"default_channel_bindings[{index}] missing required field {field_name!r}"
                    )


def _validate_allowed_keys(
    payload: Mapping[str, object],
    allowed: tuple[str, ...],
    field_name: str,
) -> None:
    allowed_keys = set(allowed)
    unknown_keys: list[str] = []
    for key in payload:
        if not isinstance(key, str):
            raise TypeError(f"{field_name} keys must be strings")
        if key not in allowed_keys:
            unknown_keys.append(key)
    if unknown_keys:
        unknown = ", ".join(sorted(unknown_keys))
        raise ValueError(f"{field_name} contains unknown field(s): {unknown}")


def _require_string_list(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{field_name} must be a list")
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise TypeError(f"{field_name}[{index}] must be a non-empty string")
    return tuple(value)
