"""Engine capabilities snapshot for the ciliascope command line.

A batch script, cluster job, or notebook reads ``ciliascope capabilities``
once at startup. The output is a single YAML document describing every
static fact about this engine that a caller needs in order to decide
what to attempt *before* it attempts anything. The napari shell reaches
the same facts through the headless core rather than through this verb.

Callers parse this YAML directly; they do not free-text-match on it.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

from ciliascope import __version__ as _engine_version
from ciliascope.contracts.companion_roles import list_companion_roles
from ciliascope.contracts.mask_schemas import list_mask_schemas
from ciliascope.contracts.sample_package import (
    _ALLOWED_BASAL_BODY_STATUSES,
    _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES,
    BASAL_BODY_STATUSES_WITH_COORDINATES,
    CURRENT_PACKAGE_SCHEMA_VERSION,
    KNOWN_PACKAGE_SCHEMA_VERSIONS,
    LINK_VERB_SCOPES,
)
from ciliascope.runtime.devices import probe_device
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.inference.profiles.model_release_store import active_model_release

# Output sinks for ``ciliascope infer``. ``output_mask`` writes the prediction
# to a TIFF and reports its path and sha256; ``base_points`` writes each
# predicted cilium's base point as predicted basal-body records (YAML), for a
# model whose pack lists a supervised base head.
INFERENCE_OUTPUT_SINKS: tuple[str, ...] = ("output_mask", "base_points")

def _measure_profiles() -> list[str]:
    """Return the names of every registered measurement-profile preset.

    A caller disables its profile picker when the list is empty rather
    than offering a selection that fails on submit. A user or lab preset
    file this version cannot read is left out and named on stderr, so the
    snapshot still lists every preset that does read. A packaged preset
    that does not read is reported as the fault in the install it is,
    naming the file, rather than reduced to an empty list: empty means
    "this build registers no presets", and reporting that when the real
    cause is one unparseable file would send the reader looking in the
    wrong place.
    """

    from ciliascope.knowledge import KnowledgePackError
    from ciliascope.knowledge.registry import (
        read_measurement_profile_presets,
        report_unreadable_measurement_profile_presets,
    )

    try:
        reading = read_measurement_profile_presets()
    except KnowledgePackError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
            message=(
                "a measurement-profile preset in the knowledge pack could "
                f"not be read: {err}"
            ),
            context={"kind": "measurement_profile_preset"},
        ) from err
    report_unreadable_measurement_profile_presets(reading.unreadable)
    return [preset.name for preset in reading.presets]

# Optional workflow dependency groups whose installed-or-not state decides
# which workflows this install can actually run. The values are top-level
# Python module names probed with import specs so this snapshot does not
# import heavy runtimes at startup. The annotator workflow includes the
# conda-managed Qt binding required at runtime even though the pip extra
# stays Qt-backend neutral.
_OPTIONAL_DEP_GROUPS: dict[str, tuple[str, ...]] = {
    "napari": ("napari", "npe2", "qtpy"),
    "nucleus-cellpose-sam": ("cellpose",),
    "annotator": (
        "napari",
        "npe2",
        "qtpy",
        "PySide6",
        "torch",
        "dynamic_network_architectures",
        "cellpose",
    ),
    "dev": ("pytest", "pytest_cov", "ruff", "shapely"),
}


def _module_importable(module_name: str) -> bool:
    try:
        return find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _optional_dep_group_status() -> dict[str, dict[str, object]]:
    """Probe each optional dep group via top-level module imports."""

    status: dict[str, dict[str, object]] = {}
    for group, modules in _OPTIONAL_DEP_GROUPS.items():
        per_module = {name: _module_importable(name) for name in modules}
        status[group] = {
            "installed": all(per_module.values()),
            "modules": per_module,
        }
    return status


def _available_model_profiles() -> tuple[list[dict[str, object]], str | None]:
    """Return role-symmetric profile entries for both nucleus and cilium."""

    from ciliascope.inference.profiles.model_profile_store import discover_available_profiles

    profiles: list[dict[str, object]] = []
    all_errors: list[str] = []
    discovery_error: str | None = None
    try:
        for target_role in ("nucleus", "cilium"):
            # Every installed profile is listed, including an
            # annotation-assist model a real model would hide from a
            # picker: ``ciliascope infer --profile-id`` can run it.
            discovered, errors = discover_available_profiles(
                target_role, include_annotation_assist=True
            )
            all_errors.extend(errors)
            for profile in discovered:
                profile_payload = {
                    "profile_id": profile.profile_id,
                    "target_role": profile.target_role,
                    "runner_id": profile.runner_id,
                    "display_name": profile.display_name,
                    "model_family": profile.model_family,
                    "artifact_format": profile.artifact_format,
                    "role": profile.role,
                    "model_status": profile.model_status,
                    "intended_use": profile.intended_use,
                    "training_domain": profile.training_domain,
                    # ``intended_use`` and ``training_domain`` may be
                    # None when a manifest omits them; the schema
                    # explicitly distinguishes absent (None) from
                    # populated (non-empty string) to avoid the
                    # empty-string sentinel pattern.
                    "evaluation_records": list(profile.evaluation_records),
                    "runnable": not profile.unavailable_reasons,
                    "unavailable_reasons": list(profile.unavailable_reasons),
                }
                profiles.append(profile_payload)
    except Exception as err:
        discovery_error = f"{type(err).__name__}: {err}"
    else:
        discovery_error = "; ".join(all_errors) if all_errors else None
    return profiles, discovery_error


def _active_model_release_status() -> dict[str, object]:
    try:
        active_release, errors = active_model_release()
    except Exception as err:
        return {
            "status": "error",
            "release_id": None,
            "models": [],
            "errors": [f"{type(err).__name__}: {err}"],
        }
    error_list = list(errors)
    if active_release is None:
        return {
            "status": "error" if error_list else "not_installed",
            "release_id": None,
            "models": [],
            "errors": error_list,
        }
    payload = active_release.active_release_payload()
    payload["errors"] = error_list
    return payload


def _centerline_extractor_ids() -> list[str]:
    """Return the registered runtime centerline extractor ids, sorted.

    The measurement runtime derives a cilium centerline from a classical
    extractor registered under the ``skeleton_path`` quantity. Reading
    the ids from the live registry keeps the manifest from drifting out
    of step with what the engine actually runs. The ``not_measured``
    passthrough is registered for every quantity but produces no
    centerline, so it is excluded: this field names the extractors that
    produce a centerline at measurement time.
    """

    from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
    from ciliascope.measurement.registry import iter_registered

    ensure_builtin_estimators_registered()
    return sorted(
        estimator_id
        for _quantity, estimator_id in iter_registered("skeleton_path")
        if estimator_id != "not_measured"
    )


def build_capabilities() -> dict[str, Any]:
    """Return the capabilities mapping that ``ciliascope capabilities`` emits.

    The function avoids importing heavy modules (torch, nnU-Net,
    napari) at the module top so the dispatcher stays cheap to invoke.
    Optional dependency probes check module specs instead of importing
    the runtimes.
    """

    schemas = list_mask_schemas()
    companions = list_companion_roles()
    device = probe_device()
    optional_deps = _optional_dep_group_status()
    available_model_profiles, available_model_profiles_error = _available_model_profiles()
    measure_profiles = _measure_profiles()

    payload: dict[str, Any] = {
        "engine_version": str(_engine_version),
        "package_schema_versions": sorted(KNOWN_PACKAGE_SCHEMA_VERSIONS),
        "current_package_schema_version": CURRENT_PACKAGE_SCHEMA_VERSION,
        "legacy_untagged_packages_readable": False,
        "available_model_profiles": available_model_profiles,
        "available_model_profiles_error": available_model_profiles_error,
        "inference_output_sinks": list(INFERENCE_OUTPUT_SINKS),
        "measure_profiles_available": bool(measure_profiles),
        "measure_profiles": measure_profiles,
        "mask_schemas": [
            {
                "schema_id": schema.schema_id,
                "foreground_kind": schema.foreground_kind,
                "class_names": list(schema.class_names),
                "background_index": int(schema.background_index),
            }
            for schema in schemas
        ],
        "companion_roles": [
            {
                "role_id": role.role_id,
                "kind": role.kind,
                "schema_id": role.schema_id,
                "allowed_payload_kinds": list(role.allowed_payload_kinds),
                "predicted": bool(role.predicted),
                "description": role.description,
            }
            for role in companions
        ],
        "basal_body_statuses": {
            "all": sorted(_ALLOWED_BASAL_BODY_STATUSES),
            "with_coordinates": sorted(BASAL_BODY_STATUSES_WITH_COORDINATES),
        },
        "parent_link_assignment_sources": sorted(
            _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES
        ),
        "parent_link_scopes": sorted(LINK_VERB_SCOPES),
        "device": device.to_dict(),
        "optional_dependency_groups": optional_deps,
        "active_model_release": _active_model_release_status(),
        "measure_centerline_extractors": _centerline_extractor_ids(),
    }
    return payload


CAPABILITY_FIELDS: frozenset[str] = frozenset(
    {
        "engine_version",
        "measure_centerline_extractors",
        "package_schema_versions",
        "current_package_schema_version",
        "legacy_untagged_packages_readable",
        "available_model_profiles",
        "available_model_profiles_error",
        "active_model_release",
        "inference_output_sinks",
        "measure_profiles_available",
        "measure_profiles",
        "mask_schemas",
        "companion_roles",
        "basal_body_statuses",
        "parent_link_assignment_sources",
        "parent_link_scopes",
        "device",
        "optional_dependency_groups",
    }
)
"""Every top-level key :func:`build_capabilities` returns.

A caller reads this snapshot to decide what to offer, so a new key is
recorded here in the same change that adds it to the payload; the test
suite compares the two and fails when they drift apart.
"""


__all__ = [
    "CAPABILITY_FIELDS",
    "INFERENCE_OUTPUT_SINKS",
    "build_capabilities",
]
