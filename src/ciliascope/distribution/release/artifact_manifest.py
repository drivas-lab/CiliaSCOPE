"""Validate the exact-artifact manifest that drives a reproducible release.

A release is cut from an explicit manifest that names, for every artifact
role, the built wheel and its build attestation, and, for every model role,
each staged model pack folder and its attestation. The release cutter reads
this manifest to assemble a bundle whose contents are pinned to exact files
rather than resolved by glob. These validators own the manifest schema, the
application-version cross-check, and the final-release identity check, so the
release script marshals paths and prints results rather than carrying the rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from ciliascope.io.yaml_files import read_yaml_document

# The wheel roles a release bundle carries, one wheel each, and the
# distribution name each role's wheel must carry. This is the single source the
# manifest validator, the bundle contract, the bundle-provenance writer, and
# their tests read; a new role is added here and nowhere else. Every role is a
# pure-Python wheel. nnU-Net is not a role: the bundle's environment installs
# the public nnunetv2 release from PyPI, and CiliaSCOPE's trainers ship inside
# the application wheel.
ARTIFACT_ROLE_DISTRIBUTIONS = MappingProxyType({"application": "ciliascope"})
REQUIRED_ARTIFACT_ROLES = frozenset(ARTIFACT_ROLE_DISTRIBUTIONS)

# The model roles whose weights a bundle carries as pack folders,
# models/<role>/<folder>/, each holding one model pack's files as the
# release stages them. Weights are not wheels: a package manager unpacks every
# wheel it installs into its cache, and that cache kept a copy of the weights
# for every install.
MODEL_PACK_ROLES = ("cilium", "nucleus")


@dataclass(frozen=True)
class ArtifactManifestEntry:
    role: str
    path: Path
    attestation: Path


@dataclass(frozen=True)
class ModelPackManifestEntry:
    """One staged model pack folder, ``models/<role>/<folder>/``."""

    role: str
    path: Path
    attestation: Path


class ArtifactManifestError(ValueError):
    """A malformed or inconsistent exact-artifact manifest."""


def _load_yaml_mapping(path: Path, *, label: str) -> dict:
    payload = read_yaml_document(path)
    if not isinstance(payload, dict):
        raise ArtifactManifestError(f"{label} must be a YAML mapping")
    return payload


def _resolve_manifest_path(
    repo_root: Path, raw: object, *, label: str, folder: bool = False
) -> Path:
    if not isinstance(raw, str) or not raw or "\\" in raw:
        raise ArtifactManifestError(f"invalid {label}")
    path = Path(raw)
    if not path.is_absolute():
        path = repo_root / path
    try:
        path = path.resolve(strict=True)
    except OSError as err:
        raise ArtifactManifestError(f"{label} does not exist: {raw}") from err
    if folder and not path.is_dir():
        raise ArtifactManifestError(f"{label} is not a folder")
    if not folder and not path.is_file():
        raise ArtifactManifestError(f"{label} is not a file")
    return path


def application_attestation_version(repo_root: Path, manifest_path: Path) -> str:
    """Return the version recorded in the application artifact's attestation.

    The release cutter uses this to confirm the manifest was built for the
    version it is cutting (or, for a development candidate, to adopt it).
    """
    repo_root = repo_root.resolve()
    payload = read_yaml_document(manifest_path)
    entry = payload.get("artifacts", {}).get("application", {}) if isinstance(payload, dict) else {}
    attestation = Path(entry.get("attestation", "")) if isinstance(entry, dict) else Path("")
    if not attestation.is_absolute():
        attestation = repo_root / attestation
    if not attestation.is_file():
        raise ArtifactManifestError("application attestation is missing")
    record = read_yaml_document(attestation)
    version = record.get("version") if isinstance(record, dict) else None
    if not isinstance(version, str) or not version:
        raise ArtifactManifestError("application attestation version is missing")
    return version


def load_artifact_manifest(
    repo_root: Path, manifest_path: Path
) -> dict[str, ArtifactManifestEntry]:
    """Validate the exact-artifact manifest and resolve every named file.

    Requires each artifact role exactly once, and each entry to name a real
    wheel and an attestation of a new build with forward-slash relative paths.
    Returns the resolved entries keyed by role. Raises
    :class:`ArtifactManifestError` on any inconsistency.
    """
    repo_root = repo_root.resolve()
    payload = read_yaml_document(Path(manifest_path).resolve())
    artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
    model_wheel_roles = sorted(
        role
        for role in (artifacts if isinstance(artifacts, dict) else ())
        if str(role).startswith("model-")
    )
    if model_wheel_roles:
        raise ArtifactManifestError(
            f"artifact manifest names model wheel roles {', '.join(model_wheel_roles)}; "
            "model weights are staged as pack folders, not built as wheels"
        )
    if not isinstance(artifacts, dict) or set(artifacts) != REQUIRED_ARTIFACT_ROLES:
        raise ArtifactManifestError(
            "artifact manifest must contain each required role exactly once"
        )
    entries: dict[str, ArtifactManifestEntry] = {}
    for role in sorted(REQUIRED_ARTIFACT_ROLES):
        entry = artifacts[role]
        if not isinstance(entry, dict) or set(entry) != {"path", "attestation"}:
            raise ArtifactManifestError(
                f"artifact role {role} requires exact path and attestation"
            )
        artifact_path = _resolve_manifest_path(
            repo_root, entry["path"], label=f"artifact role {role} path"
        )
        attestation_path = _resolve_manifest_path(
            repo_root, entry["attestation"], label=f"artifact role {role} attestation"
        )
        attestation_record = _load_yaml_mapping(
            attestation_path, label=f"artifact role {role} attestation"
        )
        if attestation_record.get("build_mode") != "new":
            raise ArtifactManifestError(
                f"artifact role {role} attestation must describe a new build"
            )
        entries[role] = ArtifactManifestEntry(
            role=role,
            path=artifact_path,
            attestation=attestation_path,
        )
    return entries


def load_model_pack_manifest(
    repo_root: Path, manifest_path: Path
) -> tuple[ModelPackManifestEntry, ...]:
    """Validate the manifest's staged model packs and resolve every named path.

    ``model_packs`` lists each staged pack as ``role``, ``path`` (the pack
    folder) and ``attestation``. Every model role needs at least one pack, a
    pack is named once, and each attestation must be the attestation of a new
    stage run of exactly that pack: model role, and folder
    ``models/<role>/<folder name>``. Returns the entries in role order, then
    folder order. Raises :class:`ArtifactManifestError` on any inconsistency.
    """
    repo_root = repo_root.resolve()
    payload = read_yaml_document(Path(manifest_path).resolve())
    raw_packs = payload.get("model_packs") if isinstance(payload, dict) else None
    if not isinstance(raw_packs, list) or not raw_packs:
        raise ArtifactManifestError(
            "artifact manifest must list the staged model packs under model_packs"
        )
    entries: list[ModelPackManifestEntry] = []
    for raw in raw_packs:
        if not isinstance(raw, dict) or set(raw) != {"role", "path", "attestation"}:
            raise ArtifactManifestError(
                "each model pack entry requires exactly role, path and attestation"
            )
        role = raw["role"]
        if role not in MODEL_PACK_ROLES:
            raise ArtifactManifestError(
                f"model pack role {role!r} is not one of {', '.join(MODEL_PACK_ROLES)}"
            )
        folder = _resolve_manifest_path(
            repo_root, raw["path"], label=f"{role} model pack path", folder=True
        )
        attestation_path = _resolve_manifest_path(
            repo_root, raw["attestation"], label=f"{role} model pack attestation"
        )
        label = f"{role} model pack {folder.name}"
        record = _load_yaml_mapping(attestation_path, label=f"{label} attestation")
        expected_path = f"models/{role}/{folder.name}"
        if (
            record.get("artifact_role") != "model-pack"
            or record.get("model_role") != role
            or record.get("path") != expected_path
        ):
            raise ArtifactManifestError(
                f"{attestation_path.name} does not attest the {role} model pack "
                f"{expected_path}"
            )
        if record.get("build_mode") != "new":
            raise ArtifactManifestError(
                f"{label} attestation must describe a new stage run"
            )
        entries.append(
            ModelPackManifestEntry(role=role, path=folder, attestation=attestation_path)
        )
    keys = [(entry.role, entry.path.name) for entry in entries]
    if len(keys) != len(set(keys)):
        raise ArtifactManifestError("artifact manifest names one model pack twice")
    for role in MODEL_PACK_ROLES:
        if role not in {entry.role for entry in entries}:
            raise ArtifactManifestError(f"artifact manifest names no {role} model pack")
    return tuple(
        sorted(entries, key=lambda entry: (MODEL_PACK_ROLES.index(entry.role), entry.path.name))
    )


def _attestations_to_verify(payload: object) -> list[tuple[str, object]]:
    if not isinstance(payload, dict):
        return []
    labelled: list[tuple[str, object]] = []
    artifacts = payload.get("artifacts")
    for role, entry in (artifacts.items() if isinstance(artifacts, dict) else ()):
        labelled.append((role, entry.get("attestation") if isinstance(entry, dict) else None))
    packs = payload.get("model_packs")
    for entry in packs if isinstance(packs, list) else ():
        if isinstance(entry, dict):
            folder = PurePosixPath(str(entry.get("path", ""))).name
            label = f"model pack models/{entry.get('role')}/{folder}"
            labelled.append((label, entry.get("attestation")))
    return labelled


def verify_release_identity(
    repo_root: Path, manifest_path: Path, expected_revision: str
) -> None:
    """Confirm every manifest artifact and model pack comes from the tagged commit.

    A final release requires each wheel attestation and each model pack
    attestation to record a new build or stage run whose
    ``build_source_revision`` is a full lowercase git revision equal to the
    tagged checkout. Raises :class:`ArtifactManifestError` otherwise.
    """
    repo_root = repo_root.resolve()
    payload = read_yaml_document(Path(manifest_path).resolve())
    for role, raw_attestation in _attestations_to_verify(payload):
        attestation_path = Path(raw_attestation if isinstance(raw_attestation, str) else "")
        if not attestation_path.is_absolute():
            attestation_path = repo_root / attestation_path
        if not attestation_path.is_file():
            raise ArtifactManifestError(f"{role}: attestation is missing: {attestation_path}")
        attestation = read_yaml_document(attestation_path)
        if not isinstance(attestation, dict):
            raise ArtifactManifestError(f"{role}: attestation must be a YAML mapping")
        if attestation.get("build_mode") != "new":
            raise ArtifactManifestError(
                f"{role}: a final release carries only artifacts built from the "
                "tagged source commit"
            )
        revision = attestation.get("build_source_revision")
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise ArtifactManifestError(
                f"{role}: build_source_revision must be a full lowercase git revision"
            )
        if revision != expected_revision:
            raise ArtifactManifestError(
                f"{role}: build_source_revision '{revision}' does not match "
                f"current checkout '{expected_revision}'"
            )


__all__ = [
    "ARTIFACT_ROLE_DISTRIBUTIONS",
    "ArtifactManifestEntry",
    "ArtifactManifestError",
    "MODEL_PACK_ROLES",
    "ModelPackManifestEntry",
    "REQUIRED_ARTIFACT_ROLES",
    "application_attestation_version",
    "load_artifact_manifest",
    "load_model_pack_manifest",
    "verify_release_identity",
]
