"""YAML provenance for the exact artifacts inside an annotator bundle.

A bundle carries one application wheel, recorded as an artifact, and its model
weights as pack folders, ``models/<role>/<folder>/`` (the folder named from the
profile id, :func:`model_pack_folder_name`), each recorded as a model pack: the
pack's profile provenance and the SHA-256 of every file in the folder.
Verification hashes every recorded file and refuses a pack folder whose file
set or bytes differ from the record.

Each pack's attestation also records the source pack it was staged from: the
source folder's name, its profile id and the SHA-256 of its ``profile.yaml``,
and for every staged file the path it had in the source
pack and the source file's SHA-256. Every file is copied byte for byte except
an nnU-Net pack's ``model_manifest.yaml``, which the stage step rewrites to
name the shorter folder it moves the trained network into; that entry records
both digests. The staged pack is thereby traceable byte for byte to the folder
it was staged from.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, asdict, dataclass, fields
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from ciliascope.distribution.release.artifact_manifest import (
    ARTIFACT_ROLE_DISTRIBUTIONS,
    MODEL_PACK_ROLES,
    REQUIRED_ARTIFACT_ROLES,
)
from ciliascope.distribution.release.model_pack_folders import (
    model_pack_directories,
    model_pack_folder_name,
)
from ciliascope.distribution.release.wheel_identity import read_wheel_identity
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_document

_ROLES = set(REQUIRED_ARTIFACT_ROLES)
RELEASE_CILIUM_PROFILE_IDS = frozenset({
    # The bundled cilium model: 3-seed ensemble (seeds 7/8/9, 500 epochs each,
    # float16 weight storage) of nnU-Net ResEnc-M trained on all 234 fields of
    # the frozen lab corpus with DAPI + ARL13B + a derived decay_outside
    # (sigma=4.0 um, noNorm) nucleus-distance prior, fixed 1-px skeleton recall,
    # continuous 2D spatial augmentation, and a supervised base-end head
    # (weight 0.10, no nucleus-distance target).
    "nnunet-cilium-aux-spatial-skel-prior-3seed-v1",
})
RELEASE_NUCLEUS_PROFILE_IDS = frozenset({
    # The bundled nucleus model: the Cellpose-SAM fine-tune on the current
    # six-batch (234-package) DAPI corpus.
    "nucleus-cellpose-sam-v2",
})
_ROLE_DISTRIBUTIONS = ARTIFACT_ROLE_DISTRIBUTIONS


# Provenance fields an nnU-Net cilium pack records beyond the shared set. They
# are absent from conditioned and cellpose profiles, so they default to None and
# are dropped from the record when unset (see profile_attestation_payload).
_NNUNET_PROFILE_EXTRAS = (
    "checkpoint_sha256",
    "dataset_json_sha256",
    "plans_sha256",
    "nnunet_package_version",
    "dataset_id",
    "fold",
    "trainer_name",
    "held_out_evaluation",
)


@dataclass(frozen=True)
class ModelProfileProvenance:
    profile_id: str
    provenance_kind: Literal[
        "trained_profile",
        "local_checkpoint",
        "nnunet_cilium_artifact",
    ]
    source_revision: str | None
    training_revision: str | None
    data_manifest_sha256: str | None
    model_manifest_sha256: str | None
    file_sha256s: Mapping[str, str]
    # nnU-Net cilium artifact provenance; None for every other profile format.
    checkpoint_sha256: str | None = None
    dataset_json_sha256: str | None = None
    plans_sha256: str | None = None
    nnunet_package_version: str | None = None
    dataset_id: str | None = None
    fold: str | None = None
    trainer_name: str | None = None
    held_out_evaluation: Mapping[str, object] | None = None


def profile_attestation_payload(profile: ModelProfileProvenance) -> dict:
    """The canonical dict a build attestation records for one model profile.

    ``asdict`` for the profile with the nnU-Net extras dropped when unset, so a
    profile format that does not carry them (trained, local checkpoint)
    is not padded with null keys. This is the one serializer both the pack
    stage step that writes an attestation and the verifier that recomputes it
    use, so the written record and the recomputed record agree by construction."""

    payload = asdict(profile)
    for key in _NNUNET_PROFILE_EXTRAS:
        if payload.get(key) is None:
            payload.pop(key, None)
    return payload


@dataclass(frozen=True)
class ArtifactProvenance:
    """One wheel in the bundle's ``wheels/`` folder."""

    role: str
    distribution: str
    version: str
    filename: str
    size_bytes: int
    sha256: str
    wheel_tags: tuple[str, ...]
    build_source_revision: str
    build_attestation_path: str
    build_attestation_sha256: str


@dataclass(frozen=True)
class ModelPackProvenance:
    """One model pack folder, ``models/<role>/<folder>/``.

    ``profile.file_sha256s`` lists every file in the folder by its path
    relative to the folder; ``path`` is the folder relative to the bundle root.
    """

    role: str
    path: str
    profile: ModelProfileProvenance
    build_source_revision: str
    build_attestation_path: str
    build_attestation_sha256: str


@dataclass(frozen=True)
class BundleProvenance:
    candidate_id: str
    revision: str
    artifacts: tuple[ArtifactProvenance, ...]
    model_packs: tuple[ModelPackProvenance, ...]
    manifest_sha256: str
    lock_sha256: str
    transactional_metadata: Mapping[str, str]


def model_pack_path(role: str, profile_id: str) -> str:
    """The bundle-relative folder a model pack of ``role`` and ``profile_id`` sits in."""

    if role not in MODEL_PACK_ROLES:
        raise ValueError(f"unknown model pack role: {role!r}")
    return f"models/{role}/{model_pack_folder_name(profile_id)}"


#: The one file the stage step may rewrite: an nnU-Net pack's manifest, which
#: it changes to name the folder it moves the trained network into.
REWRITTEN_PACK_FILES = frozenset({"model_manifest.yaml"})
_SOURCE_FIELDS = frozenset({"profile_id", "folder", "profile_file", "profile_sha256", "files"})
_SOURCE_FILE_FIELDS = frozenset({"source", "source_sha256", "path", "sha256"})


def _pack_relative(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} must be a path inside the pack with forward slashes")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"{label} must be a plain relative path inside the pack: {value!r}")
    return value


def validate_model_pack_source(
    source: object, *, profile_id: str, file_sha256s: Mapping[str, str], label: str
) -> None:
    """Check a pack attestation's record of the source pack it was staged from.

    ``file_sha256s`` is the staged pack's file set (path in the staged folder to
    SHA-256). The record must name the same profile id, map every staged file,
    and no other, to one distinct source path, give each staged file the
    SHA-256 the staged pack records, and give every file the stage step copies
    the same SHA-256 on both sides: only a file in
    :data:`REWRITTEN_PACK_FILES` may differ from its source. The source pack's
    ``profile.yaml`` must be one of the copied files, with
    the SHA-256 the record names for it. Raises ``ValueError`` naming
    ``label`` and the entry that disagrees.
    """

    if not isinstance(source, Mapping) or set(source) != _SOURCE_FIELDS:
        found = sorted(source) if isinstance(source, Mapping) else type(source).__name__
        raise ValueError(
            f"{label}: the source record must hold exactly {sorted(_SOURCE_FIELDS)}, not {found}"
        )
    if source["profile_id"] != profile_id:
        raise ValueError(
            f"{label}: staged from {source['profile_id']!r}, but the pack holds {profile_id!r}"
        )
    folder = source["folder"]
    if not isinstance(folder, str) or not folder or "/" in folder or "\\" in folder or folder in {".", ".."}:
        raise ValueError(f"{label}: the source folder must be one folder name, not {folder!r}")
    profile_file = source["profile_file"]
    if profile_file != "profile.yaml":
        raise ValueError(f"{label}: the source profile file must be profile.yaml")
    _hash(str(source["profile_sha256"]), label=f"{label} source profile_sha256")
    entries = source["files"]
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ValueError(f"{label}: the source record's files must be a list")
    staged: dict[str, str] = {}
    sources: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != _SOURCE_FILE_FIELDS:
            raise ValueError(
                f"{label}: each source file entry holds exactly {sorted(_SOURCE_FILE_FIELDS)}"
            )
        path = _pack_relative(entry["path"], label=f"{label} staged path")
        origin = _pack_relative(entry["source"], label=f"{label} source path")
        _hash(str(entry["sha256"]), label=f"{label} {path}")
        _hash(str(entry["source_sha256"]), label=f"{label} source of {path}")
        if path in staged or origin in sources:
            raise ValueError(f"{label}: the source record maps {origin} or {path} twice")
        staged[path] = entry["sha256"]
        sources.add(origin)
        if entry["sha256"] != entry["source_sha256"] and path not in REWRITTEN_PACK_FILES:
            raise ValueError(
                f"{label}: {path} differs from its source {origin}, but the stage step "
                "copies it byte for byte"
            )
        if origin == profile_file:
            if path != profile_file or entry["source_sha256"] != source["profile_sha256"]:
                raise ValueError(
                    f"{label}: the source {profile_file} is not copied unchanged with the "
                    "recorded SHA-256"
                )
    if profile_file not in sources:
        raise ValueError(f"{label}: the source record does not list the source {profile_file}")
    if staged != dict(file_sha256s):
        differing = sorted(
            name for name in set(staged) | set(file_sha256s)
            if staged.get(name) != file_sha256s.get(name)
        )
        raise ValueError(
            f"{label}: the source record and the staged files disagree on "
            f"{', '.join(differing)}"
        )


def _hash(value: str, *, label: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _revision(value: str | None, *, label: str) -> None:
    if value is None or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"{label} must be a full source revision")


def _archive_file(root: Path, relative: str, *, prefix: str, label: str) -> Path:
    if "\\" in relative or relative.lower().startswith("file:"):
        raise ValueError(f"{label} path must use archive-relative forward slashes")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != prefix:
        raise ValueError(f"{label} path must remain beneath {prefix}/")
    target = root.joinpath(*path.parts)
    if not target.is_file() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{label} file is missing or outside the bundle: {relative}")
    return target


def _validate_profile(profile: ModelProfileProvenance) -> None:
    if not profile.profile_id or not profile.file_sha256s:
        raise ValueError("model profile provenance requires an id and exact file hashes")
    for relative, digest in profile.file_sha256s.items():
        if not relative or "\\" in relative or ".." in PurePosixPath(relative).parts:
            raise ValueError(f"invalid model profile file path: {relative!r}")
        _hash(digest, label=f"model profile file {relative}")
    if profile.provenance_kind == "trained_profile":
        _revision(profile.source_revision, label="trained profile source_revision")
        _revision(profile.training_revision, label="trained profile training_revision")
        if profile.data_manifest_sha256 is None or profile.model_manifest_sha256 is None:
            raise ValueError("trained profile provenance requires data and model manifest hashes")
        _hash(profile.data_manifest_sha256, label="data_manifest_sha256")
        _hash(profile.model_manifest_sha256, label="model_manifest_sha256")
    elif profile.provenance_kind == "local_checkpoint":
        # A model registered from a lone checkpoint carries no training history,
        # so every lineage field is null;
        # the checkpoint content is still attested through the file hashes
        # checked above. A non-null value would be a fabricated record, so refuse
        # it rather than publish provenance that does not exist.
        if any(
            value is not None
            for value in (
                profile.source_revision,
                profile.training_revision,
                profile.data_manifest_sha256,
                profile.model_manifest_sha256,
            )
        ):
            raise ValueError("local checkpoint provenance requires every lineage field to be null")
    elif profile.provenance_kind == "nnunet_cilium_artifact":
        # An nnU-Net cilium pack pins the trained fold by checkpoint, dataset,
        # and plans hashes rather than a data-manifest fold report, so
        # data_manifest_sha256 is null while the model manifest and the three
        # artifact hashes are required.
        _revision(profile.source_revision, label="nnU-Net cilium source_revision")
        _revision(profile.training_revision, label="nnU-Net cilium training_revision")
        if profile.model_manifest_sha256 is None:
            raise ValueError("nnU-Net cilium provenance requires a model manifest hash")
        _hash(profile.model_manifest_sha256, label="model_manifest_sha256")
        for label, value in (
            ("checkpoint_sha256", profile.checkpoint_sha256),
            ("dataset_json_sha256", profile.dataset_json_sha256),
            ("plans_sha256", profile.plans_sha256),
        ):
            if value is None:
                raise ValueError(f"nnU-Net cilium provenance requires {label}")
            _hash(value, label=label)
        if profile.held_out_evaluation is not None and not isinstance(
            profile.held_out_evaluation, Mapping
        ):
            raise ValueError("nnU-Net cilium held_out_evaluation must be a mapping")
        # The three artifact hashes must each be the hash of a file the profile
        # lists, so the recorded checkpoint is bound to bytes that are hashed.
        listed = set(profile.file_sha256s.values())
        for label, value in (
            ("checkpoint_sha256", profile.checkpoint_sha256),
            ("dataset_json_sha256", profile.dataset_json_sha256),
            ("plans_sha256", profile.plans_sha256),
        ):
            if value not in listed:
                raise ValueError(
                    f"nnU-Net cilium {label} of {profile.profile_id} is the hash of "
                    "no file the profile lists"
                )
    else:
        raise ValueError(f"unsupported model provenance kind: {profile.provenance_kind}")


def _wheel_identity(path: Path) -> tuple[str, str, tuple[str, ...]]:
    identity = read_wheel_identity(path)
    return identity.distribution, identity.version, identity.tags


def _validate_build_details(attestation: Mapping[str, object], *, role: str) -> None:
    for field in ("build_command", "builder_platform"):
        value = attestation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"attestation {field.replace('_', ' ')} is missing for {role}")
    timestamp = attestation.get("build_timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError(f"attestation build timestamp is missing for {role}")
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as err:
        raise ValueError(f"attestation build timestamp is invalid for {role}") from err
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"attestation build timestamp must include a timezone for {role}")


def _candidate_revision(candidate_id: str) -> str:
    suffix = candidate_id.rsplit("-", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{12,40}", suffix):
        raise ValueError("candidate id must end with its source revision")
    return suffix


def _validate_role_identity(artifact: ArtifactProvenance) -> None:
    expected_distribution = _ROLE_DISTRIBUTIONS[artifact.role]
    if artifact.distribution != expected_distribution:
        raise ValueError(
            f"artifact role {artifact.role} requires distribution "
            f"{expected_distribution}"
        )
    # Every bundle role is a pure-Python wheel; nothing in a bundle is compiled.
    if artifact.wheel_tags != ("py3-none-any",):
        raise ValueError(
            f"artifact role {artifact.role} requires wheel tags py3-none-any"
        )


def _validate_artifacts(
    root: Path,
    artifacts: Sequence[ArtifactProvenance],
    candidate_id: str,
    reviewed_revision: str,
) -> None:
    """Check every wheel artifact against its attestation and the archive.

    Every artifact must have been newly built from the reviewed revision.
    """

    roles = [artifact.role for artifact in artifacts]
    if len(roles) != len(set(roles)):
        raise ValueError("artifact roles must be unique; duplicate role found")
    if set(roles) != _ROLES:
        missing = sorted(_ROLES - set(roles))
        unexpected = sorted(set(roles) - _ROLES)
        note = (
            "; model weights are recorded as pack folders under models/, not as wheels"
            if any(role.startswith("model-") for role in unexpected)
            else ""
        )
        raise ValueError(
            f"required artifact roles are missing or unexpected; missing={missing} "
            f"unexpected={unexpected}{note}"
        )
    candidate_revision = _candidate_revision(candidate_id)
    _revision(reviewed_revision, label="reviewed candidate revision")
    if not reviewed_revision.startswith(candidate_revision):
        raise ValueError("candidate id does not match the full reviewed revision")
    for artifact in artifacts:
        _validate_role_identity(artifact)
        target = _archive_file(root, artifact.filename, prefix="wheels", label="artifact")
        if (
            target.stat().st_size != artifact.size_bytes
            or sha256_of_file(target) != artifact.sha256
        ):
            raise ValueError(f"artifact size or hash mismatch: {artifact.filename}")
        _hash(artifact.sha256, label=f"artifact {artifact.role}")
        _revision(artifact.build_source_revision, label=f"artifact {artifact.role} revision")
        attestation_path = _archive_file(
            root,
            artifact.build_attestation_path,
            prefix="attestations",
            label="attestation",
        )
        _hash(artifact.build_attestation_sha256, label="build_attestation_sha256")
        if sha256_of_file(attestation_path) != artifact.build_attestation_sha256:
            raise ValueError(f"attestation hash mismatch for {artifact.role}")
        wheel_distribution, wheel_version, wheel_tags = _wheel_identity(target)
        for label, recorded, actual in (
            ("distribution", artifact.distribution, wheel_distribution),
            ("version", artifact.version, wheel_version),
            ("wheel tags", artifact.wheel_tags, wheel_tags),
        ):
            if recorded != actual:
                raise ValueError(f"artifact {label} mismatch for {artifact.role}")
        attestation = read_yaml_document(attestation_path)
        if not isinstance(attestation, dict):
            raise ValueError(f"attestation for {artifact.role} must be a YAML mapping")
        if attestation.get("artifact_role") != artifact.role:
            raise ValueError(f"attestation role mismatch for {artifact.role}")
        if attestation.get("artifact_sha256") != artifact.sha256:
            raise ValueError(f"attestation artifact hash mismatch for {artifact.role}")
        for label, expected in (
            ("distribution", artifact.distribution),
            ("version", artifact.version),
            ("filename", target.name),
            ("wheel_tags", list(artifact.wheel_tags)),
        ):
            if attestation.get(label) != expected:
                readable_label = label.replace("_", " ")
                raise ValueError(f"attestation {readable_label} mismatch for {artifact.role}")
        if attestation.get("build_source_revision") != artifact.build_source_revision:
            raise ValueError(f"attestation revision mismatch for {artifact.role}")
        _validate_build_details(attestation, role=artifact.role)
        if attestation.get("build_mode") != "new":
            raise ValueError(f"unsupported build attestation mode for {artifact.role}")
        if artifact.build_source_revision != reviewed_revision:
            raise ValueError(
                "full reviewed revision does not match newly built "
                f"{artifact.role} artifact"
            )


def _pack_files(pack_dir: Path) -> dict[str, Path]:
    """Every file in a pack folder, keyed by its path relative to the folder."""

    found: dict[str, Path] = {}
    for directory, _folders, files in os.walk(pack_dir, followlinks=False):
        for name in files:
            path = Path(directory) / name
            found[path.relative_to(pack_dir).as_posix()] = path
    return found


def _pack_profile_id(pack_dir: Path, label: str) -> str:
    """The model id a pack folder declares in its profile.yaml."""

    path = pack_dir / "profile.yaml"
    if not path.is_file():
        raise ValueError(f"model pack {label} holds no profile.yaml")
    payload = read_yaml_document(path)
    value = payload.get("profile_id") if isinstance(payload, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model pack {label}: profile.yaml is missing profile_id")
    return value.strip()


def _validate_pack_attestation(root: Path, pack: ModelPackProvenance) -> None:
    label = f"model pack {pack.path}"
    attestation_path = _archive_file(
        root, pack.build_attestation_path, prefix="attestations", label="attestation"
    )
    _hash(pack.build_attestation_sha256, label=f"build_attestation_sha256 of {label}")
    if sha256_of_file(attestation_path) != pack.build_attestation_sha256:
        raise ValueError(f"attestation hash mismatch for {label}")
    attestation = read_yaml_document(attestation_path)
    if not isinstance(attestation, dict):
        raise ValueError(f"attestation for {label} must be a YAML mapping")
    for key, expected in (
        ("artifact_role", "model-pack"),
        ("model_role", pack.role),
        ("path", pack.path),
        ("build_source_revision", pack.build_source_revision),
        ("profile", profile_attestation_payload(pack.profile)),
    ):
        if attestation.get(key) != expected:
            raise ValueError(f"attestation {key.replace('_', ' ')} mismatch for {label}")
    validate_model_pack_source(
        attestation.get("source"),
        profile_id=pack.profile.profile_id,
        file_sha256s=pack.profile.file_sha256s,
        label=label,
    )
    _validate_build_details(attestation, role=label)
    if attestation.get("build_mode") != "new":
        raise ValueError(f"unsupported build attestation mode for {label}")


def _validate_pack_files(root: Path, pack: ModelPackProvenance) -> None:
    """Hash every file of one pack folder against its recorded set."""

    pack_dir = root.joinpath(*PurePosixPath(pack.path).parts)
    actual = _pack_files(pack_dir)
    expected = pack.profile.file_sha256s
    unlisted = sorted(set(actual) - set(expected))
    if unlisted:
        raise ValueError(
            f"model pack {pack.path} holds files its provenance does not list: "
            f"{', '.join(unlisted)}"
        )
    missing = sorted(set(expected) - set(actual))
    if missing:
        raise ValueError(
            f"model pack {pack.path} is missing files its provenance lists: "
            f"{', '.join(missing)}"
        )
    for relative in sorted(expected):
        if sha256_of_file(actual[relative]) != expected[relative]:
            raise ValueError(f"model pack {pack.path} file hash mismatch: {relative}")
    declared = _pack_profile_id(pack_dir, pack.path)
    if declared != pack.profile.profile_id:
        raise ValueError(
            f"model pack {pack.path} holds {declared!r}, not the recorded profile "
            f"{pack.profile.profile_id!r}"
        )


def _validate_pack_record(pack: ModelPackProvenance) -> None:
    """Check a pack record's role, folder and profile provenance, reading no files."""

    if pack.role not in MODEL_PACK_ROLES:
        raise ValueError(f"model pack {pack.path} has an unknown role {pack.role!r}")
    expected_path = model_pack_path(pack.role, pack.profile.profile_id)
    if pack.path != expected_path:
        raise ValueError(
            f"model pack {pack.profile.profile_id} must sit at {expected_path}, "
            f"not {pack.path}"
        )
    _validate_profile(pack.profile)


def verify_model_pack_folder(root: Path, pack: ModelPackProvenance) -> None:
    """Check one model pack folder under ``root`` against its provenance record.

    The record must be well formed, and the folder at its recorded path must
    hold exactly the recorded files, each hashing to its recorded SHA-256, and
    declare the recorded profile id. Raises ``ValueError`` naming the pack, and
    the file when one differs. This is the per-pack half of
    :func:`verify_bundle_provenance`, for a reader that needs one pack's
    verdict without hashing every other pack the bundle carries.
    """

    _validate_pack_record(pack)
    _validate_pack_files(Path(root), pack)


def _validate_model_packs(
    root: Path,
    packs: Sequence[ModelPackProvenance],
    reviewed_revision: str,
    *,
    require_packaged_line_up: bool,
) -> None:
    """Check every model pack record against its attestation and its folder.

    Every pack must have been staged from the reviewed revision, every pack
    folder in the bundle must be recorded, and every file in a recorded folder
    must match its recorded hash, with none added or removed.
    ``require_packaged_line_up`` insists the packs are exactly the profiles
    this code packages; that is the writer's check, because which models a
    release carries is decided when the release is cut, and an installed
    release verifying the bundle it is about to update to must accept whatever
    packs the newer bundle attests and hashes.
    """

    keys = [(pack.role, pack.profile.profile_id) for pack in packs]
    paths = [pack.path for pack in packs]
    if len(keys) != len(set(keys)) or len(paths) != len(set(paths)):
        raise ValueError("duplicate model pack in bundle provenance")
    for pack in packs:
        _validate_pack_record(pack)
        _revision(pack.build_source_revision, label=f"model pack {pack.path} revision")
        _validate_pack_attestation(root, pack)
        if pack.build_source_revision != reviewed_revision:
            raise ValueError(
                f"full reviewed revision does not match newly staged model pack {pack.path}"
            )

    on_disk = {
        path.relative_to(root).as_posix() for path in model_pack_directories(root)
    }
    gone = sorted(set(paths) - on_disk)
    if gone:
        raise ValueError(
            f"model pack {', '.join(gone)} recorded in bundle provenance is missing "
            "from the bundle"
        )
    unrecorded = sorted(on_disk - set(paths))
    if unrecorded:
        raise ValueError(
            f"model pack folder {', '.join(unrecorded)} is not recorded in bundle provenance"
        )
    for pack in packs:
        _validate_pack_files(root, pack)

    if not require_packaged_line_up:
        return
    for role in MODEL_PACK_ROLES:
        packaged = {pack.profile.profile_id for pack in packs if pack.role == role}
        required = required_bundle_profiles(role)
        if packaged != required:
            raise ValueError(
                f"{role} model packs must be exactly the packaged {role} profiles "
                f"{sorted(required)}; got {sorted(packaged)}"
            )


_MODEL_ROLE_PROFILES = {
    "cilium": RELEASE_CILIUM_PROFILE_IDS,
    "nucleus": RELEASE_NUCLEUS_PROFILE_IDS,
}


def required_bundle_profiles(role: str) -> frozenset[str]:
    """Return the annotator profile ids a bundle must carry for a model role.

    ``role`` is the short model role ``"cilium"`` or ``"nucleus"``. This is the
    single source the release cutter, the bundle-provenance writer, and their
    tests all read, so the required set cannot drift between them.
    """
    try:
        return frozenset(_MODEL_ROLE_PROFILES[role])
    except KeyError:
        raise ValueError(f"unknown model role: {role!r}") from None


def _record(cls: type, payload: Any, *, label: str) -> Any:
    """Build ``cls`` from a YAML mapping whose keys must be exactly its fields."""

    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a YAML mapping")
    allowed = {field.name for field in fields(cls)}
    required = {
        field.name
        for field in fields(cls)
        if field.default is MISSING and field.default_factory is MISSING
    }
    unexpected = sorted(set(payload) - allowed)
    missing = sorted(required - set(payload))
    if unexpected or missing:
        raise ValueError(f"{label} fields differ; missing={missing} unexpected={unexpected}")
    return cls(**payload)


def _profile_from_dict(payload: Any) -> ModelProfileProvenance:
    if not isinstance(payload, dict):
        raise ValueError("model profile record must be a YAML mapping")
    payload = dict(payload)
    payload["file_sha256s"] = dict(payload.get("file_sha256s") or {})
    return _record(ModelProfileProvenance, payload, label="model profile record")


def _artifact_from_dict(payload: Any) -> ArtifactProvenance:
    if not isinstance(payload, dict):
        raise ValueError("artifact record must be a YAML mapping")
    payload = dict(payload)
    payload["wheel_tags"] = tuple(payload.get("wheel_tags") or ())
    return _record(ArtifactProvenance, payload, label="artifact record")


def _model_pack_from_dict(payload: Any) -> ModelPackProvenance:
    if not isinstance(payload, dict):
        raise ValueError("model pack record must be a YAML mapping")
    payload = dict(payload)
    payload["profile"] = _profile_from_dict(payload.get("profile"))
    return _record(ModelPackProvenance, payload, label="model pack record")


def model_pack_record(root: Path, attestation_path: str) -> ModelPackProvenance:
    """The provenance record of the pack a bundle's attestation describes.

    ``attestation_path`` is the attestation's path relative to the bundle
    root, under ``attestations/``. The record carries what the attestation
    states (role, folder, profile provenance, stage revision) and the
    attestation's own SHA-256; the bundle provenance writer then checks it
    against the pack folder's bytes.
    """

    root = Path(root)
    path = _archive_file(root, attestation_path, prefix="attestations", label="attestation")
    attestation = read_yaml_document(path)
    if not isinstance(attestation, dict) or attestation.get("artifact_role") != "model-pack":
        raise ValueError(f"{attestation_path} is not a model pack attestation")
    return ModelPackProvenance(
        role=attestation.get("model_role"),
        path=attestation.get("path"),
        profile=_profile_from_dict(attestation.get("profile")),
        build_source_revision=attestation.get("build_source_revision"),
        build_attestation_path=attestation_path,
        build_attestation_sha256=sha256_of_file(path),
    )


def _read_provenance_payload(root: Path) -> dict:
    path = root / "bundle-provenance.yaml"
    if not path.is_file():
        raise ValueError("bundle-provenance.yaml is missing")
    payload = read_yaml_document(path)
    if not isinstance(payload, dict):
        raise ValueError("bundle-provenance.yaml must contain a mapping")
    return payload


def _model_packs_from_payload(payload: Mapping[str, Any]) -> tuple[ModelPackProvenance, ...]:
    return tuple(_model_pack_from_dict(pack) for pack in payload.get("model_packs") or ())


def read_model_pack_records(root: Path) -> tuple[ModelPackProvenance, ...]:
    """The model pack records of the ``bundle-provenance.yaml`` at ``root``.

    Each record is checked to be well formed (a known role, the folder
    ``models/<role>/<folder>`` its profile id names, complete profile
    provenance), but no file is hashed and no other part of the provenance is
    checked. :func:`verify_model_pack_folder` checks a pack folder against its
    record.
    """

    packs = _model_packs_from_payload(_read_provenance_payload(Path(root)))
    for pack in packs:
        _validate_pack_record(pack)
    return packs


def verify_bundle_provenance(root: Path) -> BundleProvenance:
    """Read and verify bundle provenance against current artifact bytes."""

    root = Path(root)
    payload = _read_provenance_payload(root)
    artifacts = tuple(
        _artifact_from_dict(artifact) for artifact in payload.get("artifacts") or ()
    )
    model_packs = _model_packs_from_payload(payload)
    record = BundleProvenance(
        candidate_id=payload["candidate_id"],
        revision=payload["revision"],
        artifacts=artifacts,
        model_packs=model_packs,
        manifest_sha256=payload["manifest_sha256"],
        lock_sha256=payload["lock_sha256"],
        transactional_metadata=dict(payload.get("transactional_metadata", {})),
    )
    _validate_artifacts(root, record.artifacts, record.candidate_id, record.revision)
    _validate_model_packs(
        root, record.model_packs, record.revision, require_packaged_line_up=False
    )
    for label, filename, expected in (
        ("manifest", "pixi.toml", record.manifest_sha256),
        ("lock", "pixi.lock", record.lock_sha256),
    ):
        _hash(expected, label=f"{label}_sha256")
        if sha256_of_file(root / filename) != expected:
            raise ValueError(f"{label} hash mismatch")
    required_metadata = {
        "owned-targets.yaml",
    }
    if set(record.transactional_metadata) != required_metadata:
        raise ValueError("bundle provenance requires exact transactional metadata")
    for filename, expected in record.transactional_metadata.items():
        _hash(expected, label=f"transactional metadata {filename}")
        if sha256_of_file(root / filename) != expected:
            raise ValueError(f"transactional metadata hash mismatch: {filename}")
    return record


__all__ = [
    "ArtifactProvenance",
    "BundleProvenance",
    "ModelPackProvenance",
    "ModelProfileProvenance",
    "REWRITTEN_PACK_FILES",
    "model_pack_path",
    "model_pack_record",
    "profile_attestation_payload",
    "read_model_pack_records",
    "required_bundle_profiles",
    "validate_model_pack_source",
    "verify_bundle_provenance",
    "verify_model_pack_folder",
]
