"""Install trained nnU-Net cilium packs and fine-tuned Cellpose-SAM nucleus checkpoints
into the user model root.

Copies only the inference-required files into
``<model_root>/<target_role>/<profile_id>/``, verifies source and staged copies, and
clears the profile cache so new models are selectable without restart.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import yaml

from ciliascope.hashing import sha256_of_file
from ciliascope.contracts.model_lineage import TrainingLineage
from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    MODEL_PROFILE_FILENAME,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
    ModelProfileEntry,
)
from ciliascope.inference.profiles.model_profile_store import (
    USER_MODEL_ROOT_ENV_VAR,
    clear_profile_cache,
)
from ciliascope.io.formats.nnunet_derived_channels import DERIVED_CHANNELS_RECORD_NAME
from ciliascope.io.yaml_files import read_yaml_document

_SAFE_MODEL_STORE_COMPONENT = re.compile(r"[A-Za-z0-9._-]+")


def _require_model_store_component(value: str, field_name: str) -> str:
    """Return a single safe filesystem component for model-store paths."""

    if (
        not value
        or value in {".", ".."}
        or _SAFE_MODEL_STORE_COMPONENT.fullmatch(value) is None
    ):
        raise ValueError(
            f"{field_name} must be a single filesystem-safe component containing "
            "only letters, digits, '.', '_' or '-'; got "
            f"{value!r}"
        )
    return value


def _contained_child(parent: Path, child_name: str) -> Path:
    parent_resolved = parent.resolve()
    child = (parent / child_name).resolve()
    if child.parent != parent_resolved:
        raise ValueError(
            f"model install path {child} escapes the model role root {parent_resolved}"
        )
    return child


def user_model_root() -> Path:
    """Return ``$CILIASCOPE_MODEL_ROOT`` when set, else ``~/.ciliascope/models``."""

    env_root = os.environ.get(USER_MODEL_ROOT_ENV_VAR, "").strip()
    if env_root:
        return Path(env_root)
    return Path.home() / ".ciliascope" / "models"


def _verify_artifact(artifact_dir: Path, entry: ModelProfileEntry) -> None:
    """Validate a staged ``cellpose_checkpoint_dir`` or ``nnunet_cilium_artifact``
    directory with SHA-256 checks.

    Raises ``ValueError`` for any other format.
    """

    if entry.artifact_format == "cellpose_checkpoint_dir":
        from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
            validate_cellpose_checkpoint_dir,
        )

        validate_cellpose_checkpoint_dir(artifact_dir, verify_hashes=True)
        return
    if entry.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
        from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
            validate_nnunet_cilium_artifact,
        )

        validate_nnunet_cilium_artifact(
            artifact_dir,
            verify_hashes=True,
            expected_checkpoint_sha256=entry.source_manifest_sha256,
        )
        return
    raise ValueError(
        f"cannot register {entry.profile_id!r}: no training run produces a "
        f"{entry.artifact_format!r} model pack"
    )


def _install_cellpose_checkpoint_payload(artifact_dir: Path, temp_dir: Path) -> None:
    """Copy a Cellpose-SAM checkpoint pack's profile and the checkpoint it names."""

    from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
        validate_cellpose_checkpoint_dir,
    )

    artifact = validate_cellpose_checkpoint_dir(artifact_dir, verify_hashes=True)
    for source_path in (artifact_dir / MODEL_PROFILE_FILENAME, artifact.checkpoint_path):
        shutil.copy2(source_path, temp_dir / source_path.name)


def _install_nnunet_cilium_payload(artifact_dir: Path, temp_dir: Path) -> None:
    """Copy only the inference payload of an nnU-Net cilium pack into ``temp_dir``.

    Includes ``profile.yaml``, ``model_manifest.yaml``, ``dataset.json``,
    ``plans.json``, optional ``derived_channels.yaml``, the declared fold checkpoint,
    and declared ensemble member checkpoints, omitting unused training checkpoints
    and fingerprints.
    """

    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumInferenceManifest,
    )

    manifest = NnUnetCiliumInferenceManifest.read_yaml(
        artifact_dir / MODEL_MANIFEST_FILENAME
    )
    # The copy keeps the model folder where the manifest it carries says it is.
    model_folder_rel = Path(*manifest.trained_model_folder_path.parts)
    src_folder = artifact_dir / model_folder_rel
    dst_folder = temp_dir / model_folder_rel
    dst_folder.mkdir(parents=True)
    for name in ("dataset.json", "plans.json"):
        shutil.copy2(src_folder / name, dst_folder / name)
    # Which derived plane each "noNorm" channel is; present only for a network
    # that takes one.
    derived_record = src_folder / DERIVED_CHANNELS_RECORD_NAME
    if derived_record.is_file():
        shutil.copy2(derived_record, dst_folder / DERIVED_CHANNELS_RECORD_NAME)
    fold_dirname = f"fold_{manifest.fold}"
    (dst_folder / fold_dirname).mkdir()
    shutil.copy2(
        src_folder / fold_dirname / manifest.checkpoint_name,
        dst_folder / fold_dirname / manifest.checkpoint_name,
    )
    # An ensemble pack predicts with every member, so each member checkpoint
    # the manifest lists travels with it.
    for member in manifest.ensemble_checkpoints:
        member_target = temp_dir / member.path
        member_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifact_dir / member.path, member_target)
    shutil.copy2(
        artifact_dir / MODEL_PROFILE_FILENAME, temp_dir / MODEL_PROFILE_FILENAME
    )
    shutil.copy2(
        artifact_dir / MODEL_MANIFEST_FILENAME, temp_dir / MODEL_MANIFEST_FILENAME
    )


def register_trained_model(
    artifact_dir: str | Path,
    *,
    model_root: str | Path | None = None,
    replace_existing: bool = True,
) -> ModelProfileEntry:
    """Install only inference files under the user model root. Verify the source and
    staged copy before replacing a pack. Refuse in-place registration and existing
    IDs unless replacement is enabled.
    """

    artifact_dir = Path(artifact_dir)
    if artifact_dir.is_file():
        # A path to the pack's manifest names the pack directory.
        artifact_dir = artifact_dir.parent
    profile_path = artifact_dir / MODEL_PROFILE_FILENAME
    if not profile_path.exists():
        raise FileNotFoundError(
            f"cannot register trained model: {profile_path} is missing; "
            "the artifact directory must contain a profile.yaml describing "
            "the profile"
        )

    payload = read_yaml_document(profile_path)
    if not isinstance(payload, dict):
        raise ValueError(
            f"{profile_path} must contain a YAML mapping describing the profile"
        )
    entry = ModelProfileEntry.from_dict(payload)
    if entry.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
        raise ValueError(
            f"cannot register {entry.profile_id!r}: conditioned cilium artifacts are "
            "not produced by any training run this package performs; install a "
            "published conditioned model pack by placing its directory under "
            "<model_root>/cilium/"
        )
    profile_id = _require_model_store_component(entry.profile_id, "profile_id")

    root = Path(model_root) if model_root is not None else user_model_root()
    role_root = root / entry.target_role
    role_root.mkdir(parents=True, exist_ok=True)
    install_dir = _contained_child(role_root, profile_id)
    if not replace_existing and install_dir.exists():
        raise FileExistsError(
            f"a {entry.target_role} model with profile id {profile_id!r} is already "
            f"installed at {install_dir}; a trained model is never written over another"
        )
    if install_dir.resolve() == artifact_dir.resolve():
        raise ValueError(
            "in-place model registration is not supported: train outside the "
            "scanned model root so registration can install a verified minimal "
            "payload without deleting run records or checkpoints"
        )

    # Validate the source before touching any prior install. A corrupt source
    # must not remove a previously selectable model.
    _verify_artifact(artifact_dir, entry)

    # Replace any prior install of the same profile id so re-training the
    # same job overwrites rather than colliding with a stale copy. The new copy
    # is verified in a temporary sibling before it is moved into place.
    temp_dir = _contained_child(role_root, f".{profile_id}.tmp")
    backup_dir = _contained_child(role_root, f".{profile_id}.previous")
    for stale in (temp_dir, backup_dir):
        if stale.exists():
            shutil.rmtree(stale)
    temp_dir.mkdir(parents=False)
    try:
        if entry.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
            _install_nnunet_cilium_payload(artifact_dir, temp_dir)
        else:
            _install_cellpose_checkpoint_payload(artifact_dir, temp_dir)
        _verify_artifact(temp_dir, entry)
    except Exception:
        shutil.rmtree(temp_dir)
        raise

    try:
        if install_dir.exists():
            shutil.move(str(install_dir), str(backup_dir))
        shutil.move(str(temp_dir), str(install_dir))
    except Exception:
        if install_dir.exists():
            shutil.rmtree(install_dir)
        if backup_dir.exists():
            shutil.move(str(backup_dir), str(install_dir))
        raise
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    # The scanned root now holds this model; drop any stale discovery cache
    # so a subsequent resolve in the same process finds it.
    clear_profile_cache()
    return entry


def _profile_entry_for_artifact_dir(artifact_dir: Path) -> ModelProfileEntry:
    if artifact_dir.is_file():
        artifact_dir = artifact_dir.parent
    profile_path = artifact_dir / MODEL_PROFILE_FILENAME
    if not profile_path.exists():
        raise FileNotFoundError(
            f"cannot register trained model: {profile_path} is missing; "
            "the artifact directory must contain a profile.yaml describing "
            "the profile"
        )
    payload = read_yaml_document(profile_path)
    if not isinstance(payload, dict):
        raise ValueError(
            f"{profile_path} must contain a YAML mapping describing the profile"
        )
    return ModelProfileEntry.from_dict(payload)


def register_cilium_artifact(
    artifact_dir: str | Path,
    *,
    model_root: str | Path | None = None,
    replace_existing: bool = True,
) -> ModelProfileEntry:
    """Install an ``nnunet_cilium_artifact`` pack for the ``"cilium"`` role via
    ``register_trained_model``.

    Raises ``FileNotFoundError`` if ``profile.yaml`` is missing or ``ValueError`` if
    ``target_role != "cilium"`` or ``artifact_format != "nnunet_cilium_artifact"``.
    """

    artifact_path = Path(artifact_dir)
    entry = _profile_entry_for_artifact_dir(artifact_path)
    if entry.target_role != "cilium":
        raise ValueError(
            "register-cilium-artifact requires a cilium profile, got "
            f"{entry.target_role!r}"
        )
    if entry.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT:
        raise ValueError(
            "register-cilium-artifact requires artifact_format "
            f"{NNUNET_CILIUM_ARTIFACT_FORMAT!r}, got {entry.artifact_format!r}"
        )
    return register_trained_model(
        artifact_path, model_root=model_root, replace_existing=replace_existing
    )


def register_cellpose_nucleus_checkpoint(
    checkpoint_path: str | Path,
    *,
    profile_id: str,
    display_name: str,
    intended_use: str,
    training_domain: str,
    aliases: Sequence[str] = (),
    model_root: str | Path | None = None,
    lineage: TrainingLineage | None = None,
    replace_existing: bool = True,
) -> ModelProfileEntry:
    """Package and install a fine-tuned Cellpose-SAM checkpoint file as a ``"nucleus"``
    profile.

    Writes a ``cellpose_checkpoint_dir`` pack (``profile.yaml`` with checkpoint
    filename, SHA-256, optional ``lineage``, ``role="local_intermediate"``,
    ``model_status="local_only"``, and ``runner_id="cellpose-sam-cpsam"``) and
    installs it via ``register_trained_model``. Raises ``FileNotFoundError`` if
    ``checkpoint_path`` is not a file or ``ValueError`` if its filename is not a
    single filesystem-safe component.
    """

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"cannot register nucleus checkpoint: {checkpoint_path} is not a file"
        )
    _require_model_store_component(checkpoint_path.name, "checkpoint filename")
    checkpoint_sha256 = sha256_of_file(checkpoint_path)
    entry = ModelProfileEntry(
        profile_id=profile_id,
        display_name=display_name,
        target_role="nucleus",
        runner_id="cellpose-sam-cpsam",
        model_family="Cellpose-SAM",
        artifact_format="cellpose_checkpoint_dir",
        role="local_intermediate",
        model_status="local_only",
        intended_use=intended_use,
        training_domain=training_domain,
        aliases=tuple(aliases),
        lineage=lineage,
    )
    manifest = entry.to_dict()
    manifest["checkpoint"] = {
        "filename": checkpoint_path.name,
        "sha256": checkpoint_sha256,
    }

    with tempfile.TemporaryDirectory(prefix="ciliascope-ckpt-assembly-") as assembly_root:
        assembled_dir = Path(assembly_root) / profile_id
        assembled_dir.mkdir()
        shutil.copy2(checkpoint_path, assembled_dir / checkpoint_path.name)
        (assembled_dir / MODEL_PROFILE_FILENAME).write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )
        return register_trained_model(
            assembled_dir, model_root=model_root, replace_existing=replace_existing
        )


__all__ = [
    "register_cilium_artifact",
    "register_cellpose_nucleus_checkpoint",
    "register_trained_model",
    "user_model_root",
]
