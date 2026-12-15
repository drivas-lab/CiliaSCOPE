"""Producing-model identity for inference profile outputs."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Protocol

import ciliascope
from ciliascope.contracts.conditioned_artifacts import (
    validate_conditioned_cilium_artifact,
)
from ciliascope.contracts.sample_package import ProducingModelIdentity
from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
    validate_cellpose_checkpoint_dir,
)


class ProducingIdentityProfile(Protocol):
    """Profile fields needed to identify a model-authored mask."""

    profile_id: str
    runner_id: str
    artifact_format: str
    model_dir: Path | None


_CELLPOSE_CHECKPOINT_DIR = "cellpose_checkpoint_dir"
_CONDITIONED_CILIUM_ARTIFACT = "conditioned_cilium_artifact"
_NNUNET_CILIUM_ARTIFACT = "nnunet_cilium_artifact"
_RUNNER_BUILTIN_DEFAULT = "runner_builtin_default"

_BUILTIN_RUNNER_PACKAGES = {
    "watershed-otsu-distance": "ciliascope",
    "cellpose-sam-cpsam": "cellpose",
}


def producing_model_identity_for_profile(
    profile: ProducingIdentityProfile,
    *,
    target_role: str | None = None,
) -> ProducingModelIdentity:
    """Identify verified Cellpose-SAM and nnU-Net packs by checkpoint SHA-256 and
    conditioned cilium packs by artifact fingerprint. Built-ins use the runtime
    package and version, which can be absent for an unbuilt CiliaSCOPE checkout.
    """

    resolved_target_role = _target_role(profile, explicit_target_role=target_role)
    if profile.artifact_format == _CELLPOSE_CHECKPOINT_DIR:
        artifact = validate_cellpose_checkpoint_dir(
            _required_model_dir(profile),
            verify_hashes=True,
        )
        return _content_hash_identity(
            profile,
            target_role=resolved_target_role,
            content_sha256_kind="checkpoint_sha256",
            content_sha256=artifact.checkpoint_sha256,
        )
    if profile.artifact_format == _CONDITIONED_CILIUM_ARTIFACT:
        artifact = validate_conditioned_cilium_artifact(
            _required_model_dir(profile),
            verify_hashes=True,
            expected_profile_id=profile.profile_id,
            strict_ancestry=False,
        )
        return _content_hash_identity(
            profile,
            target_role=resolved_target_role,
            content_sha256_kind="cilium_artifact_fingerprint",
            content_sha256=artifact.artifact_fingerprint,
        )
    if profile.artifact_format == _NNUNET_CILIUM_ARTIFACT:
        from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
            validate_nnunet_cilium_artifact,
        )

        artifact = validate_nnunet_cilium_artifact(
            _required_model_dir(profile),
            verify_hashes=True,
        )
        return _content_hash_identity(
            profile,
            target_role=resolved_target_role,
            content_sha256_kind="checkpoint_sha256",
            content_sha256=artifact.checkpoint_sha256,
        )
    if profile.artifact_format == _RUNNER_BUILTIN_DEFAULT:
        runtime_package = _runtime_package_for_builtin(profile)
        runtime_version = _package_version(runtime_package)
        if runtime_version is None and runtime_package != "ciliascope":
            raise ValueError(
                "runner_builtin_default profile identities require a runtime "
                f"package version for {runtime_package!r}"
            )
        return ProducingModelIdentity(
            profile_id=profile.profile_id,
            target_role=resolved_target_role,
            runner_id=profile.runner_id,
            artifact_format=profile.artifact_format,
            identity_kind="runner_builtin",
            runtime_package=runtime_package,
            runtime_package_version=runtime_version,
        )
    raise ValueError(
        f"unsupported artifact_format for producing model identity: "
        f"{profile.artifact_format!r}"
    )


def _content_hash_identity(
    profile: ProducingIdentityProfile,
    *,
    target_role: str,
    content_sha256_kind: str,
    content_sha256: str,
) -> ProducingModelIdentity:
    return ProducingModelIdentity(
        profile_id=profile.profile_id,
        target_role=target_role,
        runner_id=profile.runner_id,
        artifact_format=profile.artifact_format,
        identity_kind="content_hash",
        content_sha256_kind=content_sha256_kind,
        content_sha256=content_sha256,
    )


def _required_model_dir(profile: ProducingIdentityProfile) -> Path:
    if profile.model_dir is None:
        raise ValueError(
            f"{profile.artifact_format} profile {profile.profile_id!r} "
            "requires model_dir for producing-model identity"
        )
    return profile.model_dir


def _target_role(
    profile: ProducingIdentityProfile,
    *,
    explicit_target_role: str | None,
) -> str:
    if explicit_target_role is not None:
        return explicit_target_role
    target_role = getattr(profile, "target_role", None)
    if not isinstance(target_role, str) or not target_role:
        raise ValueError(
            f"profile {profile.profile_id!r} requires target_role for "
            "producing-model identity"
        )
    return target_role


def _runtime_package_for_builtin(profile: ProducingIdentityProfile) -> str:
    package_name = _BUILTIN_RUNNER_PACKAGES.get(profile.runner_id)
    if package_name is None:
        raise ValueError(
            "runner_builtin_default profile identities require a known runtime "
            f"package for runner_id {profile.runner_id!r}"
        )
    return package_name


def _package_version(package_name: str) -> str | None:
    """Return the installed version of ``package_name``, or ``None`` if unavailable.

    Uses ``ciliascope.provenance_version`` for ``"ciliascope"`` (``None`` in an
    unbuilt source checkout) and ``importlib.metadata.version`` for other packages.
    """
    if package_name == "ciliascope":
        return ciliascope.provenance_version
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


__all__ = ["producing_model_identity_for_profile"]
