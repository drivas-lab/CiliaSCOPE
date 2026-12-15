"""Validator accepting built-in ``runner_builtin_default`` registry entries and
rejecting filesystem packs claiming that format.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.contracts.model_profiles import ModelProfileEntry


class BuiltinRunnerDefaultRejectedError(ValueError):
    """A discovered pack tried to declare runner_builtin_default."""


def accept_builtin_runner_default(entry: ModelProfileEntry):
    """Build an ``InferenceProfile`` with ``model_dir=None`` from a built-in registry
    entry.
    """

    from ciliascope.inference.profiles.model_profile_store import InferenceProfile

    return InferenceProfile(
        profile_id=entry.profile_id,
        target_role=entry.target_role,
        runner_id=entry.runner_id,
        model_family=entry.model_family,
        artifact_format=entry.artifact_format,
        display_name=entry.display_name,
        model_dir=None,
        role=entry.role,
        model_status=entry.model_status,
        intended_use=entry.intended_use,
        training_domain=entry.training_domain,
        evaluation_records=entry.evaluation_records,
        aliases=entry.aliases,
    )


def validate_filesystem_pack_must_reject(pack_dir: str | Path) -> None:
    """Raise: filesystem packs cannot declare runner_builtin_default."""

    raise BuiltinRunnerDefaultRejectedError(
        f"runner_builtin_default profiles are built-in only; "
        f"discovered pack {pack_dir} must declare a real artifact_format "
        "with a model_dir."
    )


__all__ = [
    "BuiltinRunnerDefaultRejectedError",
    "accept_builtin_runner_default",
    "validate_filesystem_pack_must_reject",
]
