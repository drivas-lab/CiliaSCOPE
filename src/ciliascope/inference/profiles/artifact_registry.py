"""Cilium model-picker view over ``ModelProfileStore`` discovery and default selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_profiles import normalize_model_status
from ciliascope.inference.profiles.model_profile_store import (
    InferenceProfile,
    ModelProfileStore,
    default_profile_id_among,
    filter_release_aware_profiles,
)


@dataclass(frozen=True)
class AvailableCiliumProfile:
    """Installed cilium model profile requiring an on-disk ``model_dir``.

    Normalizes ``model_status`` when set and coerces ``evaluation_records`` (``None``
    to ``()``) and ``unavailable_reasons`` to tuples on construction.
    """

    profile_id: str
    display_name: str
    model_dir: Path
    model_family: str
    artifact_format: str
    runner_id: str
    role: str | None = None
    model_status: str | None = None
    intended_use: str | None = None
    training_domain: str | None = None
    evaluation_records: tuple[str, ...] | None = ()
    source_manifest_sha256: str | None = None
    unavailable_reasons: tuple[str, ...] = ()
    held_out_note: str | None = None

    def __post_init__(self) -> None:
        if self.model_status is not None:
            object.__setattr__(
                self, "model_status", normalize_model_status(self.model_status)
            )
        object.__setattr__(
            self,
            "evaluation_records",
            () if self.evaluation_records is None else tuple(self.evaluation_records),
        )
        object.__setattr__(self, "unavailable_reasons", tuple(self.unavailable_reasons))


def discover_available_cilium_profiles(
    *,
    verify_hashes: bool = True,
) -> tuple[tuple[AvailableCiliumProfile, ...], tuple[str, ...]]:
    """Discover all installed cilium profiles (including annotation-assist) in a fresh
    store.

    Reads and optionally hashes packs on every call. Raises ``ValueError`` if any
    profile lacks ``model_dir``.
    """

    profiles, errors = ModelProfileStore(verify_hashes=verify_hashes).discover(
        "cilium", suppress_annotation_assist=False
    )
    return tuple(available_profile_from_store(profile) for profile in profiles), errors


def available_profile_from_store(
    profile: InferenceProfile,
) -> AvailableCiliumProfile:
    """Convert an ``InferenceProfile`` to an ``AvailableCiliumProfile``, raising
    ``ValueError`` if ``model_dir`` is ``None``.
    """

    if profile.model_dir is None:
        raise ValueError(f"cilium profile {profile.profile_id!r} has no model_dir")
    return AvailableCiliumProfile(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        model_dir=profile.model_dir,
        model_family=profile.model_family,
        artifact_format=profile.artifact_format,
        runner_id=profile.runner_id,
        role=profile.role,
        model_status=profile.model_status,
        intended_use=profile.intended_use,
        training_domain=profile.training_domain,
        evaluation_records=profile.evaluation_records,
        source_manifest_sha256=profile.source_manifest_sha256,
        unavailable_reasons=profile.unavailable_reasons,
        held_out_note=profile.held_out_note,
    )


def release_aware_cilium_profiles(
    *,
    profiles: Sequence[InferenceProfile],
    active_release: object | None,
) -> tuple[AvailableCiliumProfile, ...]:
    """Filter ``profiles`` against ``active_release`` via
    ``filter_release_aware_profiles`` and require ``model_dir``.
    """

    visible = filter_release_aware_profiles(profiles, active_release=active_release)
    return tuple(available_profile_from_store(profile) for profile in visible)


def default_cilium_profile_id(
    profiles: tuple[AvailableCiliumProfile, ...],
) -> str | None:
    """Return the default profile ID among ``profiles`` using
    ``default_profile_id_among("cilium", profiles)``.
    """

    return default_profile_id_among("cilium", profiles)


__all__ = [
    "AvailableCiliumProfile",
    "available_profile_from_store",
    "default_cilium_profile_id",
    "discover_available_cilium_profiles",
    "release_aware_cilium_profiles",
]
