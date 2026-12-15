"""Locate release.yaml manifests and verify installed models against their evaluation
digests, training revisions and artifact fingerprints. Report invalid manifests
separately.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path
from threading import RLock

import yaml

from ciliascope.contracts.evaluation_records import validate_evaluation_record_file
from ciliascope.contracts.model_profiles import ModelProfileEntry, ModelProfileRegistry
from ciliascope.contracts.model_releases import (
    MODEL_RELEASE_MANIFEST_FILENAME,
    ModelReleaseManifest,
    load_model_release_manifest,
)
from ciliascope.hashing import sha256_of_file
from ciliascope.inference.profiles.model_profile_store import (
    USER_MODEL_ROOT_ENV_VAR,
    InferenceProfile,
    ModelProfileStore,
    default_model_profile_store,
    install_root_for_prefix,
)


def _profile_entry_from_inference_profile(profile: InferenceProfile) -> ModelProfileEntry:
    return ModelProfileEntry(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        target_role=profile.target_role,
        runner_id=profile.runner_id,
        model_family=profile.model_family,
        artifact_format=profile.artifact_format,
        role=profile.role,
        model_status=profile.model_status,
        intended_use=profile.intended_use,
        training_domain=profile.training_domain,
        evaluation_records=profile.evaluation_records,
        aliases=profile.aliases,
        source_manifest_sha256=profile.source_manifest_sha256,
    )


def _release_relative_file(root: Path, relative_path: str) -> Path:
    release_root = root.resolve(strict=True)
    path = root / relative_path
    try:
        resolved = path.resolve(strict=True)
    except OSError as err:
        raise ValueError(
            f"evaluation record {relative_path!r} is not loadable relative to {root}"
        ) from err
    if not resolved.is_relative_to(release_root):
        raise ValueError(
            f"evaluation record {relative_path!r} resolves outside release directory "
            f"{root}"
        )
    if not resolved.is_file():
        raise ValueError(
            f"evaluation record {relative_path!r} is not a regular file "
            f"relative to {root}"
        )
    return resolved


@dataclass(frozen=True)
class DiscoveredModelRelease:
    """Validated ``ModelReleaseManifest`` paired with the ``manifest_path`` it was read
    from.
    """

    manifest: ModelReleaseManifest
    manifest_path: Path

    @property
    def release_id(self) -> str:
        """The manifest's release id."""
        return self.manifest.release_id

    @property
    def active(self) -> bool:
        """Whether the manifest marks this release active."""
        return self.manifest.active

    @property
    def models(self):
        """The manifest's model entries."""
        return self.manifest.models

    def active_release_payload(self) -> dict[str, object]:
        """Return the active-release summary dict with ``status="active"``,
        ``release_id``, ``models``, and ``errors=[]``.
        """
        return {
            "status": "active",
            "release_id": self.release_id,
            "models": [
                {
                    "target_role": entry.target_role,
                    "profile_id": entry.profile_id,
                    "artifact_format": entry.artifact_format,
                    "publication_status": entry.publication_status,
                    "artifact_fingerprint": entry.artifact_fingerprint,
                    "evaluation_record_paths": list(entry.evaluation_record_paths),
                }
                for entry in self.models
            ],
            "errors": [],
        }


class ModelReleaseStore:
    """Discover and validate ``release.yaml`` manifests without importing inference
    runtimes.

    Reuses ``profile_store`` (or builds one with ``verify_hashes`` and
    ``environment_prefix``) so release validation shares one profile-discovery pass.
    """

    def __init__(
        self,
        *,
        profile_store: ModelProfileStore | None = None,
        verify_hashes: bool = True,
        environment_prefix: str | os.PathLike[str] | None = None,
    ) -> None:
        self._environment_prefix = (
            None if environment_prefix is None else Path(environment_prefix)
        )
        self._profile_store = (
            profile_store
            if profile_store is not None
            else ModelProfileStore(
                verify_hashes=verify_hashes, environment_prefix=environment_prefix
            )
        )
        self._verify_hashes = bool(verify_hashes)
        self._cache: dict[
            tuple[str, str, int],
            tuple[tuple[DiscoveredModelRelease, ...], tuple[str, ...]],
        ] = {}
        self._lock = RLock()

    def _discovery_cache_key(self) -> tuple[str, str, int]:
        """Return ``(resolved_user_root, resolved_install_root,
        profile_store.cache_generation)`` for release caching. Invalidates cached
        releases whenever either root changes or the profile store cache is cleared.
        ``install_root`` is ``""`` outside a release install.
        """

        user_root_key = str(self._user_model_root().resolve())
        install_root = self._install_root()
        install_root_key = "" if install_root is None else str(install_root.resolve())
        return (
            user_root_key,
            install_root_key,
            self._profile_store.cache_generation,
        )

    def _install_root(self) -> Path | None:
        prefix = (
            Path(sys.prefix)
            if self._environment_prefix is None
            else self._environment_prefix
        )
        return install_root_for_prefix(prefix)

    def discover(self) -> tuple[tuple[DiscoveredModelRelease, ...], tuple[str, ...]]:
        """Return ``(releases, errors)`` in search order, cached per roots and
        profile-store generation. When any candidate manifest exists,
        profile-discovery errors precede manifest errors. Install-pack manifests are
        refused if their holding pack was not installed.
        """
        with self._lock:
            cache_key = self._discovery_cache_key()
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
            candidate_paths, candidate_errors = self._candidate_release_paths()
            install_paths, install_errors = self._install_release_paths()
            candidate_paths = (*install_paths, *candidate_paths)
            candidate_errors = (*install_errors, *candidate_errors)
            install_manifests = set(install_paths)
            existing_paths: list[Path] = []
            seen_paths: set[Path] = set()
            for manifest_path in candidate_paths:
                if not manifest_path.is_file():
                    continue
                try:
                    resolved = manifest_path.resolve()
                except FileNotFoundError:
                    resolved = manifest_path
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                existing_paths.append(manifest_path)
            if not existing_paths:
                result = ((), tuple(candidate_errors))
                self._cache[cache_key] = result
                return result

            profiles, errors = self._installed_profiles()
            errors.extend(candidate_errors)
            releases: list[DiscoveredModelRelease] = []
            # A manifest inside an install pack is read only when that pack
            # passed verification and is installed: its release.yaml is one of
            # the files the pack's provenance record hashes.
            installed_pack_dirs = {
                profile.model_dir
                for profile in profiles.values()
                if profile.model_dir is not None
            }
            for manifest_path in existing_paths:
                if (
                    manifest_path in install_manifests
                    and manifest_path.parent not in installed_pack_dirs
                ):
                    errors.append(
                        f"{manifest_path}: the model pack holding this release "
                        "manifest is not installed; the release is not read"
                    )
                    continue
                release, error = self._load_valid_release(
                    manifest_path,
                    profiles=profiles,
                )
                if release is None:
                    if error is not None:
                        errors.append(error)
                    continue
                releases.append(release)
            result = (tuple(releases), tuple(errors))
            self._cache[cache_key] = result
            return result

    def active_release(
        self,
    ) -> tuple[DiscoveredModelRelease | None, tuple[str, ...]]:
        """Return the sole active release and discovery errors, or ``(None, errors)``.

        When multiple valid manifests are active, returns ``None`` with a conflict
        error appended naming each release ID and path.
        """
        releases, errors = self.discover()
        active = [release for release in releases if release.active]
        if not active:
            return None, errors
        if len(active) > 1:
            conflict = (
                "multiple active release manifests discovered: "
                + ", ".join(
                    f"{release.release_id} at {release.manifest_path}"
                    for release in active
                )
            )
            return None, (*errors, conflict)
        return active[0], errors

    def clear_cache(self) -> None:
        """Forget discovered releases and the profile discovery they were
        checked against, so the next lookup reads the packs from disk again."""

        with self._lock:
            self._cache.clear()
            self._profile_store.clear_cache()

    def _installed_profiles(self) -> tuple[dict[tuple[str, str], InferenceProfile], list[str]]:
        profiles: dict[tuple[str, str], InferenceProfile] = {}
        errors: list[str] = []
        for target_role in ("nucleus", "cilium"):
            discovered, role_errors = self._profile_store.discover(target_role)
            errors.extend(role_errors)
            for profile in discovered:
                profiles[(profile.target_role, profile.profile_id)] = profile
        return profiles, errors

    def _candidate_release_paths(self) -> tuple[tuple[Path, ...], tuple[str, ...]]:
        paths: list[Path] = []
        entry_point_paths, entry_point_errors = self._entry_point_release_paths()
        paths.extend(entry_point_paths)
        paths.extend(self._filesystem_release_paths(self._user_model_root()))
        paths.extend(self._filesystem_release_paths(self._sys_prefix_artifact_root()))
        paths.extend(self._packaged_release_paths())
        paths.extend(self._filesystem_release_paths(self._source_checkout_external_root()))
        return tuple(paths), tuple(entry_point_errors)

    def _install_release_paths(self) -> tuple[tuple[Path, ...], tuple[str, ...]]:
        """Return candidate ``release.yaml`` paths only for packs recorded in
        ``bundle-provenance.yaml``.
        """

        root = self._install_root()
        if root is None:
            return (), ()
        from ciliascope.distribution.release.bundle_provenance import (
            read_model_pack_records,
        )

        try:
            records = read_model_pack_records(root)
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as err:
            return (), (
                f"{root / 'bundle-provenance.yaml'}: {type(err).__name__}: {err}; "
                "no release manifest in the install is read",
            )
        return tuple(
            root.joinpath(*pack.path.split("/")) / MODEL_RELEASE_MANIFEST_FILENAME
            for pack in records
        ), ()

    def _entry_point_release_paths(self) -> tuple[tuple[Path, ...], tuple[str, ...]]:
        paths: list[Path] = []
        errors: list[str] = []
        try:
            entry_points = metadata.entry_points()
        except Exception as err:
            return (), (f"model artifact entry point discovery failed: {err}",)
        if hasattr(entry_points, "select"):
            selected = entry_points.select(group="ciliascope.model_artifacts")
        else:  # pragma: no cover
            selected = entry_points.get("ciliascope.model_artifacts", ())
        for entry_point in selected:
            try:
                provider = entry_point.load()
                raw_paths = provider()
                candidates = self._coerce_provider_paths(raw_paths)
            except Exception as err:
                entry_name = getattr(entry_point, "name", "<unnamed>")
                errors.append(
                    f"model artifact entry point {entry_name!r} failed while "
                    f"probing releases: {type(err).__name__}: {err}"
                )
                continue
            for candidate in candidates:
                paths.extend(self._candidate_paths_near_artifact(candidate))
        return tuple(paths), tuple(errors)

    @staticmethod
    def _coerce_provider_paths(raw_paths: object) -> tuple[Path, ...]:
        if isinstance(raw_paths, str | os.PathLike):
            return (Path(raw_paths),)
        if isinstance(raw_paths, list | tuple):
            return tuple(Path(path) for path in raw_paths)
        raise TypeError("provider must return a path or a list/tuple of paths")

    @staticmethod
    def _candidate_paths_near_artifact(path: Path) -> tuple[Path, ...]:
        return (
            path / MODEL_RELEASE_MANIFEST_FILENAME,
            path.parent / MODEL_RELEASE_MANIFEST_FILENAME,
        )

    def _filesystem_release_paths(self, root: Path) -> tuple[Path, ...]:
        if not root.exists() or not root.is_dir():
            return ()
        return tuple(sorted(root.rglob(MODEL_RELEASE_MANIFEST_FILENAME)))

    def _packaged_release_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        try:
            root = resources.files("ciliascope").joinpath("artifacts")
        except Exception:
            return ()
        if root.is_dir():
            paths.extend(self._filesystem_release_paths(Path(str(root))))
        return tuple(paths)

    @staticmethod
    def _user_model_root() -> Path:
        env_root = os.environ.get(USER_MODEL_ROOT_ENV_VAR, "").strip()
        if env_root:
            return Path(env_root)
        return Path.home() / ".ciliascope" / "models"

    @staticmethod
    def _sys_prefix_artifact_root() -> Path:
        return Path(sys.prefix) / "share" / "ciliascope" / "artifacts"

    def _source_checkout_external_root(self) -> Path:
        return Path(__file__).resolve().parents[4] / "models" / "external_frozen"

    def _load_valid_release(
        self,
        manifest_path: Path,
        *,
        profiles: dict[tuple[str, str], InferenceProfile],
    ) -> tuple[DiscoveredModelRelease | None, str | None]:
        try:
            manifest = load_model_release_manifest(manifest_path)
            registry = ModelProfileRegistry(
                tuple(
                    _profile_entry_from_inference_profile(profile)
                    for profile in profiles.values()
                )
            )
            manifest.validate_profile_registry(registry)
            self._verify_release_artifacts(
                manifest,
                manifest_path=manifest_path,
                profiles=profiles,
            )
        except Exception as err:
            return None, f"{manifest_path}: {type(err).__name__}: {err}"
        return DiscoveredModelRelease(
            manifest=manifest,
            manifest_path=manifest_path,
        ), None

    def _verify_release_artifacts(
        self,
        manifest: ModelReleaseManifest,
        *,
        manifest_path: Path,
        profiles: dict[tuple[str, str], InferenceProfile],
    ) -> None:
        for entry in manifest.models:
            profile = profiles.get((entry.target_role, entry.profile_id))
            if profile is None:
                raise ValueError(
                    f"release profile {entry.profile_id!r} is not installed"
                )
            evidence_files = tuple(
                _release_relative_file(manifest_path.parent, evidence_path)
                for evidence_path in entry.evaluation_record_paths
            )
            if profile.model_dir is None:
                raise ValueError(
                    f"release profile {entry.profile_id!r} has no installed artifact directory"
                )
            release_root = manifest_path.parent.resolve(strict=True)
            for evidence_file in evidence_files:
                relative_evidence_path = evidence_file.relative_to(release_root)
                relative_evidence_text = relative_evidence_path.as_posix()
                expected_evidence_sha256 = entry.file_sha256.get(relative_evidence_text)
                if expected_evidence_sha256 is None:
                    raise ValueError(
                        "release evaluation records require file_sha256 for "
                        f"{relative_evidence_text!r}"
                    )
                if sha256_of_file(evidence_file) != expected_evidence_sha256:
                    raise ValueError(
                        "file_sha256 for release evaluation record "
                        f"{relative_evidence_text!r} does not match"
                    )
                evaluation_record = validate_evaluation_record_file(evidence_file)
                if evaluation_record.training_commit_sha is None:
                    raise ValueError(
                        "release evaluation records require training_commit_sha "
                        f"for {entry.profile_id!r}"
                    )
                if evaluation_record.artifact_fingerprint is None:
                    raise ValueError(
                        "release evaluation records require artifact_fingerprint "
                        f"for {entry.profile_id!r}"
                    )
                if evaluation_record.artifact_fingerprint != entry.artifact_fingerprint:
                    raise ValueError(
                        "evaluation record artifact_fingerprint does not match "
                        f"release entry for {entry.profile_id!r}"
                    )
            entry.verify_artifact_identity(
                profile.model_dir,
                verify_hashes=self._identity_check_hashes(),
            )

    def _identity_check_hashes(self) -> bool:
        """Return whether release artifact-identity checks must re-hash weight files.

        Skips re-hashing when ``self._verify_hashes`` is false or when the backing
        ``profile_store`` already hashed the packs during discovery.
        """

        if not self._verify_hashes:
            return False
        return not self._profile_store.verify_hashes


_default_store = ModelReleaseStore(profile_store=default_model_profile_store())


def active_model_release() -> tuple[DiscoveredModelRelease | None, tuple[str, ...]]:
    """:meth:`ModelReleaseStore.active_release` of the process's shared store."""
    return _default_store.active_release()


__all__ = [
    "DiscoveredModelRelease",
    "ModelReleaseStore",
    "active_model_release",
]
