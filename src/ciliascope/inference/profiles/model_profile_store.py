"""Discover profiles by role in priority order. Check entry points, bundled packs, user
models, shared installations, frozen checkout models and built-in defaults.
Deduplicate identical artifacts. Conflicting definitions disqualify the ID across all
sources.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from threading import RLock
from typing import Any

import yaml

from ciliascope.contracts.model_lineage import held_out_note
from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
    UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL,
    ModelProfileEntry,
    normalize_model_status,
)
from ciliascope.runtime.child_env import (
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
)
from ciliascope.io.yaml_files import read_yaml_document

MODEL_ARTIFACTS_ENTRY_POINT_GROUP = "ciliascope.model_artifacts"
USER_MODEL_ROOT_ENV_VAR = "CILIASCOPE_MODEL_ROOT"

# Where a release install keeps the environment the app runs from, relative to
# the install root, and the files that mark that root as a release install.
INSTALL_ENVIRONMENT_PARTS = (".pixi", "envs", "ciliascope")
INSTALL_ROOT_MARKERS = ("PLATFORM.txt", "bundle-provenance.yaml")

# What a person is told about a Cellpose-SAM checkpoint pack whose profile
# names the cilium role. CiliaSCOPE runs a Cellpose-SAM checkpoint only as a
# nucleus model: no cilium runner reads one.
CELLPOSE_CHECKPOINT_IN_CILIUM_ROLE_REFUSAL = (
    "This model pack is a Cellpose-SAM checkpoint, which CiliaSCOPE runs only "
    "as a nucleus model, but its profile.yaml names the cilium role."
)


@dataclass(frozen=True)
class InferenceProfile:
    """Role-keyed (``"nucleus"`` or ``"cilium"``) discoverable inference profile.

    Copies ``ModelProfileEntry`` fields and adds ``model_dir`` (``None`` for built-in
    runner defaults), ``checkpoint_sha256`` (weight digest for Cellpose-SAM packs),
    ``unavailable_reasons`` (empty when runnable), and ``held_out_note``. Normalizes
    ``model_status`` and converts ``unavailable_reasons`` to a tuple on construction.
    """

    profile_id: str
    target_role: str
    runner_id: str
    model_family: str
    artifact_format: str
    display_name: str
    model_dir: Path | None
    role: str
    model_status: str
    intended_use: str | None
    training_domain: str | None
    evaluation_records: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    source_manifest_sha256: str | None = None
    checkpoint_sha256: str | None = None
    unavailable_reasons: tuple[str, ...] = ()
    held_out_note: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_status", normalize_model_status(self.model_status))
        object.__setattr__(self, "unavailable_reasons", tuple(self.unavailable_reasons))


class ProfileUnknown(KeyError):
    """No profile (canonical or alias) matches the requested id within the role."""

    def __init__(self, *, target_role: str, profile_id: str) -> None:
        self.target_role = target_role
        self.profile_id = profile_id
        super().__init__(
            f"no {target_role} profile found for id {profile_id!r}"
        )


_PROMOTED_PRIORITY = {"methods_paper_default": 0, "paper_candidate": 1}


def install_root_for_prefix(prefix: str | os.PathLike[str]) -> Path | None:
    """Return the release install root owning ``<root>/.pixi/envs/ciliascope``, or
    ``None``.

    Requires both ``PLATFORM.txt`` and ``bundle-provenance.yaml`` at the root so a
    development checkout's pixi environment is not mistaken for a release install.
    """

    prefix = Path(prefix)
    parts = INSTALL_ENVIRONMENT_PARTS
    if len(prefix.parts) <= len(parts) or prefix.parts[-len(parts):] != parts:
        return None
    root = prefix.parents[len(parts) - 1]
    if all((root / marker).is_file() for marker in INSTALL_ROOT_MARKERS):
        return root
    return None


def _same_model_dir(left: Path | None, right: Path | None) -> bool:
    if left is None or right is None:
        return left == right
    try:
        return left.resolve() == right.resolve()
    except FileNotFoundError:
        return left == right


def _distinct_checkpoints(left: InferenceProfile, right: InferenceProfile) -> bool:
    """Whether both profiles name their weights by hash and the hashes differ."""

    return (
        left.checkpoint_sha256 is not None
        and right.checkpoint_sha256 is not None
        and left.checkpoint_sha256 != right.checkpoint_sha256
    )


def _same_profile_artifact(left: InferenceProfile, right: InferenceProfile) -> bool:
    """Return whether two discoveries sharing a ``profile_id`` represent the same model.
    When both carry ``checkpoint_sha256``, those digests decide exclusively.
    Otherwise, a matching resolved ``model_dir`` or matching
    ``source_manifest_sha256`` counts as the same artifact.
    """

    if _distinct_checkpoints(left, right):
        return False
    if left.checkpoint_sha256 is not None and left.checkpoint_sha256 == right.checkpoint_sha256:
        return True
    if _same_model_dir(left.model_dir, right.model_dir):
        return True
    if (
        left.source_manifest_sha256 is not None
        and right.source_manifest_sha256 is not None
        and left.source_manifest_sha256 == right.source_manifest_sha256
    ):
        return True
    return False


def _duplicate_profile_id_error(
    existing: InferenceProfile,
    duplicate: InferenceProfile,
) -> str:
    if _distinct_checkpoints(existing, duplicate):
        found = (
            f"names two different checkpoints: {existing.checkpoint_sha256} in "
            f"{existing.model_dir} and {duplicate.checkpoint_sha256} in "
            f"{duplicate.model_dir}"
        )
    else:
        found = (
            "was discovered in multiple artifact directories: "
            f"{existing.model_dir} and {duplicate.model_dir}"
        )
    return (
        f"Duplicate {existing.target_role} profile id {existing.profile_id!r} "
        f"{found}. Rename one so model selection and provenance stay "
        "unambiguous; the id is withheld until then."
    )


class ModelProfileStore:
    """Role-keyed discovery store for ``InferenceProfile`` entries.

    Controls SHA-256 verification via ``verify_hashes`` and release-install discovery
    via ``environment_prefix`` (``None`` reads ``sys.prefix`` at each scan).
    """

    def __init__(
        self,
        *,
        verify_hashes: bool = True,
        environment_prefix: str | os.PathLike[str] | None = None,
    ) -> None:
        self._verify_hashes = bool(verify_hashes)
        self._environment_prefix = (
            None if environment_prefix is None else Path(environment_prefix)
        )
        # One scan per role and roots, before the annotation-assist filter:
        # the filtered and unfiltered answers are views of the same scan, so
        # asking for both does not read (or hash) the packs twice.
        self._cache: dict[
            tuple[str, str, str],
            tuple[tuple[InferenceProfile, ...], tuple[str, ...]],
        ] = {}
        self._cache_generation = 0
        self._lock = RLock()
        self._registries_warmed = False

    @property
    def verify_hashes(self) -> bool:
        """Whether discovery hashes every pack file it offers against its record."""

        return self._verify_hashes

    @property
    def cache_generation(self) -> int:
        """How many times ``clear_cache`` has run; a reader that keeps results
        derived from this store's discovery keys them by this number."""

        return self._cache_generation

    def discover(
        self,
        target_role: str,
        *,
        suppress_annotation_assist: bool = True,
        model_root: str | os.PathLike[str] | None = None,
    ) -> tuple[tuple[InferenceProfile, ...], tuple[str, ...]]:
        """Return ``(profiles, errors)`` for ``"nucleus"`` or ``"cilium"`` in source
        priority order. Caches one raw scan per ``(target_role, resolved_user_root,
        resolved_install_root)`` until ``clear_cache()``. ``model_root`` overrides
        ``$CILIASCOPE_MODEL_ROOT`` (default ``~/.ciliascope/models``).
        ``suppress_annotation_assist=True`` drops ``annotation_assist_only`` cilium
        profiles once any other cilium profile is installed.
        """

        user_root = self._resolved_user_root(model_root)
        with self._lock:
            cache_key = self._discovery_cache_key(target_role, user_root=user_root)
            scanned = self._cache.get(cache_key)
            if scanned is None:
                scanned = self._scan(target_role, user_root)
                self._cache[cache_key] = scanned
            profiles, errors = scanned
            if suppress_annotation_assist:
                profiles = tuple(
                    _suppress_annotation_assist_fallbacks(target_role, list(profiles))
                )
            return profiles, errors

    def _scan(
        self, target_role: str, user_root: Path
    ) -> tuple[tuple[InferenceProfile, ...], tuple[str, ...]]:
        """Read every discovery source for ``target_role`` once, walking ``user_root``.

        Returns the profiles and the errors of packs that could not be read.
        """

        self._warm_registries_once()
        errors: list[str] = []
        seen: dict[str, InferenceProfile] = {}
        rejected: set[str] = set()

        def _add(new_profiles, new_errors):
            for profile in new_profiles:
                if profile.profile_id in rejected:
                    continue
                existing = seen.get(profile.profile_id)
                if existing is not None:
                    if _same_profile_artifact(existing, profile):
                        continue
                    errors.append(_duplicate_profile_id_error(existing, profile))
                    del seen[profile.profile_id]
                    rejected.add(profile.profile_id)
                    continue
                seen[profile.profile_id] = profile
            errors.extend(new_errors)

        # Keep the first copy of each artifact in discovery order.
        _add(*self._scan_entry_point_group(MODEL_ARTIFACTS_ENTRY_POINT_GROUP, target_role))
        _add(*self._scan_install_root(target_role))
        _add(*self._scan_user_root(target_role, user_root))
        _add(*self._scan_sys_prefix_root(target_role))
        _add(*self._scan_source_checkout_root(target_role))
        _add(*self._scan_builtin_registry(target_role))
        return tuple(seen.values()), tuple(errors)

    def clear_cache(self) -> None:
        """Forget every cached scan and advance :attr:`cache_generation`."""
        with self._lock:
            self._cache.clear()
            self._cache_generation += 1

    def _warm_registries_once(self) -> None:
        """Import built-in cilium and nucleus runner modules once before built-in
        profile discovery.
        """

        if self._registries_warmed:
            return
        from ciliascope.inference.runners import nucleus_runner
        from ciliascope.runtime import runner_contract

        runner_contract._scan_builtin_runners_once()
        nucleus_runner._scan_builtin_runners_once()
        self._registries_warmed = True

    def _scan_builtin_registry(
        self, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        from ciliascope.contracts.model_profiles import builtin_model_profile_registry
        from ciliascope.inference.profiles.artifact_validators.runner_builtin_default import (
            accept_builtin_runner_default,
        )

        registry = builtin_model_profile_registry()
        profiles: list[InferenceProfile] = []
        errors: list[str] = []
        for entry in registry.entries():
            if entry.target_role != target_role:
                continue
            if entry.artifact_format != "runner_builtin_default":
                continue
            # A built-in whose dependencies are not installed is an optional
            # extra and stays hidden, so the picker does not advertise
            # installs. One that is installed but cannot run on this computer
            # (no usable graphics card, or a device check that has not
            # answered yet) is listed with the reason, disabled.
            installed, reasons = self._builtin_runner_state(
                target_role, entry.runner_id
            )
            if not installed:
                continue
            profiles.append(
                replace(accept_builtin_runner_default(entry), unavailable_reasons=reasons)
            )
        return profiles, errors

    def _builtin_runner_state(
        self, target_role: str, runner_id: str
    ) -> tuple[bool, tuple[str, ...]]:
        """Return ``(installed, unavailable_reasons)`` for a built-in runner. For
        ``"nucleus"``, missing deps yield ``(False, ())`` and host blockers yield
        ``(True, reasons)``. Other roles return ``installed=False`` on any blocker.
        """

        if target_role != "nucleus":
            reasons = self._runner_unavailable_reasons(target_role, runner_id)
            return not reasons, reasons
        from ciliascope.errors import NucleusRunnerNotInstalled, NucleusRunnerUnknown
        from ciliascope.inference.runners import nucleus_runner

        try:
            nucleus_runner.get_nucleus_runner_info(runner_id)
        except NucleusRunnerNotInstalled as err:
            if err.missing_requirements:
                return False, ()
            return True, err.unavailable_reasons or (str(err),)
        except NucleusRunnerUnknown:
            return False, ()
        return True, ()

    def _scan_entry_point_group(
        self, group: str, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        profiles: list[InferenceProfile] = []
        errors: list[str] = []
        try:
            entry_points = metadata.entry_points()
        except Exception as err:
            return profiles, [f"{group}: {type(err).__name__}: {err}"]
        if hasattr(entry_points, "select"):
            selected = entry_points.select(group=group)
        else:  # pragma: no cover
            selected = entry_points.get(group, ())
        for entry_point in selected:
            label = f"{group}:{entry_point.name}"
            try:
                provider = entry_point.load()
                if not callable(provider):
                    raise TypeError("entry point did not load a callable provider")
                raw_paths = provider()
                if isinstance(raw_paths, (str, os.PathLike)):
                    candidates: tuple[Path, ...] = (Path(raw_paths),)
                elif isinstance(raw_paths, (list, tuple)):
                    candidates = tuple(Path(path) for path in raw_paths)
                else:
                    raise TypeError(
                        "provider must return a path or a list/tuple of paths"
                    )
            except Exception as err:
                errors.append(f"{label}: {type(err).__name__}: {err}")
                continue
            for candidate in candidates:
                pack_profiles, pack_errors = self._validate_pack(
                    candidate, target_role
                )
                profiles.extend(pack_profiles)
                errors.extend(pack_errors)
        return profiles, errors

    @staticmethod
    def _resolved_user_root(model_root: str | os.PathLike[str] | None = None) -> Path:
        """The user model root discovery walks: ``model_root`` when given, else
        ``$CILIASCOPE_MODEL_ROOT`` from the launch environment when set, else
        the per-user default."""

        if model_root is not None:
            return Path(model_root)
        env_root = os.environ.get(USER_MODEL_ROOT_ENV_VAR, "").strip()
        if env_root:
            return Path(env_root)
        return Path.home() / ".ciliascope" / "models"

    def install_root(self) -> Path | None:
        """The release install whose ``models/`` folder discovery reads, if any."""

        prefix = (
            Path(sys.prefix)
            if self._environment_prefix is None
            else self._environment_prefix
        )
        return install_root_for_prefix(prefix)

    def _discovery_cache_key(
        self, target_role: str, *, user_root: Path | None = None
    ) -> tuple[str, str, str]:
        """Return ``(target_role, resolved_user_root, resolved_install_root)`` for cache
        lookup. Resolves both roots to absolute paths so mid-process
        working-directory changes cannot collide. ``install_root`` is ``""`` outside
        a release install.
        """

        # Resolve to absolute paths so a relative root combined with a working
        # directory change mid-process keys to a distinct entry rather than
        # colliding on an identical relative string.
        if user_root is None:
            user_root = self._resolved_user_root()
        user_root_key = str(user_root.resolve())
        install_root = self.install_root()
        install_root_key = "" if install_root is None else str(install_root.resolve())
        return (target_role, user_root_key, install_root_key)

    def _scan_install_root(
        self, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        """Discover release-install packs under ``models/<target_role>/`` recorded in
        ``bundle-provenance.yaml``.

        Reports unrecorded, altered, or missing packs as errors without offering
        them. With ``verify_hashes`` enabled, files are hashed once against
        ``bundle-provenance.yaml`` and the pack validator then runs with
        ``verify_hashes=False`` to avoid double hashing.
        """

        root = self.install_root()
        if root is None:
            return [], []
        from ciliascope.distribution.release.bundle_provenance import (
            read_model_pack_records,
            verify_model_pack_folder,
        )

        record_path = root / "bundle-provenance.yaml"
        role_dir = root / "models" / target_role
        try:
            records = read_model_pack_records(root)
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as err:
            return [], [
                f"{record_path}: {type(err).__name__}: {err}; no model in "
                f"{role_dir} is offered"
            ]
        recorded = {pack.path: pack for pack in records if pack.role == target_role}
        profiles: list[InferenceProfile] = []
        errors: list[str] = []
        entries = sorted(role_dir.iterdir()) if role_dir.is_dir() else []
        for entry in entries:
            relative = f"models/{target_role}/{entry.name}"
            pack = recorded.pop(relative, None)
            if pack is None:
                errors.append(
                    f"{entry}: {relative} is not recorded in {record_path}; "
                    "it is not offered"
                )
                continue
            if self._verify_hashes:
                try:
                    verify_model_pack_folder(root, pack)
                except (OSError, ValueError) as err:
                    errors.append(f"{entry}: {err}; it is not offered")
                    continue
            pack_profiles, pack_errors = self._validate_pack(
                entry, target_role, verify_hashes=False
            )
            profiles.extend(pack_profiles)
            errors.extend(pack_errors)
        for relative in sorted(recorded):
            errors.append(
                f"{root.joinpath(*relative.split('/'))}: model pack {relative} "
                f"recorded in {record_path} is missing from the install"
            )
        return profiles, errors

    def _scan_user_root(
        self, target_role: str, user_root: Path
    ) -> tuple[list[InferenceProfile], list[str]]:
        return self._scan_filesystem_root(user_root / target_role, target_role)

    def _scan_sys_prefix_root(
        self, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        share_root = Path(sys.prefix) / "share" / "ciliascope" / "artifacts"
        return self._scan_filesystem_root(share_root / target_role, target_role)

    def _scan_source_checkout_root(
        self, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        external_root = self._source_checkout_external_root()
        return self._scan_filesystem_root(external_root / target_role, target_role)

    def _source_checkout_external_root(self) -> Path:
        return Path(__file__).resolve().parents[4] / "models" / "external_frozen"

    def _scan_filesystem_root(
        self, root: Path, target_role: str
    ) -> tuple[list[InferenceProfile], list[str]]:
        profiles: list[InferenceProfile] = []
        errors: list[str] = []
        if not root.exists() or not root.is_dir():
            return profiles, errors
        seen: dict[str, InferenceProfile] = {}
        rejected: set[str] = set()
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            pack_profiles, pack_errors = self._validate_pack(child, target_role)
            errors.extend(pack_errors)
            for profile in pack_profiles:
                if profile.profile_id in rejected:
                    continue
                existing = seen.get(profile.profile_id)
                if existing is not None:
                    if _same_model_dir(
                        existing.model_dir, profile.model_dir
                    ) and not _distinct_checkpoints(existing, profile):
                        continue
                    errors.append(_duplicate_profile_id_error(existing, profile))
                    profiles[:] = [
                        item
                        for item in profiles
                        if item.profile_id != profile.profile_id
                    ]
                    seen.pop(profile.profile_id, None)
                    rejected.add(profile.profile_id)
                    continue
                seen[profile.profile_id] = profile
                profiles.append(profile)
        return profiles, errors

    def _validate_pack(
        self,
        pack_dir: Path,
        target_role: str,
        *,
        verify_hashes: bool | None = None,
    ) -> tuple[list[InferenceProfile], list[str]]:
        """Validate one pack directory's ``profile.yaml`` for ``target_role``, returning
        ``(profiles, errors)``. Missing ``profile.yaml`` or a different
        ``target_role`` is skipped silently. ``verify_hashes`` overrides the store
        setting when not ``None``.
        """

        verify = self._verify_hashes if verify_hashes is None else bool(verify_hashes)
        manifest_path = pack_dir / "profile.yaml"
        if not manifest_path.exists():
            return [], []
        try:
            payload = self._read_manifest(pack_dir)
        except Exception as err:
            return [], [f"{pack_dir}: {type(err).__name__}: {err}"]
        if "target_role" not in payload:
            return [], [f"{pack_dir}: profile.yaml missing target_role"]
        if payload.get("target_role") != target_role:
            # Silent skip for wrong-role packs.
            return [], []
        artifact_format = payload.get("artifact_format")
        if artifact_format == "runner_builtin_default":
            from ciliascope.inference.profiles.artifact_validators.runner_builtin_default import (
                BuiltinRunnerDefaultRejectedError,
                validate_filesystem_pack_must_reject,
            )

            try:
                validate_filesystem_pack_must_reject(pack_dir)
            except BuiltinRunnerDefaultRejectedError as err:
                return [], [str(err)]
            # This path is not expected for rejected built-in default packs.
            return [], []
        if artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            from ciliascope.contracts.conditioned_artifacts import (
                ConditionedCiliumArtifactError,
                validate_conditioned_cilium_artifact,
            )

            try:
                manifest_entry = ModelProfileEntry.from_dict(payload)
                validate_conditioned_cilium_artifact(
                    pack_dir,
                    verify_hashes=verify,
                    expected_profile_id=manifest_entry.profile_id,
                    expected_artifact_fingerprint=(
                        manifest_entry.source_manifest_sha256
                        if verify
                        else None
                    ),
                    strict_ancestry=False,
                )
            except (
                ConditionedCiliumArtifactError,
                FileNotFoundError,
                KeyError,
                TypeError,
                ValueError,
                yaml.YAMLError,
            ) as err:
                return [], [f"{pack_dir}: {err}"]
            return [
                self._profile_from_entry(
                    manifest_entry,
                    model_dir=pack_dir,
                    unavailable_reasons=self._runner_unavailable_reasons(
                        target_role, manifest_entry.runner_id
                    ),
                )
            ], []
        if artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
            from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
                NnUnetCiliumArtifactError,
                validate_nnunet_cilium_artifact,
            )

            try:
                manifest_entry = ModelProfileEntry.from_dict(payload)
                validate_nnunet_cilium_artifact(
                    pack_dir,
                    verify_hashes=verify,
                    expected_checkpoint_sha256=(
                        manifest_entry.source_manifest_sha256
                        if verify
                        else None
                    ),
                )
            except (
                NnUnetCiliumArtifactError,
                FileNotFoundError,
                KeyError,
                TypeError,
                ValueError,
                yaml.YAMLError,
            ) as err:
                return [], [f"{pack_dir}: {err}"]
            return [
                self._profile_from_entry(
                    manifest_entry,
                    model_dir=pack_dir,
                    unavailable_reasons=self._runner_unavailable_reasons(
                        target_role, manifest_entry.runner_id
                    ),
                )
            ], []
        if artifact_format == "cellpose_checkpoint_dir":
            if target_role != "nucleus":
                return [], [f"{pack_dir}: {CELLPOSE_CHECKPOINT_IN_CILIUM_ROLE_REFUSAL}"]
            from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
                CellposeCheckpointArtifactError,
                validate_cellpose_checkpoint_dir,
            )

            try:
                manifest_entry = ModelProfileEntry.from_dict(payload)
                checkpoint = validate_cellpose_checkpoint_dir(
                    pack_dir, verify_hashes=verify
                )
            except (
                CellposeCheckpointArtifactError,
                KeyError,
                TypeError,
                ValueError,
            ) as err:
                return [], [f"{pack_dir}: {err}"]
            return [
                self._profile_from_entry(
                    manifest_entry,
                    model_dir=pack_dir,
                    checkpoint_sha256=checkpoint.checkpoint_sha256,
                    unavailable_reasons=self._runner_unavailable_reasons(
                        target_role, manifest_entry.runner_id
                    ),
                )
            ], []
        return [], [f"{pack_dir}: {UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL}"]

    @staticmethod
    def _read_manifest(pack_dir: Path) -> dict[str, Any]:
        path = pack_dir / "profile.yaml"
        if not path.exists():
            return {}
        payload = read_yaml_document(path)
        if payload is None:
            raise ValueError("profile.yaml must contain a YAML mapping")
        if not isinstance(payload, dict):
            raise ValueError("profile.yaml must contain a YAML mapping")
        return payload

    @staticmethod
    def _profile_from_entry(
        entry: ModelProfileEntry,
        *,
        model_dir: Path,
        checkpoint_sha256: str | None = None,
        unavailable_reasons: tuple[str, ...] = (),
    ) -> InferenceProfile:
        return InferenceProfile(
            profile_id=entry.profile_id,
            target_role=entry.target_role,
            runner_id=entry.runner_id,
            model_family=entry.model_family,
            artifact_format=entry.artifact_format,
            display_name=entry.display_name,
            model_dir=model_dir,
            role=entry.role,
            model_status=entry.model_status,
            intended_use=entry.intended_use,
            training_domain=entry.training_domain,
            evaluation_records=entry.evaluation_records,
            aliases=entry.aliases,
            source_manifest_sha256=entry.source_manifest_sha256,
            checkpoint_sha256=checkpoint_sha256,
            unavailable_reasons=unavailable_reasons,
            held_out_note=held_out_note(entry.lineage),
        )

    def _runner_unavailable_reasons(
        self, target_role: str, runner_id: str
    ) -> tuple[str, ...]:
        if target_role == "nucleus":
            from ciliascope.errors import NucleusRunnerNotInstalled, NucleusRunnerUnknown
            from ciliascope.inference.runners import nucleus_runner

            try:
                nucleus_runner.get_nucleus_runner_info(runner_id)
            except NucleusRunnerNotInstalled as err:
                if err.unavailable_reasons:
                    return err.unavailable_reasons
                return (str(err),)
            except NucleusRunnerUnknown as err:
                return (str(err),)
            return ()
        if target_role == "cilium":
            from ciliascope.runtime import runner_contract

            try:
                spec = runner_contract.get_inference_runner(runner_id)
            except KeyError:
                return (f"Runner {runner_id!r} is not registered.",)
            return runner_contract.runner_unavailable_reasons(spec)
        return (f"Runner {runner_id!r} is not registered for {target_role}.",)


_default_store = ModelProfileStore()


def _suppress_annotation_assist_fallbacks(
    target_role: str,
    profiles: list[InferenceProfile],
) -> list[InferenceProfile]:
    """Hide ``annotation_assist_only`` cilium profiles once any other cilium profile is
    present.

    Leaves non-cilium roles and sole annotation-assist cilium profiles untouched.
    """

    if target_role != "cilium":
        return profiles
    has_real_cilium_predictor = any(
        profile.model_status != "annotation_assist_only"
        for profile in profiles
    )
    if not has_real_cilium_predictor:
        return profiles
    return [
        profile
        for profile in profiles
        if profile.model_status != "annotation_assist_only"
    ]


def discover_available_profiles(
    target_role: str,
    *,
    include_annotation_assist: bool = False,
    model_root: str | os.PathLike[str] | None = None,
) -> tuple[tuple[InferenceProfile, ...], tuple[str, ...]]:
    """Return ``(profiles, errors)`` for ``target_role`` from the shared profile store.
    Omits ``annotation_assist_only`` cilium profiles when another cilium profile is
    installed unless ``include_annotation_assist=True``. ``model_root`` overrides the
    launch user model root.
    """

    return _default_store.discover(
        target_role,
        suppress_annotation_assist=not include_annotation_assist,
        model_root=model_root,
    )


def resolve_profile(
    target_role: str,
    profile_id: str,
    *,
    include_annotation_assist: bool = False,
    model_root: str | os.PathLike[str] | None = None,
) -> InferenceProfile:
    """Return the first discovered ``target_role`` profile matching ``profile_id`` by
    canonical ID or alias.

    Raises ``ProfileUnknown`` (a ``KeyError``) when none matches. Set
    ``include_annotation_assist=True`` to resolve an ``annotation_assist_only``
    cilium model even when other cilium models are installed.
    """

    profiles, _errors = _default_store.discover(
        target_role,
        suppress_annotation_assist=not include_annotation_assist,
        model_root=model_root,
    )
    for profile in profiles:
        if profile.profile_id == profile_id or profile_id in profile.aliases:
            return profile
    raise ProfileUnknown(target_role=target_role, profile_id=profile_id)


def default_profile_id(
    target_role: str, *, model_root: str | os.PathLike[str] | None = None
) -> str | None:
    """Return the default profile ID for ``target_role`` from the shared store, or
    ``None``. Excludes ``annotation_assist_only`` cilium fallbacks when another
    cilium profile is installed. Selection priority follows
    ``default_profile_id_among``.
    """

    profiles, _errors = _default_store.discover(target_role, model_root=model_root)
    return default_profile_id_among(target_role, profiles)


def default_profile_id_among(
    target_role: str,
    profiles: Sequence[InferenceProfile],
) -> str | None:
    """Prefer a unique methods-paper default over a paper candidate. Ties at the top
    give None. Otherwise prefer a unique bundled nucleus profile or a sole remaining
    profile. Ignore assist-only cilium profiles when alternatives exist.
    """

    profiles = _suppress_annotation_assist_fallbacks(target_role, list(profiles))
    prioritized = []
    for profile in profiles:
        priority = _PROMOTED_PRIORITY.get(profile.model_status)
        if priority is None:
            continue
        prioritized.append(
            (priority, profile.display_name.casefold(), profile.profile_id)
        )
    if prioritized:
        prioritized.sort()
        best_priority = prioritized[0][0]
        best = [item for item in prioritized if item[0] == best_priority]
        if len(best) == 1:
            return best[0][2]
        return None
    if target_role == "nucleus":
        bundled = _bundled_nucleus_profile_ids_among(profiles)
        if len(bundled) == 1:
            return bundled[0]
    # No promoted profile: fall back to the sole installed profile when
    # exactly one is available, regardless of model_status.
    if len(profiles) == 1:
        return profiles[0].profile_id
    return None


def _bundled_nucleus_profile_ids_among(
    profiles: Sequence[InferenceProfile],
) -> list[str]:
    """The ids among ``profiles`` that the release bundle ships as its nucleus model."""

    # Imported here: the release package imports profile validators from this
    # package, so a module-level import would be circular.
    from ciliascope.distribution.release.bundle_provenance import (
        required_bundle_profiles,
    )

    bundled_ids = required_bundle_profiles("nucleus")
    return sorted(
        {profile.profile_id for profile in profiles if profile.profile_id in bundled_ids}
    )


def nucleus_runner_id_for_profile_id(
    profile_id: str, *, model_root: str | os.PathLike[str] | None = None
) -> str:
    """Return the ``runner_id`` for a nucleus canonical ``profile_id``.

    Checks the built-in registry then discovered nucleus profiles (canonical IDs
    only, not aliases), returning ``profile_id`` verbatim if unmatched for injected
    runners.
    """

    from ciliascope.contracts.model_profiles import builtin_model_profile_registry

    try:
        return builtin_model_profile_registry().require(profile_id).runner_id
    except KeyError:
        pass
    profiles, _errors = _default_store.discover("nucleus", model_root=model_root)
    for profile in profiles:
        if profile.profile_id == profile_id:
            return profile.runner_id
    return profile_id


def nucleus_checkpoint_path_for_profile_id(
    profile_id: str, *, model_root: str | os.PathLike[str] | None = None
) -> str | None:
    """Return the on-disk checkpoint path for a canonical ``cellpose_checkpoint_dir``
    nucleus profile, or ``None``.

    Re-verifies the checkpoint SHA-256 on disk before returning and raises
    ``CellposeCheckpointArtifactError`` if validation or hashing fails.
    """

    profiles, _errors = _default_store.discover("nucleus", model_root=model_root)
    for profile in profiles:
        if profile.profile_id != profile_id:
            continue
        if profile.artifact_format != "cellpose_checkpoint_dir":
            return None
        if profile.model_dir is None:
            return None
        from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
            validate_cellpose_checkpoint_dir,
        )

        artifact = validate_cellpose_checkpoint_dir(
            profile.model_dir, verify_hashes=True
        )
        return str(artifact.checkpoint_path)
    return None


def nucleus_dispatch_extra_env(
    profile_id: str, *, model_root: str | os.PathLike[str] | None = None
) -> dict[str, str]:
    """Build the child env overlay pinning ``CILIASCOPE_NUCLEUS_PROFILE_ID`` for
    ``profile_id``.

    Adds ``CILIASCOPE_NUCLEUS_CHECKPOINT_PATH`` for ``cellpose_checkpoint_dir`` packs
    after re-verifying the checkpoint hash. Raises
    ``CellposeCheckpointArtifactError`` on mismatch.
    """

    extra_env = {NUCLEUS_PROFILE_ID_ENV_VAR: profile_id}
    checkpoint_path = nucleus_checkpoint_path_for_profile_id(
        profile_id, model_root=model_root
    )
    if checkpoint_path is not None:
        extra_env[NUCLEUS_CHECKPOINT_PATH_ENV_VAR] = checkpoint_path
    return extra_env


def cilium_profile_manifest(
    profile_id: str | None, *, model_root: str | os.PathLike[str] | None = None
):
    """Read ``model_manifest.yaml`` for cilium ``profile_id`` (canonical or alias)
    without importing torch or nnU-Net.

    Returns ``None`` when ``profile_id`` is blank, unknown, not an
    ``nnunet_cilium_artifact``, lacks ``model_dir``, or raises
    ``NnUnetCiliumArtifactError``.
    """

    if profile_id is None or not str(profile_id).strip():
        return None
    try:
        profile = resolve_profile(
            "cilium", str(profile_id).strip(), model_root=model_root
        )
    except ProfileUnknown:
        return None
    if profile.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT or profile.model_dir is None:
        return None
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumArtifactError,
        NnUnetCiliumInferenceManifest,
    )

    try:
        return NnUnetCiliumInferenceManifest.read_yaml(
            profile.model_dir / MODEL_MANIFEST_FILENAME
        )
    except NnUnetCiliumArtifactError:
        return None


def cilium_profile_supported_markers(
    profile_id: str | None, *, model_root: str | os.PathLike[str] | None = None
) -> tuple[str, ...]:
    """Return the cilium-body marker IDs trained into ``profile_id`` in
    primary-then-secondary order.

    Falls back to ``(CILIUM_MODEL_BINDING.required_marker_id,)`` when no readable
    nnU-Net manifest is available.
    """

    from ciliascope.knowledge.channels.input_bindings import CILIUM_MODEL_BINDING

    manifest = cilium_profile_manifest(profile_id, model_root=model_root)
    if manifest is None:
        return (CILIUM_MODEL_BINDING.required_marker_id,)
    if manifest.secondary_cilium_role is not None:
        return (manifest.cilium_role, manifest.secondary_cilium_role)
    return (manifest.cilium_role,)


def cilium_runner_role_kwarg(
    profile_id: str | None,
    marker_id: str | None,
    *,
    model_root: str | os.PathLike[str] | None = None,
) -> dict[str, object]:
    """Return ``{"cilium_role": marker_id}`` when ``profile_id`` is a 3-slot nnU-Net
    pack run on its secondary stain.

    Returns ``{}`` for 2-slot packs, non-nnU-Net runners, missing markers, or
    primary-stain runs.
    """

    if not marker_id:
        return {}
    manifest = cilium_profile_manifest(profile_id, model_root=model_root)
    if manifest is None or manifest.secondary_cilium_role is None:
        return {}
    if marker_id == manifest.secondary_cilium_role:
        return {"cilium_role": manifest.secondary_cilium_role}
    return {}


def is_unreleased_methods_default(
    *,
    profile: InferenceProfile,
    published_defaults: set[tuple[str, str]],
) -> bool:
    """Return whether ``profile`` claims ``methods_paper_default`` without appearing in
    ``published_defaults``.

    Checks both ``profile.role`` and ``profile.model_status`` against ``(target_role,
    profile_id)`` pairs in ``published_defaults``.
    """

    is_methods_default = (
        profile.role == "methods_paper_default"
        or profile.model_status == "methods_paper_default"
    )
    if not is_methods_default:
        return False
    return (profile.target_role, profile.profile_id) not in published_defaults


def filter_release_aware_profiles(
    profiles: Sequence[InferenceProfile],
    *,
    active_release: object | None,
) -> tuple[InferenceProfile, ...]:
    """Filter ``profiles`` in input order, hiding ``methods_paper_default`` claims not
    published in ``active_release``. Only ``active_release.models`` entries with
    ``publication_status == "published_default"`` count as published. ``None`` hides
    every ``methods_paper_default`` profile.
    """

    published_defaults = {
        (entry.target_role, entry.profile_id)
        for entry in getattr(active_release, "models", ())
        if entry.publication_status == "published_default"
    }
    return tuple(
        profile
        for profile in profiles
        if not is_unreleased_methods_default(
            profile=profile,
            published_defaults=published_defaults,
        )
    )


def model_root_in(env: Mapping[str, str]) -> Path | None:
    """Read ``CILIASCOPE_MODEL_ROOT`` from a child-env mapping, or ``None`` when unset
    or blank.
    """

    raw = str(env.get(USER_MODEL_ROOT_ENV_VAR, "")).strip()
    return Path(raw) if raw else None


def default_model_profile_store() -> ModelProfileStore:
    """The process's shared profile store, which the module functions read."""

    return _default_store


def clear_profile_cache() -> None:
    """Clear the shared store's discovery cache."""
    _default_store.clear_cache()


__all__ = [
    "CELLPOSE_CHECKPOINT_IN_CILIUM_ROLE_REFUSAL",
    "InferenceProfile",
    "ModelProfileStore",
    "ProfileUnknown",
    "cilium_profile_manifest",
    "cilium_profile_supported_markers",
    "cilium_runner_role_kwarg",
    "clear_profile_cache",
    "default_model_profile_store",
    "default_profile_id",
    "default_profile_id_among",
    "discover_available_profiles",
    "filter_release_aware_profiles",
    "is_unreleased_methods_default",
    "model_root_in",
    "nucleus_checkpoint_path_for_profile_id",
    "nucleus_dispatch_extra_env",
    "nucleus_runner_id_for_profile_id",
    "resolve_profile",
]
