"""Release manifests for active and published model selection."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from ciliascope.io.yaml_files import read_yaml

from .serde import ContractMixin
from .validators import optional_sha256, require_sha256, require_text
from .model_profiles import (
    ARTIFACT_FORMATS,
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    TARGET_ROLES,
    UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL,
    ModelProfileRegistry,
)
from .provenance import PLACEHOLDER_PROVENANCE_VALUES

MODEL_RELEASE_MANIFEST_FILENAME = "release.yaml"
PUBLICATION_STATUSES = frozenset(
    {
        "annotation_assist",
        "comparison_candidate",
        "paper_candidate",
        "published_default",
    }
)
PROMOTED_PUBLICATION_STATUSES = frozenset(
    {"paper_candidate", "published_default"}
)
_PUBLISHED_PROFILE_STATUS_BY_RELEASE_STATUS = {
    "annotation_assist": "annotation_assist_only",
    "comparison_candidate": "comparison_only",
    "paper_candidate": "paper_candidate",
    "published_default": "methods_paper_default",
}
_PUBLISHED_PROFILE_ROLE_BY_RELEASE_STATUS = {
    "annotation_assist": "annotation_assist",
    "comparison_candidate": "comparison_candidate",
    "paper_candidate": "paper_candidate",
    "published_default": "methods_paper_default",
}


def _check_no_placeholder_text(value: object, *, path: str) -> None:
    if isinstance(value, str):
        lower = value.strip().lower()
        tokens = {
            token
            for token in (
                "".join(ch if ch.isalnum() else " " for ch in lower)
            ).split()
        }
        has_n_a_placeholder = re.search(r"(^|[^a-z0-9])n/a([^a-z0-9]|$)", lower)
        if (
            lower in PLACEHOLDER_PROVENANCE_VALUES
            or has_n_a_placeholder
            or tokens.intersection(PLACEHOLDER_PROVENANCE_VALUES - {"n/a"})
        ):
            raise ValueError(f"{path} contains placeholder text: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _check_no_placeholder_text(key, path=f"{path}.{key}")
            _check_no_placeholder_text(item, path=f"{path}.{key}")
        return
    if isinstance(value, tuple | list):
        for index, item in enumerate(value):
            _check_no_placeholder_text(item, path=f"{path}[{index}]")


def _check_yaml_value(value: object, *, path: str) -> None:
    if value is None or isinstance(value, str | int | float | bool):
        return
    if isinstance(value, tuple | list):
        for index, item in enumerate(value):
            _check_yaml_value(item, path=f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _check_yaml_value(item, path=f"{path}.{key}")
        return
    raise TypeError(f"{path} must contain YAML-serializable values")


def _tuple_of_text(raw: object, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, tuple | list):
        raise TypeError(f"{field_name} must be a list or tuple")
    values: list[str] = []
    for index, value in enumerate(raw):
        if not isinstance(value, str):
            raise TypeError(f"{field_name}[{index}] must be a str")
        values.append(require_text(value, f"{field_name}[{index}]"))
    return tuple(values)


def _tuple_of_package_relative_paths(raw: object, field_name: str) -> tuple[str, ...]:
    paths = _tuple_of_text(raw, field_name)
    for path in paths:
        posix_candidate = PurePosixPath(path)
        windows_candidate = PureWindowsPath(path)
        if (
            posix_candidate.is_absolute()
            or windows_candidate.is_absolute()
            or windows_candidate.drive
            or ".." in posix_candidate.parts
            or ".." in windows_candidate.parts
        ):
            raise ValueError(
                f"{field_name} entries must be relative paths inside the release "
                f"directory, got {path!r}"
            )
    return paths


def _file_hashes(raw: object) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError("file_sha256 must be a mapping")
    hashes: dict[str, str] = {}
    for key, value in raw.items():
        name = _tuple_of_package_relative_paths((key,), "file_sha256 key")[0]
        digest = require_text(value, f"file_sha256[{name!r}]")
        require_sha256(digest, f"file_sha256[{name!r}]")
        hashes[name] = digest
    return hashes


@dataclass(frozen=True)
class ModelReleaseEntry:
    """One model selected by a release manifest for a target role."""

    target_role: str
    profile_id: str
    artifact_format: str
    artifact_fingerprint: str | None
    publication_status: str
    evaluation_record_paths: tuple[str, ...] = ()
    weights_sha256: str | None = None
    # SHA-256 of release-side files, keyed by their path relative to the
    # release directory; the release store checks each evaluation record
    # against its entry here before reading it.
    file_sha256: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "target_role",
            require_text(self.target_role, "target_role"),
        )
        if self.target_role not in TARGET_ROLES:
            raise ValueError(
                f"target_role must be one of {sorted(TARGET_ROLES)}, "
                f"got {self.target_role!r}"
            )
        object.__setattr__(
            self,
            "profile_id",
            require_text(self.profile_id, "profile_id"),
        )
        object.__setattr__(
            self,
            "artifact_format",
            require_text(self.artifact_format, "artifact_format"),
        )
        if self.artifact_format not in ARTIFACT_FORMATS:
            raise ValueError(UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL)
        object.__setattr__(
            self,
            "publication_status",
            require_text(self.publication_status, "publication_status"),
        )
        if self.publication_status not in PUBLICATION_STATUSES:
            raise ValueError(
                "publication_status must be one of "
                f"{sorted(PUBLICATION_STATUSES)}, got {self.publication_status!r}"
            )
        object.__setattr__(
            self,
            "artifact_fingerprint",
            optional_sha256(
                self.artifact_fingerprint,
                "artifact_fingerprint",
            ),
        )
        object.__setattr__(
            self,
            "weights_sha256",
            optional_sha256(self.weights_sha256, "weights_sha256"),
        )
        object.__setattr__(
            self,
            "evaluation_record_paths",
            _tuple_of_package_relative_paths(
                self.evaluation_record_paths,
                "evaluation_record_paths",
            ),
        )
        object.__setattr__(self, "file_sha256", _file_hashes(self.file_sha256))

        _check_yaml_value(self.to_dict(), path="release entry")
        _check_no_placeholder_text(self.to_dict(), path="release entry")

        if self.publication_status in PROMOTED_PUBLICATION_STATUSES:
            if self.artifact_fingerprint is None:
                raise ValueError(
                    "published or paper-candidate release entries require "
                    "artifact_fingerprint"
                )
            if not self.evaluation_record_paths:
                raise ValueError(
                    "published or paper-candidate release entries require "
                    "evaluation_record_paths"
                )
        if self.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            if self.artifact_fingerprint is None:
                raise ValueError(
                    "conditioned cilium release entries require artifact_fingerprint"
                )
            if self.weights_sha256 is None:
                raise ValueError(
                    "conditioned cilium release entries require weights_sha256"
                )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "target_role": self.target_role,
            "profile_id": self.profile_id,
            "artifact_format": self.artifact_format,
            "publication_status": self.publication_status,
            "artifact_fingerprint": self.artifact_fingerprint,
            "evaluation_record_paths": list(self.evaluation_record_paths),
        }
        if self.weights_sha256 is not None:
            payload["weights_sha256"] = self.weights_sha256
        if self.file_sha256:
            payload["file_sha256"] = dict(self.file_sha256)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModelReleaseEntry:
        if not isinstance(payload, Mapping):
            raise TypeError("model release entry payload must be a mapping")
        return cls(
            target_role=payload["target_role"],
            profile_id=payload["profile_id"],
            artifact_format=payload["artifact_format"],
            publication_status=payload["publication_status"],
            artifact_fingerprint=payload.get("artifact_fingerprint"),
            evaluation_record_paths=_tuple_of_text(
                payload.get("evaluation_record_paths", ()),
                "evaluation_record_paths",
            ),
            weights_sha256=payload.get("weights_sha256"),
            file_sha256=payload.get("file_sha256"),
        )

    def verify_artifact_identity(
        self,
        artifact_dir: str | Path,
        *,
        verify_hashes: bool = True,
    ) -> None:
        """Verify that an installed artifact matches release identity fields."""

        artifact_dir = Path(artifact_dir)
        if self.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            self._verify_conditioned_cilium_identity(
                artifact_dir,
                verify_hashes=verify_hashes,
            )
            return
        raise ValueError(
            f"artifact identity verification is not defined for {self.artifact_format!r}"
        )

    def _verify_conditioned_cilium_identity(
        self,
        artifact_dir: Path,
        *,
        verify_hashes: bool,
    ) -> None:
        from ciliascope.contracts.conditioned_artifacts import (
            validate_conditioned_cilium_artifact,
        )

        validate_conditioned_cilium_artifact(
            artifact_dir,
            verify_hashes=verify_hashes,
            expected_profile_id=self.profile_id,
            expected_artifact_fingerprint=self.artifact_fingerprint,
            expected_weights_sha256=self.weights_sha256,
        )


@dataclass(frozen=True)
class ModelReleaseManifest(ContractMixin):
    """A YAML release manifest selecting active model profiles."""

    release_id: str
    release_date: str
    models: tuple[ModelReleaseEntry, ...]
    active: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "release_id",
            require_text(self.release_id, "release_id"),
        )
        object.__setattr__(
            self,
            "release_date",
            require_text(self.release_date, "release_date"),
        )
        if not isinstance(self.active, bool):
            raise TypeError("active must be a bool")
        models = tuple(
            entry
            if isinstance(entry, ModelReleaseEntry)
            else ModelReleaseEntry.from_dict(entry)
            for entry in self.models
        )
        if not models:
            raise ValueError("release manifest must contain at least one model")
        object.__setattr__(self, "models", models)

        defaults: set[str] = set()
        for entry in models:
            if entry.publication_status != "published_default":
                continue
            if entry.target_role in defaults:
                raise ValueError(
                    f"duplicate published default for target_role {entry.target_role!r}"
                )
            defaults.add(entry.target_role)

        _check_yaml_value(self.to_dict(), path="release manifest")
        _check_no_placeholder_text(self.to_dict(), path="release manifest")

    def to_dict(self) -> dict[str, object]:
        return {
            "release_id": self.release_id,
            "release_date": self.release_date,
            "active": self.active,
            "models": [entry.to_dict() for entry in self.models],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModelReleaseManifest:
        if not isinstance(payload, Mapping):
            raise TypeError("model release manifest payload must be a mapping")
        raw_models = payload["models"]
        if not isinstance(raw_models, tuple | list):
            raise TypeError("models must be a list or tuple")
        active = payload.get("active", False)
        if not isinstance(active, bool):
            raise TypeError("active must be a bool")
        return cls(
            release_id=payload["release_id"],
            release_date=payload["release_date"],
            active=active,
            models=tuple(ModelReleaseEntry.from_dict(item) for item in raw_models),
        )

    def validate_profile_registry(self, registry: ModelProfileRegistry) -> None:
        """Validate that release entries are compatible with profile metadata."""

        for entry in self.models:
            try:
                profile = registry.require(entry.profile_id)
            except KeyError as err:
                raise ValueError(
                    f"release profile {entry.profile_id!r} is not registered"
                ) from err
            if profile.target_role != entry.target_role:
                raise ValueError(
                    f"release entry {entry.profile_id!r} target_role "
                    f"{entry.target_role!r} conflicts with profile target_role "
                    f"{profile.target_role!r}"
                )
            if profile.artifact_format != entry.artifact_format:
                raise ValueError(
                    f"release entry {entry.profile_id!r} artifact_format "
                    f"{entry.artifact_format!r} conflicts with profile "
                    f"artifact_format {profile.artifact_format!r}"
                )
            if profile.model_status == "local_only":
                raise ValueError(
                    f"release entry {entry.profile_id!r} cannot promote "
                    "a local_only profile"
                )
            expected_status = _PUBLISHED_PROFILE_STATUS_BY_RELEASE_STATUS.get(
                entry.publication_status
            )
            if expected_status is not None and profile.model_status != expected_status:
                raise ValueError(
                    f"{entry.publication_status} release entry "
                    f"{entry.profile_id!r} requires profile model_status "
                    f"{expected_status!r}, got {profile.model_status!r}"
                )
            expected_role = _PUBLISHED_PROFILE_ROLE_BY_RELEASE_STATUS.get(
                entry.publication_status
            )
            if expected_role is not None and profile.role != expected_role:
                raise ValueError(
                    f"{entry.publication_status} release entry "
                    f"{entry.profile_id!r} requires profile role "
                    f"{expected_role!r}, got {profile.role!r}"
                )
            if entry.publication_status in PROMOTED_PUBLICATION_STATUSES:
                if not profile.evaluation_records:
                    raise ValueError(
                        f"release entry {entry.profile_id!r} requires "
                        "profile evaluation_records"
                    )
                missing_release_records = sorted(
                    set(entry.evaluation_record_paths)
                    - set(profile.evaluation_records)
                )
                if missing_release_records:
                    raise ValueError(
                        f"release entry {entry.profile_id!r} "
                        "evaluation_record_paths must be listed in the "
                        "profile evaluation_records; missing "
                        f"{missing_release_records}"
                    )


def load_model_release_manifest(path: str | Path) -> ModelReleaseManifest:
    return ModelReleaseManifest.from_dict(read_yaml(path))


__all__ = [
    "MODEL_RELEASE_MANIFEST_FILENAME",
    "PROMOTED_PUBLICATION_STATUSES",
    "PUBLICATION_STATUSES",
    "ModelReleaseEntry",
    "ModelReleaseManifest",
    "load_model_release_manifest",
]
