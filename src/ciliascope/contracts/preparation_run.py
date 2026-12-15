"""Immutable identity and state contracts for cohort preparation runs."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from .serde import (
    ContractMixin,
    fingerprint_payload,
    freeze_yaml_mapping,
    thaw_yaml_mapping,
)
from .validators import (
    require_exact_keys,
    require_int,
    require_sha256,
    require_text,
    require_text_without_control_chars,
)
from .provenance import is_placeholder_provenance_text
from .validation_identity import canonical_validation_contract_sha256

PREPARATION_RUN_SCHEMA_VERSION = "1.0.0"

PreparationSampleStatus = Literal["pending", "running", "published", "failed", "cancelled"]
PreparationRunStatus = Literal["incomplete", "completed", "cancelled", "failed"]

_SAMPLE_STATUSES = frozenset({"pending", "running", "published", "failed", "cancelled"})
_RUN_STATUSES = frozenset({"incomplete", "completed", "cancelled", "failed"})
_HEX_DIGITS = frozenset("0123456789abcdef")
_SIDECAR_LOCATOR_FIELDS = frozenset(
    {
        "measurement_profile_path",
        "analysis_recipe_path",
        "validation_contract_path",
    }
)


def _require_identity_text(value: object, field_name: str) -> str:
    text = require_text_without_control_chars(value, field_name)
    if is_placeholder_provenance_text(text):
        raise ValueError(f"{field_name} must be a real identity, not a placeholder")
    return text


def _require_run_id(value: object) -> str:
    run_id = _require_identity_text(value, "run_id")
    if run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must be one safe path segment")
    return run_id


def _scientific_sidecar_payload(value: Mapping[str, object]) -> dict[str, object]:
    payload = thaw_yaml_mapping(value)
    return {key: item for key, item in payload.items() if key not in _SIDECAR_LOCATOR_FIELDS}


def reviewed_sidecar_scientific_fingerprint(value: Mapping[str, object]) -> str:
    """Hash reviewed scientific content while excluding replaceable file locators."""

    return fingerprint_payload(_scientific_sidecar_payload(value))


def _validated_relative_locator(value: object, field_name: str) -> str:
    text = require_text(value, field_name)
    if "\\" in text:
        raise ValueError(f"{field_name} must use forward slashes")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or text in {".", ".."}:
        raise ValueError(f"{field_name} must be a safe relative path")
    return path.as_posix()


def opaque_sample_id_for(run_id: str, source_sample_id: str) -> str:
    """Return the run-scoped opaque directory id for one source sample."""

    validated_run_id = _require_run_id(run_id)
    validated_sample_id = _require_identity_text(source_sample_id, "source_sample_id")
    framed = f"{validated_run_id}\0{validated_sample_id}".encode()
    return hashlib.sha256(framed).hexdigest()[:24]


def _require_opaque_sample_id(value: object, field_name: str = "opaque_sample_id") -> str:
    opaque = require_text(value, field_name)
    if len(opaque) != 24 or any(character not in _HEX_DIGITS for character in opaque):
        raise ValueError(f"{field_name} must be exactly 24 lowercase hexadecimal characters")
    return opaque


@dataclass(frozen=True)
class PreparationSourceSample:
    """Frozen source identities plus the private package locator for one sample."""

    source_sample_id: str
    opaque_sample_id: str
    source_package_sha256: str
    source_payload_sha256: str
    source_package_path: str

    def __post_init__(self) -> None:
        source_sample_id = _require_identity_text(self.source_sample_id, "source_sample_id")
        object.__setattr__(self, "source_sample_id", source_sample_id)
        opaque = _require_opaque_sample_id(self.opaque_sample_id)
        object.__setattr__(self, "opaque_sample_id", opaque)
        for field_name in ("source_package_sha256", "source_payload_sha256"):
            value = require_text(getattr(self, field_name), field_name)
            require_sha256(value, field_name)
        object.__setattr__(
            self,
            "source_package_path",
            require_text(self.source_package_path, "source_package_path"),
        )

    def scientific_payload(self) -> dict[str, object]:
        return {
            "source_sample_id": self.source_sample_id,
            "opaque_sample_id": self.opaque_sample_id,
            "source_package_sha256": self.source_package_sha256,
            "source_payload_sha256": self.source_payload_sha256,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            **self.scientific_payload(),
            "source_package_path": self.source_package_path,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PreparationSourceSample:
        expected = {
            "source_sample_id",
            "opaque_sample_id",
            "source_package_sha256",
            "source_payload_sha256",
            "source_package_path",
        }
        require_exact_keys(payload, frozenset(expected), "preparation source sample")
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class PreparationRunSpec(ContractMixin):
    """Frozen inputs and locators for one resumable preparation run."""

    run_id: str
    source_dataset_sha256s: tuple[str, ...]
    selected_sample_ids: tuple[str, ...]
    source_samples: tuple[PreparationSourceSample, ...]
    measurement_profile_fingerprint: str
    analysis_recipe_fingerprint: str
    validation_contract_fingerprint: str
    analysis_recipe_snapshot: Mapping[str, object]
    validation_contract_snapshot: Mapping[str, object]
    reviewed_sidecar_snapshot: Mapping[str, object]
    reviewed_sidecar_sha256: str
    source_identity_fingerprint: str
    tool_version: str | None
    """The built CiliaSCOPE version that prepared the cohort, or ``None`` when
    the code had no built version. The key is always written, as null when
    unknown."""
    tool_source_fingerprint: str
    termination_grace_seconds: float
    source_dataset_paths: tuple[str, ...]
    measurement_profile_path: str
    analysis_recipe_path: str
    validation_contract_path: str
    reviewed_sidecar_path: str
    destination_parent: str
    destination_root: str

    def __post_init__(self) -> None:
        run_id = _require_run_id(self.run_id)
        object.__setattr__(self, "run_id", run_id)

        dataset_hashes = tuple(self.source_dataset_sha256s)
        if not dataset_hashes:
            raise ValueError("source_dataset_sha256s must not be empty")
        for index, digest in enumerate(dataset_hashes):
            require_sha256(digest, f"source_dataset_sha256s[{index}]")
        object.__setattr__(self, "source_dataset_sha256s", dataset_hashes)

        selected = tuple(
            _require_identity_text(value, f"selected_sample_ids[{index}]")
            for index, value in enumerate(self.selected_sample_ids)
        )
        if not selected:
            raise ValueError("selected_sample_ids must not be empty")
        if len(set(selected)) != len(selected):
            raise ValueError("selected_sample_ids contains duplicate samples")
        object.__setattr__(self, "selected_sample_ids", selected)

        samples = tuple(self.source_samples)
        if not samples or any(not isinstance(item, PreparationSourceSample) for item in samples):
            raise TypeError("source_samples must contain PreparationSourceSample values")
        source_ids = tuple(item.source_sample_id for item in samples)
        opaque_ids = tuple(item.opaque_sample_id for item in samples)
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("source_samples contains duplicate source samples")
        if len(set(opaque_ids)) != len(opaque_ids):
            raise ValueError("source_samples contains duplicate opaque sample ids")
        if source_ids != selected:
            raise ValueError("source_samples must match selected_sample_ids in sample order")
        for item in samples:
            expected_opaque = opaque_sample_id_for(run_id, item.source_sample_id)
            if item.opaque_sample_id != expected_opaque:
                raise ValueError(
                    f"opaque_sample_id does not match run/sample identity for "
                    f"{item.source_sample_id!r}"
                )
        object.__setattr__(self, "source_samples", samples)

        for field_name in (
            "measurement_profile_fingerprint",
            "analysis_recipe_fingerprint",
            "validation_contract_fingerprint",
            "reviewed_sidecar_sha256",
            "source_identity_fingerprint",
            "tool_source_fingerprint",
        ):
            digest = require_text(getattr(self, field_name), field_name)
            require_sha256(digest, field_name)

        recipe_snapshot = freeze_yaml_mapping(
            self.analysis_recipe_snapshot,
            "analysis_recipe_snapshot",
        )
        contract_snapshot = freeze_yaml_mapping(
            self.validation_contract_snapshot,
            "validation_contract_snapshot",
        )
        sidecar_snapshot = freeze_yaml_mapping(
            self.reviewed_sidecar_snapshot,
            "reviewed_sidecar_snapshot",
        )
        if not recipe_snapshot or not contract_snapshot or not sidecar_snapshot:
            raise ValueError("scientific snapshots must be complete non-empty mappings")
        if (
            fingerprint_payload(thaw_yaml_mapping(recipe_snapshot))
            != self.analysis_recipe_fingerprint
        ):
            raise ValueError("analysis_recipe_fingerprint does not match analysis_recipe_snapshot")
        if (
            canonical_validation_contract_sha256(thaw_yaml_mapping(contract_snapshot))
            != self.validation_contract_fingerprint
        ):
            raise ValueError(
                "validation_contract_fingerprint does not match validation_contract_snapshot"
            )
        if (
            reviewed_sidecar_scientific_fingerprint(sidecar_snapshot)
            != self.reviewed_sidecar_sha256
        ):
            raise ValueError("reviewed_sidecar_sha256 does not match reviewed_sidecar_snapshot")
        object.__setattr__(self, "analysis_recipe_snapshot", recipe_snapshot)
        object.__setattr__(self, "validation_contract_snapshot", contract_snapshot)
        object.__setattr__(self, "reviewed_sidecar_snapshot", sidecar_snapshot)

        if self.tool_version is not None:
            object.__setattr__(
                self,
                "tool_version",
                _require_identity_text(self.tool_version, "tool_version"),
            )
        if (
            isinstance(self.termination_grace_seconds, bool)
            or not isinstance(self.termination_grace_seconds, (int, float))
            or not math.isfinite(self.termination_grace_seconds)
            or self.termination_grace_seconds <= 0
        ):
            raise ValueError("termination_grace_seconds must be a positive finite number")
        object.__setattr__(
            self,
            "termination_grace_seconds",
            float(self.termination_grace_seconds),
        )

        dataset_paths = tuple(
            require_text(value, f"source_dataset_paths[{index}]")
            for index, value in enumerate(self.source_dataset_paths)
        )
        if len(dataset_paths) != len(dataset_hashes):
            raise ValueError("source_dataset_paths must align with source_dataset_sha256s")
        object.__setattr__(self, "source_dataset_paths", dataset_paths)
        for field_name in (
            "measurement_profile_path",
            "analysis_recipe_path",
            "validation_contract_path",
            "reviewed_sidecar_path",
            "destination_parent",
            "destination_root",
        ):
            object.__setattr__(
                self,
                field_name,
                require_text(getattr(self, field_name), field_name),
            )
        parent = Path(self.destination_parent).resolve(strict=False)
        root = Path(self.destination_root).resolve(strict=False)
        try:
            relative = root.relative_to(parent)
        except ValueError as exc:
            raise ValueError("destination_root must be inside destination_parent") from exc
        if not relative.parts:
            raise ValueError("destination_root must be a child of destination_parent")

    def scientific_payload(self) -> dict[str, object]:
        """Return identity fields, excluding every filesystem locator."""

        return {
            "run_id": self.run_id,
            "source_dataset_sha256s": list(self.source_dataset_sha256s),
            "selected_sample_ids": list(self.selected_sample_ids),
            "source_samples": [sample.scientific_payload() for sample in self.source_samples],
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "analysis_recipe_fingerprint": self.analysis_recipe_fingerprint,
            "validation_contract_fingerprint": self.validation_contract_fingerprint,
            "analysis_recipe_snapshot": thaw_yaml_mapping(self.analysis_recipe_snapshot),
            "validation_contract_snapshot": thaw_yaml_mapping(self.validation_contract_snapshot),
            "reviewed_sidecar_snapshot": _scientific_sidecar_payload(
                self.reviewed_sidecar_snapshot
            ),
            "reviewed_sidecar_sha256": self.reviewed_sidecar_sha256,
            "source_identity_fingerprint": self.source_identity_fingerprint,
            "tool_version": self.tool_version,
            "tool_source_fingerprint": self.tool_source_fingerprint,
        }

    def scientific_fingerprint(self) -> str:
        return fingerprint_payload(self.scientific_payload())

    def to_dict(self) -> dict[str, object]:
        return {
            **self.scientific_payload(),
            "reviewed_sidecar_snapshot": thaw_yaml_mapping(self.reviewed_sidecar_snapshot),
            "termination_grace_seconds": self.termination_grace_seconds,
            "source_samples": [sample.to_dict() for sample in self.source_samples],
            "source_dataset_paths": list(self.source_dataset_paths),
            "measurement_profile_path": self.measurement_profile_path,
            "analysis_recipe_path": self.analysis_recipe_path,
            "validation_contract_path": self.validation_contract_path,
            "reviewed_sidecar_path": self.reviewed_sidecar_path,
            "destination_parent": self.destination_parent,
            "destination_root": self.destination_root,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PreparationRunSpec:
        expected = {
            "run_id",
            "source_dataset_sha256s",
            "selected_sample_ids",
            "source_samples",
            "measurement_profile_fingerprint",
            "analysis_recipe_fingerprint",
            "validation_contract_fingerprint",
            "analysis_recipe_snapshot",
            "validation_contract_snapshot",
            "reviewed_sidecar_snapshot",
            "reviewed_sidecar_sha256",
            "source_identity_fingerprint",
            "tool_version",
            "tool_source_fingerprint",
            "termination_grace_seconds",
            "source_dataset_paths",
            "measurement_profile_path",
            "analysis_recipe_path",
            "validation_contract_path",
            "reviewed_sidecar_path",
            "destination_parent",
            "destination_root",
        }
        require_exact_keys(payload, frozenset(expected), "preparation run spec")
        raw_samples = payload["source_samples"]
        if not isinstance(raw_samples, (list, tuple)):
            raise TypeError("source_samples must be a list")
        return cls(
            run_id=cast(str, payload["run_id"]),
            source_dataset_sha256s=tuple(cast(list[str], payload["source_dataset_sha256s"])),
            selected_sample_ids=tuple(cast(list[str], payload["selected_sample_ids"])),
            source_samples=tuple(
                PreparationSourceSample.from_dict(cast(Mapping[str, object], item))
                for item in raw_samples
            ),
            measurement_profile_fingerprint=cast(
                str,
                payload["measurement_profile_fingerprint"],
            ),
            analysis_recipe_fingerprint=cast(str, payload["analysis_recipe_fingerprint"]),
            validation_contract_fingerprint=cast(
                str,
                payload["validation_contract_fingerprint"],
            ),
            analysis_recipe_snapshot=cast(
                Mapping[str, object],
                payload["analysis_recipe_snapshot"],
            ),
            validation_contract_snapshot=cast(
                Mapping[str, object],
                payload["validation_contract_snapshot"],
            ),
            reviewed_sidecar_snapshot=cast(
                Mapping[str, object],
                payload["reviewed_sidecar_snapshot"],
            ),
            reviewed_sidecar_sha256=cast(str, payload["reviewed_sidecar_sha256"]),
            source_identity_fingerprint=cast(
                str,
                payload["source_identity_fingerprint"],
            ),
            tool_version=cast(str | None, payload["tool_version"]),
            tool_source_fingerprint=cast(str, payload["tool_source_fingerprint"]),
            termination_grace_seconds=cast(float, payload["termination_grace_seconds"]),
            source_dataset_paths=tuple(cast(list[str], payload["source_dataset_paths"])),
            measurement_profile_path=cast(str, payload["measurement_profile_path"]),
            analysis_recipe_path=cast(str, payload["analysis_recipe_path"]),
            validation_contract_path=cast(str, payload["validation_contract_path"]),
            reviewed_sidecar_path=cast(str, payload["reviewed_sidecar_path"]),
            destination_parent=cast(str, payload["destination_parent"]),
            destination_root=cast(str, payload["destination_root"]),
        )


@dataclass(frozen=True)
class PreparationSampleState:
    """Current state and terminal evidence for one preparation sample."""

    source_sample_id: str
    opaque_sample_id: str
    status: PreparationSampleStatus
    attempt_count: int
    output_package_sha256: str | None = None
    output_payload_sha256: str | None = None
    producer_manifest_sha256: str | None = None
    published_package_path: str | None = None
    failure_reason_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_sample_id",
            _require_identity_text(self.source_sample_id, "source_sample_id"),
        )
        object.__setattr__(
            self,
            "opaque_sample_id",
            _require_opaque_sample_id(self.opaque_sample_id),
        )
        if self.status not in _SAMPLE_STATUSES:
            raise ValueError(f"status must be one of {sorted(_SAMPLE_STATUSES)}")
        require_int(self.attempt_count, "attempt_count")
        if self.attempt_count < 0:
            raise ValueError("attempt_count must be non-negative")

        evidence = (
            self.output_package_sha256,
            self.output_payload_sha256,
            self.producer_manifest_sha256,
            self.published_package_path,
        )
        if self.status == "published":
            if any(value is None for value in evidence):
                raise ValueError("published sample state requires complete terminal evidence")
            if self.attempt_count < 1:
                raise ValueError("published sample state requires at least one attempt")
            for field_name in (
                "output_package_sha256",
                "output_payload_sha256",
                "producer_manifest_sha256",
            ):
                digest = cast(str, getattr(self, field_name))
                require_sha256(digest, field_name)
            object.__setattr__(
                self,
                "published_package_path",
                _validated_relative_locator(
                    cast(str, self.published_package_path),
                    "published_package_path",
                ),
            )
        elif any(value is not None for value in evidence):
            raise ValueError("only published sample state may carry terminal evidence")

        if self.status in {"running", "failed"} and self.attempt_count < 1:
            raise ValueError(f"{self.status} sample state requires at least one attempt")
        if self.status in {"failed", "cancelled"}:
            reason = _require_identity_text(self.failure_reason_code, "failure_reason_code")
            object.__setattr__(self, "failure_reason_code", reason)
        elif self.failure_reason_code is not None:
            raise ValueError("failure_reason_code is only valid for failed or cancelled states")

    def to_dict(self) -> dict[str, object]:
        return {
            "source_sample_id": self.source_sample_id,
            "opaque_sample_id": self.opaque_sample_id,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "output_package_sha256": self.output_package_sha256,
            "output_payload_sha256": self.output_payload_sha256,
            "producer_manifest_sha256": self.producer_manifest_sha256,
            "published_package_path": self.published_package_path,
            "failure_reason_code": self.failure_reason_code,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PreparationSampleState:
        expected = {
            "source_sample_id",
            "opaque_sample_id",
            "status",
            "attempt_count",
            "output_package_sha256",
            "output_payload_sha256",
            "producer_manifest_sha256",
            "published_package_path",
            "failure_reason_code",
        }
        require_exact_keys(payload, frozenset(expected), "preparation sample state")
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class PreparationRunManifest(ContractMixin):
    """Durable state machine record for one preparation transaction."""

    schema_version: str
    spec: PreparationRunSpec
    status: PreparationRunStatus
    revision: int
    samples: tuple[PreparationSampleState, ...]

    def __post_init__(self) -> None:
        if self.schema_version != PREPARATION_RUN_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREPARATION_RUN_SCHEMA_VERSION!r}")
        if not isinstance(self.spec, PreparationRunSpec):
            raise TypeError("spec must be a PreparationRunSpec")
        if self.status not in _RUN_STATUSES:
            raise ValueError(f"status must be one of {sorted(_RUN_STATUSES)}")
        require_int(self.revision, "revision")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        states = tuple(self.samples)
        if any(not isinstance(state, PreparationSampleState) for state in states):
            raise TypeError("samples must contain PreparationSampleState values")
        state_ids = tuple(state.source_sample_id for state in states)
        if state_ids != self.spec.selected_sample_ids:
            raise ValueError("manifest samples must match the frozen sample order")
        if len(set(state_ids)) != len(state_ids):
            raise ValueError("manifest samples contains duplicate samples")
        expected_opaque = {
            sample.source_sample_id: sample.opaque_sample_id for sample in self.spec.source_samples
        }
        for state in states:
            if state.opaque_sample_id != expected_opaque[state.source_sample_id]:
                raise ValueError("manifest opaque sample mapping differs from frozen spec")
        if self.status == "completed" and any(state.status != "published" for state in states):
            raise ValueError("completed run requires every sample to be published")
        object.__setattr__(self, "samples", states)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "spec": self.spec.to_dict(),
            "status": self.status,
            "revision": self.revision,
            "samples": [sample.to_dict() for sample in self.samples],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PreparationRunManifest:
        expected = {"schema_version", "spec", "status", "revision", "samples"}
        require_exact_keys(payload, frozenset(expected), "preparation run manifest")
        raw_spec = payload["spec"]
        if not isinstance(raw_spec, Mapping):
            raise TypeError("spec must be a mapping")
        raw_samples = payload["samples"]
        if not isinstance(raw_samples, (list, tuple)):
            raise TypeError("samples must be a list")
        return cls(
            schema_version=cast(str, payload["schema_version"]),
            spec=PreparationRunSpec.from_dict(raw_spec),
            status=cast(PreparationRunStatus, payload["status"]),
            revision=cast(int, payload["revision"]),
            samples=tuple(
                PreparationSampleState.from_dict(cast(Mapping[str, object], item))
                for item in raw_samples
            ),
        )
