"""Typed measurement-run identity and final artifact evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Literal

from .serde import (
    ContractMixin,
    fingerprint_payload,
)
from .validators import (
    PIXEL_SIZE_CROSS_CHECK_KEYS,
    optional_provenance_text,
    pixel_size_stated_by_channel_fingerprint_form,
    provenance_text,
    reject_unknown_fields,
    require_exact_keys,
    require_int,
    require_mapping,
    require_positive_float,
    require_sha256,
    require_text,
    require_utc_timestamp,
)
from .cilium_detection_bounds import CiliumLengthBounds
from .measurement_status import MeasurementPropertySummary

# The version of the measurement run record this build writes and reads.
MEASUREMENT_RUN_SCHEMA_VERSION = "1.4.0"
_PROVENANCE_TIERS = frozenset({"standard", "quick_look"})
MeasurementArtifactTableRole = Literal[
    "per_cilium",
    "per_cilium_profiles",
    "per_field_summary",
    "per_nucleus",
    "objects",
    "relationships",
    "measurement_runs",
    "measurements_long",
    "quality_control",
]
_ARTIFACT_TABLE_ROLES = frozenset(
    {
        "per_cilium",
        "per_cilium_profiles",
        "per_field_summary",
        "per_nucleus",
        "objects",
        "relationships",
        "measurement_runs",
        "measurements_long",
        "quality_control",
    }
)
_CONTRACT_VERSION_KEY_BY_ROLE = {
    "per_cilium": "per_cilium_measurement_contract_version",
    "per_cilium_profiles": "per_cilium_profile_contract_version",
    "per_field_summary": "per_field_summary_contract_version",
    "per_nucleus": "nucleus_measurement_contract_version",
    "objects": "measurement_graph_contract_version",
    "relationships": "measurement_graph_contract_version",
    "measurement_runs": "measurement_graph_contract_version",
    "measurements_long": "measurement_graph_contract_version",
    "quality_control": "measurement_graph_contract_version",
}


class VersionNotRead(ValueError):
    """A measurement file of a version this build does not read.

    The message is the whole sentence a person is shown: what the file is,
    the version it carries, and what to do. ``subject`` names the file as
    the record gives it; :meth:`naming` gives the same sentence about it
    under a name a reader knows better, such as its full path.
    """

    def __init__(self, subject: str, version: object) -> None:
        self.subject = subject
        self.version = version
        super().__init__(self._sentence(subject, version))

    @staticmethod
    def _sentence(subject: str, version: object) -> str:
        raise NotImplementedError

    def naming(self, subject: str) -> VersionNotRead:
        return type(self)(subject, self.version)


class TableVersionNotRead(VersionNotRead):
    """A measurement table of a contract version this build does not read."""

    @staticmethod
    def _sentence(subject: str, version: object) -> str:
        return (
            f"{subject} follows version {version} of the measurement tables, which this "
            "version of CiliaSCOPE does not read; measure the images again."
        )


class RunRecordVersionNotRead(VersionNotRead):
    """A measurement run record of a schema version this build does not read."""

    def __init__(
        self, subject: str = "This measurement run record", version: object = None
    ) -> None:
        super().__init__(subject, version)

    @staticmethod
    def _sentence(subject: str, version: object) -> str:
        return (
            f"{subject} is at version {version}, which this version of CiliaSCOPE "
            "does not read; measure the images again."
        )


@dataclass(frozen=True)
class MeasurementArtifactSummary:
    """Identity of one final published measurement table."""

    table_role: MeasurementArtifactTableRole
    relative_path: str
    sha256: str
    contract_id: str
    contract_version: str
    row_count: int

    def __post_init__(self) -> None:
        for field_name in ("contract_id", "contract_version"):
            object.__setattr__(
                self,
                field_name,
                require_text(getattr(self, field_name), field_name),
            )
        if self.table_role not in _ARTIFACT_TABLE_ROLES:
            raise ValueError(
                f"table_role must be one of {sorted(_ARTIFACT_TABLE_ROLES)}, "
                f"got {self.table_role!r}"
            )
        relative_path = _validated_relative_artifact_path(self.relative_path)
        object.__setattr__(self, "relative_path", relative_path)
        require_text(self.sha256, "sha256")
        require_sha256(self.sha256, "sha256")
        require_int(self.row_count, "row_count")
        if self.row_count < 0:
            raise ValueError("row_count must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "table_role": self.table_role,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "row_count": self.row_count,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MeasurementArtifactSummary:
        allowed = {
            "table_role",
            "relative_path",
            "sha256",
            "contract_id",
            "contract_version",
            "row_count",
        }
        require_exact_keys(payload, frozenset(allowed), "measurement artifact summary")
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class NucleusMeasurementIdentity:
    """Typed contract identity for a nucleus-only measurement run."""

    contract_id: str
    contract_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "contract_id",
            require_text(self.contract_id, "contract_id"),
        )
        object.__setattr__(
            self,
            "contract_version",
            require_text(self.contract_version, "contract_version"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> NucleusMeasurementIdentity:
        require_exact_keys(
            payload,
            frozenset({"contract_id", "contract_version"}),
            "nucleus-only measurement identity",
        )
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class SampleModelProvenance:
    """The trained model that produced one of a sample's masks.

    A hand-drawn mask has no producing model and carries no provenance
    record at all.

    Attributes
    ----------
    profile_id : str
        The model profile.
    content_sha256 : str | None
        The SHA-256 of the exact weights behind the profile, when the
        producing identity declared them.
    """

    profile_id: str
    content_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "profile_id", require_text(self.profile_id, "profile_id")
        )
        if self.content_sha256 is not None:
            content_sha256 = require_text(self.content_sha256, "content_sha256")
            require_sha256(content_sha256, "content_sha256")
            object.__setattr__(self, "content_sha256", content_sha256)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"profile_id": self.profile_id}
        if self.content_sha256 is not None:
            payload["content_sha256"] = self.content_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SampleModelProvenance:
        reject_unknown_fields(
            payload, {"profile_id", "content_sha256"}, "sample model provenance"
        )
        if "profile_id" not in payload:
            raise ValueError("sample model provenance missing required field profile_id")
        return cls(
            profile_id=payload["profile_id"],  # type: ignore[arg-type]
            content_sha256=payload.get("content_sha256"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class MeasurementRunSample:
    """Producer identity, artifacts, and property outcomes for one sample."""

    sample_id: str
    sample_package_fingerprint: str
    sample_payload_fingerprint: str
    pixel_size_um: float
    pixel_size_um_source: str
    image_sha256: str
    mask_sha256: str
    artifacts: tuple[MeasurementArtifactSummary, ...]
    property_summaries: tuple[MeasurementPropertySummary, ...]
    cilium_mask_model: SampleModelProvenance | None = None
    nucleus_mask_model: SampleModelProvenance | None = None
    annotator: str | None = None
    # The cross-check fields of the measured package's pixel size, under
    # sample.yaml's key names and copied from it (empty when the package
    # records none), so the run's record of the image says what the
    # package says.
    pixel_size_cross_check: Mapping[str, object] = field(default_factory=dict)
    # The cilium length span the measured package's cilia were found under,
    # copied from the package's record of it; ``None`` when the package
    # records none (cilia drawn by hand, or a package made with no bound),
    # so two runs can be told apart by the span that decided which
    # detections were cilia.
    cilium_length_bounds: CiliumLengthBounds | None = None
    # Whether the package's cilia were edited by hand after the prediction
    # that span held; present exactly when ``cilium_length_bounds`` is.
    cilium_length_bounds_objects_edited_by_hand: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", require_text(self.sample_id, "sample_id"))
        if self.cilium_length_bounds is not None and not isinstance(
            self.cilium_length_bounds, CiliumLengthBounds
        ):
            raise TypeError("cilium_length_bounds must be CiliumLengthBounds or None")
        if (self.cilium_length_bounds is None) != (
            self.cilium_length_bounds_objects_edited_by_hand is None
        ):
            raise ValueError(
                "cilium_length_bounds and cilium_length_bounds_objects_edited_by_hand are present "
                "together or not at all"
            )
        if self.cilium_length_bounds_objects_edited_by_hand is not None and not isinstance(
            self.cilium_length_bounds_objects_edited_by_hand, bool
        ):
            raise TypeError("cilium_length_bounds_objects_edited_by_hand must be a bool")
        unknown = set(self.pixel_size_cross_check) - set(PIXEL_SIZE_CROSS_CHECK_KEYS)
        if unknown:
            raise ValueError(
                f"pixel_size_cross_check holds keys other than the package's: {sorted(unknown)}"
            )
        object.__setattr__(self, "pixel_size_cross_check", dict(self.pixel_size_cross_check))
        for field_name in (
            "sample_package_fingerprint",
            "sample_payload_fingerprint",
            "image_sha256",
            "mask_sha256",
        ):
            value = require_text(getattr(self, field_name), field_name)
            require_sha256(value, field_name)
        require_positive_float(self.pixel_size_um, "pixel_size_um")
        object.__setattr__(self, "pixel_size_um", float(self.pixel_size_um))
        object.__setattr__(
            self,
            "pixel_size_um_source",
            require_text(self.pixel_size_um_source, "pixel_size_um_source"),
        )

        artifacts = tuple(self.artifacts)
        if not artifacts:
            raise ValueError("measurement run sample requires artifacts")
        artifact_by_role: dict[str, MeasurementArtifactSummary] = {}
        for artifact in artifacts:
            if not isinstance(artifact, MeasurementArtifactSummary):
                raise TypeError("artifacts must contain MeasurementArtifactSummary values")
            if artifact.table_role in artifact_by_role:
                raise ValueError(f"duplicate artifact table role {artifact.table_role!r}")
            artifact_by_role[artifact.table_role] = artifact
        object.__setattr__(self, "artifacts", artifacts)

        summaries = tuple(self.property_summaries)
        if not summaries:
            raise ValueError("measurement run sample requires property summaries")
        seen_keys: set[tuple[str, str]] = set()
        for summary in summaries:
            if not isinstance(summary, MeasurementPropertySummary):
                raise TypeError(
                    "property_summaries must contain MeasurementPropertySummary values"
                )
            if summary.key in seen_keys:
                raise ValueError(f"duplicate property summary key {summary.key!r}")
            seen_keys.add(summary.key)
            artifact = artifact_by_role.get(summary.source_table_role)
            if artifact is None:
                raise ValueError(
                    f"property summary {summary.key!r} has no final artifact for table "
                    f"role {summary.source_table_role!r}"
                )
        object.__setattr__(self, "property_summaries", summaries)

        for field_name in ("cilium_mask_model", "nucleus_mask_model"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, SampleModelProvenance):
                raise TypeError(f"{field_name} must be SampleModelProvenance or None")
        if self.annotator is not None:
            object.__setattr__(
                self,
                "annotator",
                provenance_text(self.annotator, "annotator"),
            )

    def validate_artifact_row_counts(self) -> None:
        artifact_by_role = {artifact.table_role: artifact for artifact in self.artifacts}
        for summary in self.property_summaries:
            artifact = artifact_by_role[summary.source_table_role]
            if artifact.row_count != summary.emitted_row_count:
                raise ValueError(
                    f"artifact row count for {summary.source_table_role!r} does not match "
                    f"property summary {summary.key!r}"
                )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "sample_id": self.sample_id,
            "sample_package_fingerprint": self.sample_package_fingerprint,
            "sample_payload_fingerprint": self.sample_payload_fingerprint,
            "pixel_size_um": self.pixel_size_um,
            "pixel_size_um_source": self.pixel_size_um_source,
            **self.pixel_size_cross_check,
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "property_summaries": [
                summary.to_dict() for summary in self.property_summaries
            ],
        }
        if self.cilium_mask_model is not None:
            payload["cilium_mask_model"] = self.cilium_mask_model.to_dict()
        if self.nucleus_mask_model is not None:
            payload["nucleus_mask_model"] = self.nucleus_mask_model.to_dict()
        if self.annotator is not None:
            payload["annotator"] = self.annotator
        if self.cilium_length_bounds is not None:
            payload["cilium_length_bounds"] = {
                "minimum_length_um": self.cilium_length_bounds.minimum_length_um,
                "maximum_length_um": self.cilium_length_bounds.maximum_length_um,
            }
            payload["cilium_length_bounds_objects_edited_by_hand"] = bool(
                self.cilium_length_bounds_objects_edited_by_hand
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MeasurementRunSample:
        required = {
            "sample_id",
            "sample_package_fingerprint",
            "sample_payload_fingerprint",
            "pixel_size_um",
            "pixel_size_um_source",
            "image_sha256",
            "mask_sha256",
            "artifacts",
            "property_summaries",
        }
        optional = {
            "cilium_mask_model",
            "nucleus_mask_model",
            "annotator",
            "cilium_length_bounds",
            "cilium_length_bounds_objects_edited_by_hand",
            *PIXEL_SIZE_CROSS_CHECK_KEYS,
        }
        reject_unknown_fields(payload, required | optional, "measurement run sample")
        missing = required - set(payload)
        if missing:
            raise ValueError(
                f"measurement run sample missing required fields {sorted(missing)}"
            )
        artifacts = _require_sequence(payload["artifacts"], "artifacts")
        property_summaries = _require_sequence(
            payload["property_summaries"],
            "property_summaries",
        )

        def _model(field_name: str) -> SampleModelProvenance | None:
            raw = payload.get(field_name)
            if raw is None:
                return None
            return SampleModelProvenance.from_dict(require_mapping(raw, field_name))

        return cls(
            sample_id=payload["sample_id"],  # type: ignore[arg-type]
            sample_package_fingerprint=payload["sample_package_fingerprint"],  # type: ignore[arg-type]
            sample_payload_fingerprint=payload["sample_payload_fingerprint"],  # type: ignore[arg-type]
            pixel_size_um=payload["pixel_size_um"],  # type: ignore[arg-type]
            pixel_size_um_source=payload["pixel_size_um_source"],  # type: ignore[arg-type]
            image_sha256=payload["image_sha256"],  # type: ignore[arg-type]
            mask_sha256=payload["mask_sha256"],  # type: ignore[arg-type]
            artifacts=tuple(
                MeasurementArtifactSummary.from_dict(
                    require_mapping(item, f"artifacts[{index}]")
                )
                for index, item in enumerate(artifacts)
            ),
            property_summaries=tuple(
                MeasurementPropertySummary.from_dict(
                    require_mapping(item, f"property_summaries[{index}]")
                )
                for index, item in enumerate(property_summaries)
            ),
            cilium_mask_model=_model("cilium_mask_model"),
            nucleus_mask_model=_model("nucleus_mask_model"),
            annotator=payload.get("annotator"),  # type: ignore[arg-type]
            pixel_size_cross_check={
                key: payload[key] for key in PIXEL_SIZE_CROSS_CHECK_KEYS if key in payload
            },
            cilium_length_bounds=_cilium_length_bounds(payload.get("cilium_length_bounds")),
            cilium_length_bounds_objects_edited_by_hand=payload.get(  # type: ignore[arg-type]
                "cilium_length_bounds_objects_edited_by_hand"
            ),
        )


def _cilium_length_bounds(raw: object) -> CiliumLengthBounds | None:
    """Read a sample's recorded cilium length span; both bounds are required."""

    if raw is None:
        return None
    mapping = require_mapping(raw, "cilium_length_bounds")
    reject_unknown_fields(
        mapping, {"minimum_length_um", "maximum_length_um"}, "cilium length bounds"
    )
    missing = {"minimum_length_um", "maximum_length_um"} - set(mapping)
    if missing:
        raise ValueError(f"cilium_length_bounds missing required fields {sorted(missing)}")
    return CiliumLengthBounds(
        minimum_length_um=mapping["minimum_length_um"],  # type: ignore[arg-type]
        maximum_length_um=mapping["maximum_length_um"],  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class MeasurementRunManifest(ContractMixin):
    """Producer ledger for one or more measured samples."""

    measurement_run_id: str
    tool_version: str | None
    """The built CiliaSCOPE version that measured, or ``None`` when the code
    had no built version. The key is always written, as null when unknown."""
    timestamp_utc: str
    measurement_profile_id: str | None
    measurement_profile_fingerprint: str | None
    table_contract_versions: Mapping[str, str]
    samples: tuple[MeasurementRunSample, ...]
    nucleus_measurement_identity: NucleusMeasurementIdentity | None = None
    measurement_run_schema_version: str = MEASUREMENT_RUN_SCHEMA_VERSION
    provenance_tier: str = "standard"

    def __post_init__(self) -> None:
        _refuse_unread_schema_version(self.measurement_run_schema_version)
        if self.provenance_tier not in _PROVENANCE_TIERS:
            raise ValueError(
                "provenance_tier must be one of "
                f"{sorted(_PROVENANCE_TIERS)}, got {self.provenance_tier!r}"
            )
        object.__setattr__(
            self,
            "measurement_run_id",
            require_text(self.measurement_run_id, "measurement_run_id"),
        )
        object.__setattr__(
            self,
            "tool_version",
            optional_provenance_text(self.tool_version, "tool_version"),
        )
        timestamp = require_text(self.timestamp_utc, "timestamp_utc")
        require_utc_timestamp(timestamp, "timestamp_utc")

        if (self.measurement_profile_id is None) != (
            self.measurement_profile_fingerprint is None
        ):
            raise ValueError(
                "measurement profile id and fingerprint must be present or absent together"
            )
        if self.measurement_profile_id is not None:
            object.__setattr__(
                self,
                "measurement_profile_id",
                require_text(self.measurement_profile_id, "measurement_profile_id"),
            )
            fingerprint = require_text(
                self.measurement_profile_fingerprint,
                "measurement_profile_fingerprint",
            )
            require_sha256(fingerprint, "measurement_profile_fingerprint")
            if self.nucleus_measurement_identity is not None:
                raise ValueError(
                    "profile measurement run cannot carry nucleus-only identity"
                )
        elif self.nucleus_measurement_identity is None:
            raise ValueError(
                "a run without a measurement profile requires nucleus-only identity"
            )
        elif not isinstance(self.nucleus_measurement_identity, NucleusMeasurementIdentity):
            raise TypeError(
                "nucleus_measurement_identity must be NucleusMeasurementIdentity or None"
            )

        raw_versions = require_mapping(
            self.table_contract_versions,
            "table_contract_versions",
        )
        if not raw_versions:
            raise ValueError("table_contract_versions must be non-empty")
        versions: dict[str, str] = {}
        for role, version in raw_versions.items():
            normalized_role = require_text(role, "table contract role")
            versions[normalized_role] = require_text(version, f"{role} contract version")
        object.__setattr__(
            self,
            "table_contract_versions",
            MappingProxyType(dict(sorted(versions.items()))),
        )

        samples = tuple(self.samples)
        if not samples:
            raise ValueError("measurement run requires at least one sample")
        seen_sample_ids: set[str] = set()
        seen_artifact_paths: set[str] = set()
        for sample in samples:
            if not isinstance(sample, MeasurementRunSample):
                raise TypeError("samples must contain MeasurementRunSample values")
            if sample.sample_id in seen_sample_ids:
                raise ValueError(f"duplicate sample id {sample.sample_id!r}")
            seen_sample_ids.add(sample.sample_id)
            sample.validate_artifact_row_counts()
            for artifact in sample.artifacts:
                if artifact.relative_path in seen_artifact_paths:
                    raise ValueError(
                        f"duplicate artifact relative path {artifact.relative_path!r}"
                    )
                seen_artifact_paths.add(artifact.relative_path)
                version_key = _CONTRACT_VERSION_KEY_BY_ROLE[artifact.table_role]
                expected_version = versions.get(version_key)
                if expected_version is None:
                    raise ValueError(
                        f"artifact table role {artifact.table_role!r} requires "
                        f"{version_key!r} in "
                        "table_contract_versions"
                    )
                if artifact.contract_version != expected_version:
                    raise ValueError(
                        f"artifact contract version for {artifact.table_role!r} does not "
                        "match table_contract_versions"
                    )
        if self.nucleus_measurement_identity is not None:
            nucleus_version = versions.get("nucleus_measurement_contract_version")
            if nucleus_version != self.nucleus_measurement_identity.contract_version:
                raise ValueError(
                    "nucleus measurement identity version must match "
                    "table_contract_versions"
                )
        object.__setattr__(self, "samples", samples)

    @property
    def cohort_eligible(self) -> bool:
        """Whether this run carries the standard, durable provenance grade.

        True for a standard run and False for a weaker quick-look one. This is a
        display-grade marker, not the load-time gate: cohort loading accepts a
        package-free quick-look result and carries its tier through as a label,
        while a package-backed row re-checks its package identity. It restates
        ``provenance_tier`` as a boolean for callers that only need the
        standard/weaker distinction; it never decides whether a run may be
        analyzed.
        """

        return self.provenance_tier == "standard"

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "measurement_run_schema_version": self.measurement_run_schema_version,
            "provenance_tier": self.provenance_tier,
            "measurement_run_id": self.measurement_run_id,
            "tool_version": self.tool_version,
            "timestamp_utc": self.timestamp_utc,
            "measurement_profile_id": self.measurement_profile_id,
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "table_contract_versions": dict(self.table_contract_versions),
            "samples": [sample.to_dict() for sample in self.samples],
        }
        if self.nucleus_measurement_identity is not None:
            payload["nucleus_measurement_identity"] = (
                self.nucleus_measurement_identity.to_dict()
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MeasurementRunManifest:
        # provenance_tier is required, not optional-with-default: every manifest
        # at this schema version carries it, so an absent tier means a malformed
        # file. Defaulting it to "standard" would read such a file back as
        # cohort-eligible, a stronger provenance claim than the file supports.
        required = {
            "measurement_run_schema_version",
            "provenance_tier",
            "measurement_run_id",
            "tool_version",
            "timestamp_utc",
            "measurement_profile_id",
            "measurement_profile_fingerprint",
            "table_contract_versions",
            "samples",
        }
        # The version is judged first: a record of another version may lack or
        # add fields, and the person is better told to re-measure than which
        # field differs.
        if "measurement_run_schema_version" in payload:
            _refuse_unread_schema_version(payload["measurement_run_schema_version"])
        allowed = required | {"nucleus_measurement_identity"}
        reject_unknown_fields(payload, allowed, "measurement run manifest")
        missing = required - set(payload)
        if missing:
            raise ValueError(
                f"measurement run manifest missing required fields {sorted(missing)}"
            )
        raw_samples = _require_sequence(payload["samples"], "samples")
        nucleus_payload = payload.get("nucleus_measurement_identity")
        nucleus_identity = (
            None
            if nucleus_payload is None
            else NucleusMeasurementIdentity.from_dict(
                require_mapping(nucleus_payload, "nucleus_measurement_identity")
            )
        )
        manifest = cls(
            measurement_run_schema_version=payload["measurement_run_schema_version"],  # type: ignore[arg-type]
            provenance_tier=payload["provenance_tier"],  # type: ignore[arg-type]
            measurement_run_id=payload["measurement_run_id"],  # type: ignore[arg-type]
            tool_version=payload["tool_version"],  # type: ignore[arg-type]
            timestamp_utc=payload["timestamp_utc"],  # type: ignore[arg-type]
            measurement_profile_id=payload["measurement_profile_id"],  # type: ignore[arg-type]
            measurement_profile_fingerprint=payload[
                "measurement_profile_fingerprint"
            ],  # type: ignore[arg-type]
            table_contract_versions=require_mapping(
                payload["table_contract_versions"],
                "table_contract_versions",
            ),
            nucleus_measurement_identity=nucleus_identity,
            samples=tuple(
                MeasurementRunSample.from_dict(
                    require_mapping(item, f"samples[{index}]")
                )
                for index, item in enumerate(raw_samples)
            ),
        )
        _refuse_tables_of_other_versions(manifest)
        return manifest

    def fingerprint(self) -> str:
        return fingerprint_payload(self._fingerprint_dict())

    def scientific_fingerprint(self) -> str:
        """Fingerprint producer evidence without reopenable artifact locators."""

        payload = self._fingerprint_dict()
        for sample in payload["samples"]:  # type: ignore[assignment]
            for artifact in sample["artifacts"]:  # type: ignore[index]
                artifact.pop("relative_path", None)
        return fingerprint_payload(payload)

    def _fingerprint_dict(self) -> dict[str, object]:
        """``to_dict`` with what each channel file states keyed by position text.

        A sample's record of what each channel file of its image states is
        keyed by channel position, an integer, and a fingerprint hashes
        mappings keyed by text; a sample recording none hashes unchanged.
        """

        payload = self.to_dict()
        for sample in payload["samples"]:  # type: ignore[assignment]
            stated = sample.get("pixel_size_um_stated_by_channel")  # type: ignore[union-attr]
            if stated:
                sample["pixel_size_um_stated_by_channel"] = (  # type: ignore[index]
                    pixel_size_stated_by_channel_fingerprint_form(stated)
                )
        return payload


def _refuse_unread_schema_version(version: object) -> None:
    """Refuse a run record of any version but the one this build writes."""

    if version != MEASUREMENT_RUN_SCHEMA_VERSION:
        raise RunRecordVersionNotRead(version=version)


def current_table_contract_versions() -> dict[str, str]:
    """The version of each table contract this build writes, by its record key."""

    # Imported here: the table contracts import this module.
    from .measurement_graph import GRAPH_CONTRACT_VERSION
    from .measurement_output import (
        NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
        PER_CILIUM_PROFILE_CONTRACT_VERSION,
        PER_FIELD_SUMMARY_CONTRACT_VERSION,
    )

    return {
        "per_cilium_measurement_contract_version": PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
        "per_cilium_profile_contract_version": PER_CILIUM_PROFILE_CONTRACT_VERSION,
        "per_field_summary_contract_version": PER_FIELD_SUMMARY_CONTRACT_VERSION,
        "nucleus_measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
        "measurement_graph_contract_version": GRAPH_CONTRACT_VERSION,
    }


def _refuse_tables_of_other_versions(manifest: MeasurementRunManifest) -> None:
    """Refuse a read record listing any table not at the version this build writes.

    A run record's schema can stay the same while its tables' contracts move,
    so a record of the current schema can still list tables this build does
    not read. Every reader of a run's tables reads its record first, so the
    check here keeps any of them from reading such a table, an empty one
    included, whose rows carry no version of their own. A writer builds its
    record directly and is not checked against itself.
    """

    current = current_table_contract_versions()
    for sample in manifest.samples:
        for artifact in sample.artifacts:
            key = _CONTRACT_VERSION_KEY_BY_ROLE[artifact.table_role]
            if artifact.contract_version != current[key]:
                raise TableVersionNotRead(artifact.relative_path, artifact.contract_version)
    for key, version in manifest.table_contract_versions.items():
        if current.get(key) != version:
            raise ValueError(
                f"This measurement run record states {key} {version}, which this version "
                "of CiliaSCOPE does not read; measure the images again."
            )


def _validated_relative_artifact_path(value: object) -> str:
    text = require_text(value, "relative_path").replace("\\", "/")
    posix = PurePosixPath(text)
    windows = PureWindowsPath(text)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError("relative_path must be relative")
    if posix == PurePosixPath(".") or any(part == ".." for part in posix.parts):
        raise ValueError("relative_path must name an artifact without parent traversal")
    return posix.as_posix()


def _require_sequence(value: object, field_name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a sequence")
    return value


__all__ = [
    "MEASUREMENT_RUN_SCHEMA_VERSION",
    "MeasurementArtifactSummary",
    "MeasurementArtifactTableRole",
    "MeasurementRunManifest",
    "MeasurementRunSample",
    "NucleusMeasurementIdentity",
    "SampleModelProvenance",
]
