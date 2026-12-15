"""Pre-registration of a cohort analysis before it runs.

The record binds a cohort manifest and analysis plan to a CiliaSCOPE
version. It stores the manifest fingerprint, the plan's SHA-256 digest
and, per sample, the acquisition time and SHA-256 digests of the per-cilium
table and blinded annotation record. Acquisition must be no later than
the authoring time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from packaging.version import InvalidVersion, Version

import ciliascope
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.validators import (
    require_sha256,
    require_text,
)
from ciliascope.contracts.provenance import is_placeholder_provenance_text
from ciliascope.contracts.analysis_families import ProjectLeadApprovalToken
from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.errors import InputRefusal

_PER_CILIUM_CSV = "per_cilium.csv"
_ANNOTATION_SESSION_YAML = "blinded_annotation_session.yaml"


def require_annotation_session_package_dir(row: object) -> Path:
    """Return the package directory holding a sample's blinded annotation record.

    Parameters
    ----------
    row : object
        A cohort manifest row; its ``package_dir`` attribute is read, and
        ``sample_id`` when present names the sample in the error.

    Returns
    -------
    Path
        The row's ``package_dir``.

    Raises
    ------
    ValueError
        If ``package_dir`` is ``None``: the row is a package-free measurement
        result, which carries no blinded annotation record.

    Notes
    -----
    Leave-one-annotator-out splits and pre-registration read the blinded
    annotation record, which exists only inside a sample package. Refusing
    here names the cause instead of letting a ``None`` path fail later in a
    hash read.
    """

    package_dir = getattr(row, "package_dir")
    if package_dir is None:
        sample_id = getattr(row, "sample_id", None)
        raise ValueError(
            "this analysis needs the blinded annotation session, which is only "
            f"in a sample package; sample {sample_id!r} is a package-free "
            "measurement result and has none"
        )
    return Path(package_dir)


_PRE_REGISTRATION_SAMPLE_KEYS = frozenset(
    {
        "sample_id",
        "per_cilium_csv_sha256",
        "acquisition_timestamp_utc",
        "annotation_session_sha256",
    }
)
_PRE_REGISTRATION_RECORD_KEYS = frozenset(
    {
        "cohort_name",
        "manifest_sha256",
        "plan_sha256",
        "authoring_time_utc",
        "ciliascope_version",
        "samples",
        "amendment_rationale",
        "project_lead_approval",
    }
)


class PreRegistrationRefusedError(ValueError):
    """Raised when a pre-registration record would break one of its rules."""


@dataclass(frozen=True)
class PreRegistrationSampleSignature:
    """Per-sample file digests and acquisition time pinned by pre-registration.

    Attributes
    ----------
    sample_id : str
        Cohort sample id.
    per_cilium_csv_sha256 : str
        SHA-256 of the sample's ``per_cilium.csv``, 64 lowercase hex digits.
    acquisition_timestamp_utc : str
        ISO-8601 UTC timestamp ending in ``Z``.
    annotation_session_sha256 : str
        SHA-256 of the package's ``blinded_annotation_session.yaml``.

    Raises
    ------
    TypeError
        If a field is not a string.
    ValueError
        If a field is empty, a digest is not 64 lowercase hex digits or is
        all zeros, or the timestamp is not a UTC ISO-8601 time ending in
        ``Z``.
    """

    sample_id: str
    per_cilium_csv_sha256: str
    acquisition_timestamp_utc: str
    annotation_session_sha256: str

    def __post_init__(self) -> None:
        require_text(self.sample_id, "sample_id")
        require_sha256(self.per_cilium_csv_sha256, "per_cilium_csv_sha256")
        _parse_utc_timestamp(
            self.acquisition_timestamp_utc,
            "acquisition_timestamp_utc",
        )
        require_sha256(self.annotation_session_sha256, "annotation_session_sha256")

    def to_dict(self) -> dict[str, object]:
        """Serialize one sample's pre-registration evidence.

        Returns
        -------
        dict[str, object]
            Identifier, acquisition time and both SHA-256 digests.
        """
        return {
            "sample_id": self.sample_id,
            "per_cilium_csv_sha256": self.per_cilium_csv_sha256,
            "acquisition_timestamp_utc": self.acquisition_timestamp_utc,
            "annotation_session_sha256": self.annotation_session_sha256,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
        *,
        field_name: str = "sample",
    ) -> PreRegistrationSampleSignature:
        """Read the evidence for a pre-registered sample.

        Parameters
        ----------
        payload : Mapping[str, object]
            Sample identifier, timestamp and file digests.
        field_name : str
            Name used to report unexpected fields.

        Returns
        -------
        PreRegistrationSampleSignature
            Checked sample signature.

        Raises
        ------
        TypeError
            If a key is not text or a required value is missing or not text.
        ValueError
            If a key is unexpected or an identifier, timestamp or digest
            fails validation.
        """
        _reject_unexpected_fields(
            payload,
            allowed_keys=_PRE_REGISTRATION_SAMPLE_KEYS,
            field_name=field_name,
        )
        return cls(
            sample_id=_required_payload_text(payload, "sample_id"),
            per_cilium_csv_sha256=_required_payload_text(
                payload,
                "per_cilium_csv_sha256",
            ),
            acquisition_timestamp_utc=_required_payload_text(
                payload,
                "acquisition_timestamp_utc",
            ),
            annotation_session_sha256=_required_payload_text(
                payload,
                "annotation_session_sha256",
            ),
        )


@dataclass(frozen=True)
class PreRegistrationRecord:
    """Bind the cohort fingerprint, sample signatures, plan digest, UTC authoring time
    and software version. An amendment needs both a substantive reason and approval
    for this cohort.
    """

    cohort_name: str
    manifest_sha256: str
    plan_sha256: str
    authoring_time_utc: str
    ciliascope_version: str
    samples: tuple[PreRegistrationSampleSignature, ...]
    amendment_rationale: str | None = None
    project_lead_approval: ProjectLeadApprovalToken | None = None

    def __post_init__(self) -> None:
        require_text(self.cohort_name, "cohort_name")
        require_sha256(self.manifest_sha256, "manifest_sha256")
        require_sha256(self.plan_sha256, "plan_sha256")
        _parse_utc_timestamp(self.authoring_time_utc, "authoring_time_utc")
        _require_version_text(self.ciliascope_version, "ciliascope_version")
        if not self.samples:
            raise ValueError("samples must be non-empty")
        for sample in self.samples:
            if not isinstance(sample, PreRegistrationSampleSignature):
                raise TypeError("samples must contain PreRegistrationSampleSignature values")
        sample_ids = [sample.sample_id for sample in self.samples]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("samples must contain unique sample_id values")
        if self.amendment_rationale is not None:
            _validate_provenance_text(
                self.amendment_rationale,
                "amendment_rationale",
            )
            _validate_amendment_approval(
                self.project_lead_approval,
                cohort_name=self.cohort_name,
            )
        elif self.project_lead_approval is not None:
            raise PreRegistrationRefusedError(
                "project-lead approval requires an amendment rationale"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize the pre-registration record.

        Returns
        -------
        dict[str, object]
            Cohort, manifest and plan evidence, authoring time, software
            version and sample signatures. Includes the rationale and
            approval for an amendment.

        Raises
        ------
        RuntimeError
            If an amendment lacks approval after validation.
        """
        payload: dict[str, object] = {
            "cohort_name": self.cohort_name,
            "manifest_sha256": self.manifest_sha256,
            "plan_sha256": self.plan_sha256,
            "authoring_time_utc": self.authoring_time_utc,
            "ciliascope_version": self.ciliascope_version,
            "samples": [sample.to_dict() for sample in self.samples],
        }
        if self.amendment_rationale is not None:
            payload["amendment_rationale"] = self.amendment_rationale
            if self.project_lead_approval is None:
                raise RuntimeError("amendment approval missing after validation")
            payload["project_lead_approval"] = self.project_lead_approval.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PreRegistrationRecord:
        """Read a pre-registration record from its YAML mapping.

        Parameters
        ----------
        payload : Mapping[str, object]
            The parsed record.

        Returns
        -------
        PreRegistrationRecord
            The validated record.

        Raises
        ------
        InputRefusal
            If the payload holds a key this version does not write, such as a
            version recorded under a key other than ``ciliascope_version``.
            A pre-registered analysis runs on the version it was registered
            under, so such a record is refused rather than rewritten, and the
            message says to run the analysis with that version.
        TypeError
            If a key is not a string, a sample or the approval is not a
            mapping, or a field is not a string.
        ValueError
            If ``samples`` is not a sequence, or a field is missing or
            malformed (see the class).
        PreRegistrationRefusedError
            Under the amendment rules of the class.
        """
        try:
            _reject_unexpected_fields(
                payload,
                allowed_keys=_PRE_REGISTRATION_RECORD_KEYS,
                field_name="pre_registration",
            )
        except ValueError as err:
            raise InputRefusal(
                f"{err}; this version of CiliaSCOPE did not write this pre-registration and "
                "does not read it, so run the analysis with the version it was "
                "pre-registered under"
            ) from err
        samples = payload.get("samples")
        if isinstance(samples, str) or not isinstance(samples, Sequence):
            raise ValueError("pre_registration samples must be a sequence")
        return cls(
            cohort_name=_required_payload_text(payload, "cohort_name"),
            manifest_sha256=_required_payload_text(payload, "manifest_sha256"),
            plan_sha256=_required_payload_text(payload, "plan_sha256"),
            authoring_time_utc=_required_payload_text(
                payload,
                "authoring_time_utc",
            ),
            ciliascope_version=_required_payload_text(
                payload,
                "ciliascope_version",
            ),
            samples=tuple(
                PreRegistrationSampleSignature.from_dict(
                    _required_mapping(item, f"samples[{index}]"),
                    field_name=f"samples[{index}]",
                )
                for index, item in enumerate(samples)
            ),
            amendment_rationale=(
                None
                if payload.get("amendment_rationale") is None
                else _required_payload_text(payload, "amendment_rationale")
            ),
            project_lead_approval=(
                None
                if payload.get("project_lead_approval") is None
                else ProjectLeadApprovalToken.from_dict(
                    _required_mapping(
                        payload.get("project_lead_approval"),
                        "project_lead_approval",
                    )
                )
            ),
        )


def emit_pre_registration(
    manifest: CohortManifest,
    *,
    plan_path: str | Path,
    output_path: str | Path,
    authoring_time_utc: str,
    ciliascope_version: str | None = None,
    amendment_rationale: str | None = None,
    project_lead_approval: ProjectLeadApprovalToken | None = None,
) -> PreRegistrationRecord:
    """Sign the plan, per-cilium tables and blinded annotation records without
    overwriting the plan or an existing record. Require packaged samples acquired by
    the authoring time and a known software version. Confirmatory analyses reject
    development, local and 0.0.0 versions.
    """

    if not isinstance(manifest, CohortManifest):
        raise TypeError("manifest must be a CohortManifest")
    if ciliascope_version is None:
        ciliascope_version = ciliascope.provenance_version
    if ciliascope_version is None:
        raise PreRegistrationRefusedError(
            "pre-registration refuses a ciliascope source checkout with no "
            "built version; install or build the package so the "
            "pre-registration can name the version the analysis must run on"
        )
    version = _require_version_text(ciliascope_version, "ciliascope_version")
    authoring_time = _parse_utc_timestamp(authoring_time_utc, "authoring_time_utc")
    _validate_confirmatory_version_policy(manifest, version)
    plan = Path(plan_path)
    output = Path(output_path)
    _refuse_plan_overwrite(plan, output)
    _refuse_existing_output(output)
    plan_sha = _sha256_existing_file(plan, "plan_path")
    samples = tuple(_sample_signature(row, authoring_time) for row in manifest.samples)
    record = PreRegistrationRecord(
        cohort_name=manifest.cohort_name,
        manifest_sha256=manifest.fingerprint(),
        plan_sha256=plan_sha,
        authoring_time_utc=authoring_time_utc,
        ciliascope_version=version,
        samples=samples,
        amendment_rationale=amendment_rationale,
        project_lead_approval=project_lead_approval,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(output, record.to_dict())
    return record


def validate_pre_registration_record_against_manifest(
    record: PreRegistrationRecord,
    manifest: CohortManifest,
) -> None:
    """Recheck the rules of a record that depend on the manifest it is run with.

    Parameters
    ----------
    record : PreRegistrationRecord
        The pre-registration being honoured.
    manifest : CohortManifest
        The manifest about to run.

    Raises
    ------
    TypeError
        If either argument has the wrong type.
    PreRegistrationRefusedError
        If a family of `manifest` is ``confirmatory`` and the recorded version
        is not a release, or a recorded acquisition time is later than the
        authoring time.
    """

    if not isinstance(record, PreRegistrationRecord):
        raise TypeError("record must be a PreRegistrationRecord")
    if not isinstance(manifest, CohortManifest):
        raise TypeError("manifest must be a CohortManifest")
    _validate_confirmatory_version_policy(manifest, record.ciliascope_version)
    authoring_time = _parse_utc_timestamp(
        record.authoring_time_utc,
        "authoring_time_utc",
    )
    for sample in record.samples:
        acquisition_time = _parse_utc_timestamp(
            sample.acquisition_timestamp_utc,
            "acquisition_timestamp_utc",
        )
        if acquisition_time > authoring_time:
            raise PreRegistrationRefusedError(
                f"sample {sample.sample_id!r} acquisition timestamp is post-dated "
                "relative to pre-registration authoring time"
            )


def _sample_signature(
    row: object,
    authoring_time: datetime,
) -> PreRegistrationSampleSignature:
    sample_id = require_text(getattr(row, "sample_id"), "sample_id")
    package_dir = require_annotation_session_package_dir(row)
    tables_dir = Path(getattr(row, "measurement_run_manifest_path")).parent
    acquisition_timestamp = getattr(row, "acquisition_timestamp_utc")
    if acquisition_timestamp is None:
        raise PreRegistrationRefusedError("acquisition_timestamp_utc is required")
    acquisition_time = _parse_utc_timestamp(
        acquisition_timestamp,
        "acquisition_timestamp_utc",
    )
    if acquisition_time > authoring_time:
        raise PreRegistrationRefusedError(
            f"sample {sample_id!r} acquisition timestamp is post-dated relative "
            "to pre-registration authoring time"
        )
    return PreRegistrationSampleSignature(
        sample_id=sample_id,
        per_cilium_csv_sha256=_sha256_existing_file(
            tables_dir / _PER_CILIUM_CSV,
            _PER_CILIUM_CSV,
        ),
        acquisition_timestamp_utc=acquisition_timestamp,
        annotation_session_sha256=_sha256_existing_file(
            package_dir / _ANNOTATION_SESSION_YAML,
            _ANNOTATION_SESSION_YAML,
        ),
    )


def _validate_confirmatory_version_policy(
    manifest: CohortManifest,
    ciliascope_version: str,
) -> None:
    intents = {family.analysis_intent for family in manifest.analyses_by_family.values()}
    if "confirmatory" not in intents:
        return
    if not _is_release_version(ciliascope_version):
        raise PreRegistrationRefusedError(
            f"pre-registration refuses an unreleased ciliascope_version {ciliascope_version!r} "
            "when any analysis family is confirmatory; a confirmatory analysis must run "
            "on a released package version"
        )


def _require_version_text(value: object, field_name: str) -> str:
    text = require_text(value, field_name)
    try:
        Version(text)
    except InvalidVersion as exc:
        raise ValueError(f"{field_name} must be a valid version string") from exc
    return text


def _is_release_version(version: str) -> bool:
    """Check the release identifier for a version-pinned install.

    Reject unparseable versions, development releases (``.devN``), local
    segments (such as ``+g<commit>`` from a source checkout) and base version
    ``0.0.0`` (the version-control fallback). Other pre-releases (alpha,
    beta, release candidate) and post-releases qualify. The check does
    not query an index to verify that the wheel was published.
    """

    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    if parsed.is_devrelease or parsed.local is not None:
        return False
    return parsed.base_version != "0.0.0"


def _validate_amendment_approval(
    approval: ProjectLeadApprovalToken | None,
    *,
    cohort_name: str,
) -> None:
    if not isinstance(approval, ProjectLeadApprovalToken):
        raise PreRegistrationRefusedError(
            "pre-registration amendments require a project-lead approval token"
        )
    if approval.approval_kind != "pre_registration_amendment":
        raise PreRegistrationRefusedError(
            "pre-registration amendment approval_kind must be 'pre_registration_amendment'"
        )
    if approval.cohort_name != cohort_name:
        raise PreRegistrationRefusedError(
            "pre-registration amendment approval cohort_name must match the cohort"
        )


def _validate_provenance_text(value: object, field_name: str) -> str:
    text = require_text(value, field_name)
    if is_placeholder_provenance_text(text):
        raise PreRegistrationRefusedError(
            f"{field_name} must be absent when unknown, not placeholder {text!r}"
        )
    return text


def _refuse_plan_overwrite(plan_path: Path, output_path: Path) -> None:
    if plan_path.resolve(strict=False) == output_path.resolve(strict=False):
        raise PreRegistrationRefusedError(
            "pre-registration output_path must not overwrite the pinned plan"
        )


def _refuse_existing_output(output_path: Path) -> None:
    if output_path.exists():
        raise PreRegistrationRefusedError(
            f"pre-registration output_path already exists: {output_path}"
        )


def _required_payload_text(payload: Mapping[str, object], field_name: str) -> str:
    return require_text(payload.get(field_name), field_name)


def _required_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return value


def _reject_unexpected_fields(
    payload: Mapping[object, object],
    *,
    allowed_keys: frozenset[str],
    field_name: str,
) -> None:
    unexpected: list[str] = []
    for key in payload:
        if not isinstance(key, str):
            raise TypeError(f"{field_name} keys must be strings")
        if key not in allowed_keys:
            unexpected.append(key)
    if unexpected:
        raise ValueError(f"unexpected {field_name} fields: {sorted(unexpected)}")


def _sha256_existing_file(path: Path, field_name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} not found: {path}")
    return sha256_of_file(path)


def _parse_utc_timestamp(value: object, field_name: str) -> datetime:
    text = require_text(value, field_name)
    if not text.endswith("Z"):
        raise ValueError(f"{field_name} must be a UTC timestamp ending in 'Z'")
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field_name} must be a UTC timestamp")
    return parsed.astimezone(UTC)


__all__ = [
    "PreRegistrationRecord",
    "PreRegistrationRefusedError",
    "PreRegistrationSampleSignature",
    "emit_pre_registration",
    "validate_pre_registration_record_against_manifest",
]
