"""Check each requested cohort endpoint against the run record and final CSV.

Contradictory evidence raises AvailabilityIntegrityError. A field with no
expected objects can be valid_empty even though it contributes no rows.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from ciliascope.analysis.recipe_catalog import resolve_analysis_recipe
from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.contracts.analysis_endpoints import (
    AnalysisEndpointDeclaration,
    EndpointCapabilityRequest,
    EndpointEvidenceRequirement,
)
from ciliascope.contracts.analysis_recipe import AnalysisRecipe
from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_MEASUREMENT_CONTRACT_ID,
    PER_FIELD_SUMMARY_CONTRACT_ID,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
)
from ciliascope.contracts.measurement_run import (
    MeasurementArtifactSummary,
    MeasurementRunSample,
)
from ciliascope.contracts.measurement_status import (
    ELIGIBILITY_REASONS,
    MEASUREMENT_REASON_CODES,
    MeasurementPropertySummary,
    MeasurementReasonCode,
)

AvailabilityStatus = Literal["available", "valid_empty", "unavailable"]
AvailabilityReasonCode = MeasurementReasonCode | Literal["mixed_failure"]

_LOG = logging.getLogger(__name__)

_AVAILABILITY_REASON_CODES = frozenset((*MEASUREMENT_REASON_CODES, "mixed_failure"))
# The contract id each source table role carries and the one version of it
# this build writes and reads.
_SOURCE_CONTRACT_BY_ROLE: Mapping[str, tuple[str, str]] = {
    "per_cilium": (
        PER_CILIUM_MEASUREMENT_CONTRACT_ID,
        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    ),
    "per_field_summary": (
        PER_FIELD_SUMMARY_CONTRACT_ID,
        PER_FIELD_SUMMARY_CONTRACT_VERSION,
    ),
    "per_nucleus": (
        NUCLEUS_MEASUREMENT_CONTRACT_ID,
        NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    ),
}
_MISSING_EVIDENCE_REASON: Mapping[EndpointEvidenceRequirement, MeasurementReasonCode] = {
    "calibration": "missing_calibration",
    "source_provenance": "missing_provenance",
    "parent_link_provenance": "unresolved_parent_link_provenance",
    "nucleus_denominator": "missing_denominator",
}


class AvailabilityIntegrityError(ValueError):
    """Producer evidence contradicts the final artifact or endpoint contract."""


class EndpointUnavailableEverywhereError(AvailabilityIntegrityError):
    """No image has usable evidence. The unavailable attribute holds each image's verdict."""

    def __init__(self, unavailable: tuple[EndpointAvailability, ...]) -> None:
        self.unavailable = unavailable
        super().__init__(unavailable_everywhere_text(unavailable, lambda sample_id: sample_id))


def unavailable_everywhere_text(
    unavailable: tuple[EndpointAvailability, ...], name: Callable[[str], str]
) -> str:
    """List each image's reason for exclusion using the supplied display names."""

    rendered = "; ".join(
        f"{name(entry.sample_id)}: {entry.reason_code} ({entry.detail})" for entry in unavailable
    )
    return f"requested capability is unavailable on every image: {rendered}"


class EndpointNotProducedError(AvailabilityIntegrityError):
    """The run lacks a property summary or its table. A missing table alone cannot tell
    us whether it was written.
    """


def _words_list(items: Sequence[str]) -> str:
    """``a``, ``a and b``, or ``a, b and c``, for a sentence."""

    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _relative_to_root(table_path: Path, relative_to: str | Path) -> str:
    """The table's path under its manifest root, refused before any read if outside."""

    root = Path(relative_to).resolve(strict=False)
    resolved = table_path.resolve(strict=False)
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise AvailabilityIntegrityError(
            f"measurement artifact is outside its manifest root: {table_path}"
        ) from exc


def parse_measurement_csv(
    payload: bytes, path: Path
) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    """Parse UTF-8 CSV bytes into a header and rows. The path identifies errors only."""

    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AvailabilityIntegrityError(f"measurement artifact is not UTF-8 CSV: {path}") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames is None:
        raise AvailabilityIntegrityError(f"measurement artifact has no CSV header: {path}")
    return tuple(reader.fieldnames), tuple(dict(row) for row in reader)


@dataclass(frozen=True)
class VerifiedTableMetadata:
    """Content digest, row count, ordered columns and path relative to the manifest root."""

    relative_path: str
    sha256: str
    row_count: int
    columns: tuple[str, ...]

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        relative_to: str | Path,
        required_constant_columns: Mapping[str, str] | None = None,
    ) -> VerifiedTableMetadata:
        """Check the path is under the manifest root before reading and verifying the CSV.

        A missing table raises EndpointNotProducedError.
        """
        table_path = Path(path)
        _relative_to_root(table_path, relative_to)
        if not table_path.is_file():
        # Report a missing table in the same way as a missing property summary.
            raise EndpointNotProducedError(
                f"measurement artifact does not exist: {table_path}"
            )
        payload = table_path.resolve(strict=False).read_bytes()
        header, rows = parse_measurement_csv(payload, table_path)
        return cls.from_document(
            table_path,
            relative_to=relative_to,
            sha256=hashlib.sha256(payload).hexdigest(),
            header=header,
            rows=rows,
            required_constant_columns=required_constant_columns,
        )

    @classmethod
    def from_document(
        cls,
        path: str | Path,
        *,
        relative_to: str | Path,
        sha256: str,
        header: Sequence[str],
        rows: Sequence[Mapping[str, str]],
        required_constant_columns: Mapping[str, str] | None = None,
    ) -> VerifiedTableMetadata:
        """Verify parsed rows against the supplied header and contract versions.

        The digest must come from the same bytes. Reject paths outside the manifest
        root, blank headers and missing or inconsistent version columns.
        """

        table_path = Path(path)
        relative_path = _relative_to_root(table_path, relative_to)
        columns = tuple(header)
        if not columns or any(not column for column in columns):
            raise AvailabilityIntegrityError(
                f"measurement artifact has an invalid CSV header: {table_path}"
            )
        required_constants = dict(required_constant_columns or {})
        missing_constants = tuple(column for column in required_constants if column not in columns)
        if missing_constants:
            raise AvailabilityIntegrityError(
                f"{table_path} lacks the column{'s' if len(missing_constants) > 1 else ''} "
                f"{_words_list(missing_constants)}, which every measurement table "
                "from this version of CiliaSCOPE has; measure the images again."
            )
        row_count = 0
        for row_number, row in enumerate(rows, start=2):
            row_count += 1
            for column, accepted in required_constants.items():
                actual = row.get(column)
                if actual != accepted:
                    _LOG.info(
                        "%s row %d has %s=%r; this version reads %r",
                        table_path,
                        row_number,
                        column,
                        actual,
                        accepted,
                    )
                    if not actual:
                        raise AvailabilityIntegrityError(
                            f"{table_path} does not say which version of the measurement "
                            "tables it follows; measure the images again."
                        )
                    raise AvailabilityIntegrityError(
                        f"{table_path} follows version {actual} of the measurement "
                        "tables, which this version of CiliaSCOPE does not read; "
                        "measure the images again."
                    )
        return cls(
            relative_path=relative_path,
            sha256=sha256,
            row_count=row_count,
            columns=columns,
        )

    def to_dict(self) -> dict[str, object]:
        """Record the table identity and relative location."""
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "row_count": self.row_count,
            "columns": list(self.columns),
        }


@dataclass(frozen=True)
class EndpointAvailability:
    """Evidence for one sample and one endpoint variant.

    Only unavailable endpoints carry a reason code and detail. Per-object
    reason counts also accompany usable samples with partial measurements.
    """

    sample_id: str
    request: EndpointCapabilityRequest
    status: AvailabilityStatus
    reason_code: AvailabilityReasonCode | None
    detail: str | None
    expected_observation_count: int
    observed_row_count: int
    sample_package_fingerprint: str
    sample_payload_fingerprint: str
    measurement_profile_fingerprint: str | None
    producer_manifest_fingerprint: str
    producer_property_summary_fingerprint: str
    producer_id: str
    producer_version: str
    producer_quantity_id: str | None
    endpoint_contract_version: str
    endpoint_contract_fingerprint: str
    source_artifact_relative_path: str
    source_artifact_sha256: str
    source_contract_id: str
    source_contract_version: str
    verified_columns: tuple[str, ...]
    verified_evidence: tuple[EndpointEvidenceRequirement, ...]
    reason_counts: Mapping[MeasurementReasonCode, int]

    def __post_init__(self) -> None:
        if self.status not in {"available", "valid_empty", "unavailable"}:
            raise ValueError(f"unknown availability status {self.status!r}")
        if self.reason_code is not None and self.reason_code not in _AVAILABILITY_REASON_CODES:
            raise ValueError(f"unknown availability reason {self.reason_code!r}")
        if self.status == "unavailable":
            if self.reason_code is None or not self.detail:
                raise ValueError("unavailable evidence requires a reason and detail")
        elif self.reason_code is not None or self.detail is not None:
            raise ValueError("available evidence carries neither reason nor detail")
        object.__setattr__(
            self,
            "reason_counts",
            MappingProxyType(dict(sorted(self.reason_counts.items()))),
        )

    def scientific_dict(self) -> dict[str, object]:
        """Keep the table digest but omit its location from the scientific identity."""

        payload = self.to_dict()
        payload.pop("source_artifact_relative_path")
        return payload

    def to_dict(self) -> dict[str, object]:
        """Include both the evidence and the table location."""
        return {
            "sample_id": self.sample_id,
            "request": self.request.to_dict(),
            "status": self.status,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "expected_observation_count": self.expected_observation_count,
            "observed_row_count": self.observed_row_count,
            "sample_package_fingerprint": self.sample_package_fingerprint,
            "sample_payload_fingerprint": self.sample_payload_fingerprint,
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "producer_manifest_fingerprint": self.producer_manifest_fingerprint,
            "producer_property_summary_fingerprint": (self.producer_property_summary_fingerprint),
            "producer_id": self.producer_id,
            "producer_version": self.producer_version,
            "producer_quantity_id": self.producer_quantity_id,
            "endpoint_contract_version": self.endpoint_contract_version,
            "endpoint_contract_fingerprint": self.endpoint_contract_fingerprint,
            "source_artifact_relative_path": self.source_artifact_relative_path,
            "source_artifact_sha256": self.source_artifact_sha256,
            "source_contract_id": self.source_contract_id,
            "source_contract_version": self.source_contract_version,
            "verified_columns": list(self.verified_columns),
            "verified_evidence": list(self.verified_evidence),
            "reason_counts": dict(self.reason_counts),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> EndpointAvailability:
        """Load a recorded verdict without reopening its source tables."""
        return cls(
            sample_id=str(payload["sample_id"]),
            request=EndpointCapabilityRequest.from_dict(_mapping(payload["request"], "request")),
            status=payload["status"],  # type: ignore[arg-type]
            reason_code=payload["reason_code"],  # type: ignore[arg-type]
            detail=payload["detail"],  # type: ignore[arg-type]
            expected_observation_count=_integer(
                payload["expected_observation_count"],
                "expected_observation_count",
            ),
            observed_row_count=_integer(payload["observed_row_count"], "observed_row_count"),
            sample_package_fingerprint=str(payload["sample_package_fingerprint"]),
            sample_payload_fingerprint=str(payload["sample_payload_fingerprint"]),
            measurement_profile_fingerprint=(
                None
                if payload["measurement_profile_fingerprint"] is None
                else str(payload["measurement_profile_fingerprint"])
            ),
            producer_manifest_fingerprint=str(payload["producer_manifest_fingerprint"]),
            producer_property_summary_fingerprint=str(
                payload["producer_property_summary_fingerprint"]
            ),
            producer_id=str(payload["producer_id"]),
            producer_version=str(payload["producer_version"]),
            producer_quantity_id=(
                None
                if payload["producer_quantity_id"] is None
                else str(payload["producer_quantity_id"])
            ),
            endpoint_contract_version=str(payload["endpoint_contract_version"]),
            endpoint_contract_fingerprint=str(payload["endpoint_contract_fingerprint"]),
            source_artifact_relative_path=str(payload["source_artifact_relative_path"]),
            source_artifact_sha256=str(payload["source_artifact_sha256"]),
            source_contract_id=str(payload["source_contract_id"]),
            source_contract_version=str(payload["source_contract_version"]),
            verified_columns=tuple(_strings(payload["verified_columns"], "verified_columns")),
            verified_evidence=tuple(  # type: ignore[arg-type]
                _strings(payload["verified_evidence"], "verified_evidence")
            ),
            reason_counts={
                str(reason): _integer(count, f"reason_counts[{reason!r}]")
                for reason, count in _mapping(payload["reason_counts"], "reason_counts").items()
            },  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class AvailabilitySnapshot:
    """Cohort verdicts with file locations kept separate from the scientific fingerprint."""

    snapshot_schema_version: str
    requests: tuple[EndpointCapabilityRequest, ...]
    entries: tuple[EndpointAvailability, ...]
    scientific_source_fingerprint: str
    locator_metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        if self.snapshot_schema_version != "1.0.0":
            raise ValueError("unsupported availability snapshot schema")
        object.__setattr__(
            self,
            "locator_metadata",
            MappingProxyType(dict(self.locator_metadata)),
        )

    @classmethod
    def from_verified_entries(
        cls,
        cohort_manifest: CohortManifest,
        requests: tuple[EndpointCapabilityRequest, ...],
        entries: tuple[EndpointAvailability, ...],
    ) -> AvailabilitySnapshot:
        """Require exactly one verified verdict for each cohort sample and distinct request.

        Fingerprint the cohort, requests and evidence independently of file locations.
        """
        requests = tuple(requests)
        entries = tuple(entries)
        if not requests:
            raise ValueError("availability snapshot requires at least one request")
        if not entries:
            raise ValueError("availability snapshot requires at least one entry")
        request_set = set(requests)
        if len(request_set) != len(requests):
            raise ValueError("availability snapshot requests must be unique")
        cohort_sample_ids = {row.sample_id for row in cohort_manifest.samples}
        for entry in entries:
            if entry.request not in request_set:
                raise ValueError("availability entry request is absent from snapshot requests")
            if entry.sample_id not in cohort_sample_ids:
                raise ValueError("availability entry sample is absent from cohort")
        expected_coverage = {
            (sample_id, request) for sample_id in cohort_sample_ids for request in requests
        }
        observed_coverage = [(entry.sample_id, entry.request) for entry in entries]
        if (
            len(observed_coverage) != len(expected_coverage)
            or set(observed_coverage) != expected_coverage
        ):
            raise ValueError(
                "availability entries must cover every cohort sample and request exactly once"
            )

        scientific_payload = {
            "cohort": _scientific_cohort_payload(cohort_manifest),
            "requests": [request.to_dict() for request in requests],
            "entries": [entry.scientific_dict() for entry in entries],
        }
        locator_metadata = _cohort_locator_metadata(cohort_manifest, entries)
        return cls(
            snapshot_schema_version="1.0.0",
            requests=requests,
            entries=entries,
            scientific_source_fingerprint=fingerprint_payload(scientific_payload),
            locator_metadata=locator_metadata,
        )

    def to_dict(self) -> dict[str, object]:
        """Include the scientific fingerprint and file locations."""
        return {
            "snapshot_schema_version": self.snapshot_schema_version,
            "requests": [request.to_dict() for request in self.requests],
            "entries": [entry.to_dict() for entry in self.entries],
            "scientific_source_fingerprint": self.scientific_source_fingerprint,
            "locator_metadata": _plain(self.locator_metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AvailabilitySnapshot:
        """Read the recorded fingerprint and verdicts without recomputing identity or
        checking coverage.
        """
        return cls(
            snapshot_schema_version=str(payload["snapshot_schema_version"]),
            requests=tuple(
                EndpointCapabilityRequest.from_dict(_mapping(item, "request"))
                for item in _sequence(payload["requests"], "requests")
            ),
            entries=tuple(
                EndpointAvailability.from_dict(_mapping(item, "entry"))
                for item in _sequence(payload["entries"], "entries")
            ),
            scientific_source_fingerprint=str(payload["scientific_source_fingerprint"]),
            locator_metadata=_mapping(payload["locator_metadata"], "locator_metadata"),
        )

    def fingerprint(self) -> str:
        """Hash the complete snapshot, including file locations."""
        return fingerprint_payload(self.to_dict())

    def entries_for(
        self,
        request: EndpointCapabilityRequest,
    ) -> tuple[EndpointAvailability, ...]:
        """Return matches for this exact endpoint variant in snapshot order."""

        return tuple(entry for entry in self.entries if entry.request == request)

    def require_runnable(
        self, request: EndpointCapabilityRequest
    ) -> tuple[EndpointAvailability, ...]:
        """Return the unavailable verdicts so the caller can exclude those samples.

        An unknown request raises AvailabilityIntegrityError. If every sample is
        unavailable, raise EndpointUnavailableEverywhereError with their reasons.
        """

        if request not in self.requests:
            raise AvailabilityIntegrityError(
                "availability snapshot does not contain the requested capability"
            )
        entries = self.entries_for(request)
        if not entries:
            raise AvailabilityIntegrityError(
                "availability snapshot has no sample evidence for the request"
            )
        unavailable = tuple(entry for entry in entries if entry.status == "unavailable")
        if len(unavailable) == len(entries):
            raise EndpointUnavailableEverywhereError(unavailable)
        return unavailable


def derive_endpoint_availability(
    *,
    producer_sample: MeasurementRunSample,
    request: EndpointCapabilityRequest,
    declaration: AnalysisEndpointDeclaration,
    measurement_profile_fingerprint: str | None,
    producer_manifest_fingerprint: str,
    verified_table: VerifiedTableMetadata,
    verified_evidence: frozenset[EndpointEvidenceRequirement],
    analysis_recipe: AnalysisRecipe | None = None,
    analysis_intent: Literal["exploratory", "confirmatory"] | None = None,
    required_reducer: tuple[str, str] | None = None,
    sample_id: str | None = None,
) -> EndpointAvailability:
    """Decide whether a sample can contribute to this endpoint. Check the run record
    against the final table first. A discrepancy raises AvailabilityIntegrityError
    and a missing property summary raises EndpointNotProducedError.

    Intent and reducer constraints require a recipe. Confirmatory analyses exclude
    workflow-only recipes. Reported recipes must match the validated catalogue. Use
    the cohort sample ID to distinguish repeated names across runs.
    """

    if declaration.endpoint_id != request.endpoint_id:
        raise AvailabilityIntegrityError("endpoint declaration does not match request")
    variant = declaration.capability_variant_for(request)
    summary = _property_summary(producer_sample, declaration, variant)
    artifact = _source_artifact(producer_sample, declaration.source_table_role)
    expected_contract = _SOURCE_CONTRACT_BY_ROLE.get(declaration.source_table_role)
    if expected_contract is None:
        raise AvailabilityIntegrityError(
            f"unsupported source table role {declaration.source_table_role!r}"
        )
    expected_id, expected_version = expected_contract
    if artifact.contract_id != expected_id or artifact.contract_version != expected_version:
        raise AvailabilityIntegrityError(
            "source artifact contract does not match the executable endpoint contract"
        )
    if artifact.relative_path != verified_table.relative_path:
        raise AvailabilityIntegrityError("source artifact path does not match verified table")
    if artifact.sha256 != verified_table.sha256:
        raise AvailabilityIntegrityError("source artifact hash does not match final table")
    if artifact.row_count != verified_table.row_count:
        raise AvailabilityIntegrityError("source artifact row count does not match final table")
    if summary.emitted_row_count != verified_table.row_count:
        raise AvailabilityIntegrityError("producer emitted row count disagrees with final table")
    if summary.successful_observation_count > verified_table.row_count:
        raise AvailabilityIntegrityError(
            "zero-row artifact contradicts successful producer observations"
        )
    if summary.source_table_role != declaration.source_table_role:
        raise AvailabilityIntegrityError("producer property source table role is contradictory")
    required_columns = declaration.required_columns_for(request)
    missing_columns = tuple(
        column for column in required_columns if column not in verified_table.columns
    )
    if missing_columns:
        raise AvailabilityIntegrityError(
            f"source artifact header is missing required column(s) {missing_columns}"
        )

    common = {
        "sample_id": producer_sample.sample_id if sample_id is None else sample_id,
        "request": request,
        "expected_observation_count": summary.expected_observation_count,
        "observed_row_count": verified_table.row_count,
        "sample_package_fingerprint": producer_sample.sample_package_fingerprint,
        "sample_payload_fingerprint": producer_sample.sample_payload_fingerprint,
        "measurement_profile_fingerprint": measurement_profile_fingerprint,
        "producer_manifest_fingerprint": producer_manifest_fingerprint,
        "producer_property_summary_fingerprint": fingerprint_payload(summary.to_dict()),
        "producer_id": summary.producer_id,
        "producer_version": summary.producer_version,
        "producer_quantity_id": summary.producer_quantity_id,
        "endpoint_contract_version": declaration.contract_version,
        "endpoint_contract_fingerprint": declaration.contract_fingerprint,
        "source_artifact_relative_path": artifact.relative_path,
        "source_artifact_sha256": artifact.sha256,
        "source_contract_id": artifact.contract_id,
        "source_contract_version": artifact.contract_version,
        "verified_columns": required_columns,
        "verified_evidence": tuple(sorted(verified_evidence)),
        "reason_counts": summary.reason_counts,
    }

    recipe_verdict = _recipe_availability_verdict(
        recipe=analysis_recipe,
        request=request,
        measurement_profile_fingerprint=measurement_profile_fingerprint,
        producer_id=summary.producer_id,
        producer_version=summary.producer_version,
        analysis_intent=analysis_intent,
        required_reducer=required_reducer,
    )
    if recipe_verdict is not None:
        reason_code, detail = recipe_verdict
        return EndpointAvailability(
            **common,
            status="unavailable",
            reason_code=reason_code,
            detail=detail,
        )

    missing_evidence = tuple(
        evidence for evidence in declaration.required_evidence if evidence not in verified_evidence
    )
    if missing_evidence:
        reason = _MISSING_EVIDENCE_REASON[missing_evidence[0]]
        return EndpointAvailability(
            **common,
            status="unavailable",
            reason_code=reason,
            detail=f"required evidence is not verified: {missing_evidence[0]}",
        )

    if not summary.requested:
        return EndpointAvailability(
            **common,
            status="unavailable",
            reason_code="not_requested",
            detail="the measurement recipe did not request this property",
        )

    # A failed or skipped observation is one object the producer could not
    # measure, not a verdict on the sample: the sample contributes every
    # object that was measured and carries the failure counts in
    # ``reason_counts`` so the readout can say how many were left out and why.
    # Only a sample where nothing at all was measured has no observation to
    # carry, and that is reported with the failure's own reason.
    failed = summary.failed_input_count + summary.failed_computation_count
    if (failed or summary.skipped_observation_count) and not summary.successful_observation_count:
        reasons = tuple(
            reason for reason in summary.reason_counts if reason not in ELIGIBILITY_REASONS
        )
        reason_code: AvailabilityReasonCode = reasons[0] if len(reasons) == 1 else "mixed_failure"
        return EndpointAvailability(
            **common,
            status="unavailable",
            reason_code=reason_code,
            detail=_reason_detail(summary),
        )

    # An ineligible observation is not a failed one: the endpoint's contract
    # placed it outside scope, so the sample still contributes every object
    # that remains in scope. When every measured object is ineligible there is
    # no observation to carry, reported as its own outcome rather than as an
    # empty field, because a field whose objects were all refused and a field
    # holding no object at all have different causes.
    if summary.ineligible_observation_count and not summary.successful_observation_count:
        eligibility_reasons = tuple(
            reason for reason in summary.reason_counts if reason in ELIGIBILITY_REASONS
        )
        return EndpointAvailability(
            **common,
            status="unavailable",
            reason_code=(
                eligibility_reasons[0] if len(eligibility_reasons) == 1 else "mixed_failure"
            ),
            detail=_reason_detail(summary),
        )

    if summary.expected_observation_count == 0:
        if not summary.is_valid_empty or verified_table.row_count != 0:
            raise AvailabilityIntegrityError(
                "zero-observation evidence does not satisfy the valid-empty contract"
            )
        return EndpointAvailability(
            **common,
            status="valid_empty",
            reason_code=None,
            detail=None,
        )

    # Reaching here means at least one object was measured, so every expected
    # observation is successful, ineligible, failed, or skipped. Any shortfall
    # is unaccounted-for evidence rather than a usable endpoint.
    if (
        summary.successful_observation_count
        + summary.ineligible_observation_count
        + failed
        + summary.skipped_observation_count
        != summary.expected_observation_count
    ):
        raise AvailabilityIntegrityError(
            "successful producer count does not cover expected observations"
        )
    return EndpointAvailability(
        **common,
        status="available",
        reason_code=None,
        detail=None,
    )


def _recipe_availability_verdict(
    *,
    recipe: AnalysisRecipe | None,
    request: EndpointCapabilityRequest,
    measurement_profile_fingerprint: str | None,
    producer_id: str,
    producer_version: str,
    analysis_intent: Literal["exploratory", "confirmatory"] | None,
    required_reducer: tuple[str, str] | None,
) -> tuple[MeasurementReasonCode, str] | None:
    if recipe is None:
        if analysis_intent is not None or required_reducer is not None:
            raise ValueError("analysis_intent and required_reducer require an analysis recipe")
        return None
    if not isinstance(recipe, AnalysisRecipe):
        raise TypeError("analysis_recipe must be an AnalysisRecipe")
    if analysis_intent not in {None, "exploratory", "confirmatory"}:
        raise ValueError("analysis_intent must be exploratory or confirmatory")
    if recipe.release_status == "validated_reported":
        try:
            current_recipe = resolve_analysis_recipe(
                recipe.recipe_id,
                recipe.recipe_version,
            )
        except (KeyError, OSError, ValueError) as exc:
            return (
                "incompatible_recipe",
                f"validated reported recipe evidence is unavailable: {exc}",
            )
        if current_recipe.recipe_fingerprint != recipe.recipe_fingerprint:
            return (
                "incompatible_recipe",
                "validated reported recipe identity does not match the registered evidence",
            )
    if recipe.measurement_profile_fingerprint != measurement_profile_fingerprint:
        return (
            "incompatible_recipe",
            "analysis recipe measurement profile does not match producer evidence",
        )
    matches = tuple(
        binding for binding in recipe.endpoint_bindings if binding.endpoint_request == request
    )
    if not matches:
        return (
            "not_requested",
            "analysis recipe does not request this endpoint capability",
        )
    if len(matches) != 1:
        raise AvailabilityIntegrityError(
            "analysis recipe contains duplicate endpoint capability bindings"
        )
    binding = matches[0]
    if (
        binding.measurement_producer_id,
        binding.measurement_producer_version,
    ) != (producer_id, producer_version):
        return (
            "incompatible_recipe",
            "measurement producer identity does not match the analysis recipe",
        )
    if analysis_intent == "confirmatory" and recipe.release_status == "workflow_check_only":
        return (
            "incompatible_recipe",
            "workflow-check recipe cannot authorize confirmatory analysis",
        )
    if required_reducer is not None:
        if len(required_reducer) != 2 or not all(
            isinstance(value, str) and value.strip() for value in required_reducer
        ):
            raise ValueError("required_reducer must contain nonblank id and version")
        if (binding.reducer_id, binding.reducer_version) != required_reducer:
            return (
                "incompatible_recipe",
                "analysis recipe reducer does not match the requested reducer",
            )
    return None


def _property_summary(
    sample: MeasurementRunSample,
    declaration: AnalysisEndpointDeclaration,
    variant: str,
) -> MeasurementPropertySummary:
    matches = tuple(
        summary
        for summary in sample.property_summaries
        if summary.key == (declaration.producer_property_id, variant)
    )
    if not matches:
        raise EndpointNotProducedError(
            f"measurement run for sample {sample.sample_id!r} produced no "
            f"{declaration.producer_property_id!r}"
        )
    if len(matches) != 1:
        raise AvailabilityIntegrityError(
            "producer evidence must contain exactly one matching property summary"
        )
    return matches[0]


def _source_artifact(
    sample: MeasurementRunSample,
    role: str,
) -> MeasurementArtifactSummary:
    matches = tuple(artifact for artifact in sample.artifacts if artifact.table_role == role)
    if len(matches) != 1:
        raise AvailabilityIntegrityError(
            "producer evidence must contain exactly one matching source artifact"
        )
    return matches[0]


def _reason_detail(summary: MeasurementPropertySummary) -> str:
    rendered = ", ".join(f"{reason}={count}" for reason, count in summary.reason_counts.items())
    return f"producer reported unavailable observations: {rendered}"


def _scientific_cohort_payload(manifest: CohortManifest) -> dict[str, object]:
    payload = manifest.to_dict()
    payload.pop("measurement_profile_path", None)
    payload.pop("analysis_recipe_path", None)
    payload.pop("profile_paths", None)
    samples = []
    for sample in payload["samples"]:  # type: ignore[assignment]
        scientific_sample = dict(sample)
        scientific_sample.pop("package_dir", None)
        scientific_sample.pop("measurement_run_manifest_path", None)
        samples.append(scientific_sample)
    payload["samples"] = samples
    return payload


def _cohort_locator_metadata(
    manifest: CohortManifest,
    entries: tuple[EndpointAvailability, ...],
) -> dict[str, object]:
    artifact_paths_by_sample: dict[str, list[str]] = {}
    for entry in entries:
        artifact_paths_by_sample.setdefault(entry.sample_id, []).append(
            entry.source_artifact_relative_path
        )
    return {
        "measurement_profile_path": (
            None
            if manifest.measurement_profile_path is None
            else str(manifest.measurement_profile_path)
        ),
        "analysis_recipe_path": (
            None if manifest.analysis_recipe_path is None else str(manifest.analysis_recipe_path)
        ),
        "profile_paths": (
            None
            if manifest.profile_paths is None
            else {key: str(value) for key, value in manifest.profile_paths.items()}
        ),
        "samples": {
            row.sample_id: {
                "package_dir": None if row.package_dir is None else str(row.package_dir),
                "measurement_run_manifest_path": str(row.measurement_run_manifest_path),
                "source_artifact_relative_paths": sorted(
                    artifact_paths_by_sample.get(row.sample_id, [])
                ),
            }
            for row in manifest.samples
        },
    }


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a string-keyed mapping")
    return value


def _sequence(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a sequence")
    return tuple(value)


def _strings(value: object, name: str) -> tuple[str, ...]:
    sequence = _sequence(value, name)
    if any(not isinstance(item, str) for item in sequence):
        raise TypeError(f"{name} must contain strings")
    return sequence  # type: ignore[return-value]


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "AvailabilityIntegrityError",
    "AvailabilityReasonCode",
    "AvailabilitySnapshot",
    "AvailabilityStatus",
    "EndpointAvailability",
    "EndpointUnavailableEverywhereError",
    "VerifiedTableMetadata",
    "derive_endpoint_availability",
    "parse_measurement_csv",
    "unavailable_everywhere_text",
]
