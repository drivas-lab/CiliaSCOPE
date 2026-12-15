"""Load cohort manifests and per-sample measurement CSVs for analysis.

A cohort manifest names, per sample, the measurement run that produced it and
optionally its sample package. :class:`CohortLoader` first verifies every
sample's producer evidence against the final tables on disk
(:meth:`CohortLoader.inspect_availability`), then loads only the table one
verified endpoint request needs, each row joined with its sample's manifest
metadata (:meth:`CohortLoader.load_verified`). A reread must match the
verified bytes. Within an analysis pass both steps share one read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from ciliascope.analysis.availability import (
    AvailabilityIntegrityError,
    AvailabilitySnapshot,
    EndpointNotProducedError,
    VerifiedTableMetadata,
    derive_endpoint_availability,
    parse_measurement_csv,
)
from ciliascope.analysis.inference_units import OBJECT_TABLE_ROLES, OBJECT_UNITS
from ciliascope.analysis.study_design import (
    StudyDesignRequest,
    study_design_request_from_manifest,
)
from ciliascope.io.yaml_files import read_yaml_bytes
from ciliascope.contracts.analysis_endpoints import (
    EndpointCapabilityRequest,
    EndpointEvidenceRequirement,
    get_analysis_endpoint_declaration,
)
from ciliascope.contracts.analysis_families import AnalysisIntent
from ciliascope.contracts.cohort_manifest import CohortManifest, CohortManifestRow
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
)
from ciliascope.contracts.measurement_run import (
    MeasurementRunManifest,
    MeasurementRunSample,
    TableVersionNotRead,
)
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.io.package.reader import load_sample_package

_PER_FIELD_SUMMARY_FILENAME = "per_field_summary.csv"
_PER_FIELD_IDENTITY_COLUMNS = (
    "sample_id",
    "per_field_summary_contract_version",
)
_PER_FIELD_COUNT_COLUMNS = (
    "total_nuclei_edge_included",
    "ciliated_nucleus_count_edge_included",
    "total_nuclei_edge_excluded",
    "ciliated_nucleus_count_edge_excluded",
)
# Per-field columns holding a measured length rather than a tally. The kind
# travels with the column name because the reader cannot infer it from the
# value: reading a distance with the count parser refuses every non-integral
# micrometre, and reading a tally with the distance parser would accept a
# fractional nucleus.
_PER_FIELD_MICROMETRE_COLUMNS = frozenset(
    {
        "edge_corrected_mean_nearest_neighbour_nucleus_distance_um",
        "edge_corrected_neighbour_distance_restricted_to_um",
        "mean_nearest_neighbour_nucleus_distance_um",
    }
)
# The one pair among the per-field columns where a value must not exceed
# another. Named rather than inferred from how many columns a variant happens
# to require, so a second per-field endpoint requiring two columns of its own
# is not silently read as a ciliation numerator and denominator.
_CILIATION_COUNT_PAIRS = (
    ("ciliated_nucleus_count_edge_included", "total_nuclei_edge_included"),
    ("ciliated_nucleus_count_edge_excluded", "total_nuclei_edge_excluded"),
)
# The contract-version column each source table role carries and the one
# version of it this build writes and reads.
_SOURCE_CONTRACT_COLUMNS: dict[str, tuple[str, str]] = {
    "per_cilium": (
        "per_cilium_measurement_contract_version",
        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    ),
    "per_field_summary": (
        "per_field_summary_contract_version",
        PER_FIELD_SUMMARY_CONTRACT_VERSION,
    ),
    "per_nucleus": (
        "nucleus_measurement_contract_version",
        NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    ),
}
# The object identity column each row-per-object table is keyed on. A row
# whose identifier is blank cannot be traced back to the object it measured,
# which is what an exclusion record has to name. ``per_field_summary`` is
# absent because it holds counts over nuclei rather than one row per object.
_ROW_IDENTITY_COLUMN_BY_ROLE = {
    unit.object_table.source_table_role: unit.object_table.id_column for unit in OBJECT_UNITS
}


@dataclass(frozen=True)
class LoadedCohortSample:
    """One sample with the table and digests needed by this endpoint. Object rows are
    unjoined. Field counts use the cohort sample ID. Retain the producer’s provenance
    tier even without a package.
    """

    manifest_row: CohortManifestRow
    sample_package: SamplePackage | None
    per_cilium_csv: Path | None
    per_cilium_csv_sha256: str | None
    per_field_summary_csv_sha256: str | None
    measurement_profile_fingerprint: str
    per_cilium_rows: tuple[dict[str, str], ...]
    count_edge_touching_nuclei: bool
    per_field_record: dict[str, object] | None
    per_nucleus_csv: Path | None = None
    per_nucleus_csv_sha256: str | None = None
    per_nucleus_rows: tuple[dict[str, str], ...] = ()
    provenance_tier: str | None = None


@dataclass(frozen=True)
class Cohort:
    """Usable samples in manifest order for one endpoint. The snapshot retains all
    verdicts, including exclusions. Only object rows carry joined manifest metadata.
    """

    manifest: CohortManifest
    study_design: StudyDesignRequest
    samples: tuple[LoadedCohortSample, ...]
    object_rows: Mapping[str, tuple[dict[str, str], ...]]
    per_field_rows: tuple[dict[str, object], ...]
    default_count_edge_touching_nuclei: bool
    request: EndpointCapabilityRequest
    availability_snapshot: AvailabilitySnapshot
    scientific_source_fingerprint: str
    cache_key: tuple[str, str, str]

    def __post_init__(self) -> None:
        if set(self.object_rows) != set(OBJECT_TABLE_ROLES):
            raise ValueError(
                "a cohort states every declared object table, empty where the "
                f"endpoint did not load one; expected {OBJECT_TABLE_ROLES} and "
                f"got {tuple(sorted(self.object_rows))}"
            )

    def rows_for_table_role(self, source_table_role: str) -> tuple[dict[str, str], ...]:
        """The loaded rows of one object table.

        Parameters
        ----------
        source_table_role : str
            An object table role (``per_cilium``, ``per_nucleus``).

        Returns
        -------
        tuple[dict[str, str], ...]
            The joined rows; empty when the endpoint did not load the table.

        Raises
        ------
        ValueError
            If the role backs no object table, so asking for the rows of a
            per-field summary fails rather than returning an empty tuple that
            reads as a sample with nothing in it.
        """

        try:
            return self.object_rows[source_table_role]
        except KeyError:
            raise ValueError(
                f"{source_table_role!r} backs no object table; "
                f"object tables are {OBJECT_TABLE_ROLES}"
            ) from None

    @property
    def per_cilium_rows(self) -> tuple[dict[str, str], ...]:
        """The loaded cilium rows, for code that is about cilia specifically.

        Level-driven code reads ``rows_for_table_role`` instead, so that it
        keeps working for an object type this property does not name.
        """

        return self.rows_for_table_role("per_cilium")

    @property
    def per_nucleus_rows(self) -> tuple[dict[str, str], ...]:
        """The loaded nucleus rows, for code that is about nuclei specifically."""

        return self.rows_for_table_role("per_nucleus")

    @property
    def sample_count(self) -> int:
        return len(self.samples)


def _normalize_reducer_requirements(
    requests: tuple[EndpointCapabilityRequest, ...],
    required_reducers: Mapping[EndpointCapabilityRequest, tuple[str, str]] | None,
) -> dict[EndpointCapabilityRequest, tuple[str, str]]:
    if required_reducers is None:
        return {}
    if not isinstance(required_reducers, Mapping):
        raise TypeError("required_reducers must be a mapping")
    normalized = dict(required_reducers)
    unknown_requests = tuple(request for request in normalized if request not in requests)
    if unknown_requests:
        raise ValueError("required_reducers contains a request that is not being inspected")
    return normalized


@dataclass(frozen=True)
class _ProducerManifest:
    """One producer manifest and the fingerprint every sample row shares."""

    manifest: MeasurementRunManifest
    scientific_fingerprint: str


@dataclass(frozen=True)
class _TableDocument:
    """One final CSV as read from disk: its digest, header, and rows."""

    sha256: str
    header: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


class CohortLoader:
    """Inspect producer evidence and load only one verified capability.

    A loader caches parsed run manifests by content digest and loaded
    cohorts by fingerprint, and holds the state of at most one
    :meth:`analysis_pass` at a time, so one loader serves one analysis on one
    thread at a time.
    """

    def __init__(self) -> None:
        self._cohort_cache: dict[tuple[str, str, str], Cohort] = {}
        self._producer_manifests: dict[tuple[Path, str], _ProducerManifest] = {}
        # Per-pass reads; ``None`` outside an analysis pass.
        self._pass_manifests: dict[Path, _ProducerManifest] | None = None
        self._pass_documents: dict[Path, _TableDocument] | None = None
        self._pass_check: Callable[[], None] | None = None

    @contextmanager
    def analysis_pass(
        self, *, check_cancelled: Callable[[], None] | None = None
    ) -> Iterator[None]:
        """Let one analysis read each file once, however many requests it makes.

        Parameters
        ----------
        check_cancelled : Callable[[], None] or None
            Called before each file the pass reads from disk; an exception it
            raises leaves the pass.

        Yields
        ------
        None

        Notes
        -----
        Outside this block each request reads and hashes its manifests and
        tables afresh, so a rewrite between two loads is always seen. Inside
        it, the bytes a file had when the pass first read it stand for the
        whole pass: each manifest and table is read, hashed and parsed once,
        and verification and load share that read. A pass entered inside a
        pass is the same pass; the next pass starts empty.
        """

        if self._pass_manifests is not None:
            yield
            return
        self._pass_manifests = {}
        self._pass_documents = {}
        self._pass_check = check_cancelled
        try:
            yield
        finally:
            self._pass_manifests = None
            self._pass_documents = None
            self._pass_check = None

    def _before_read(self) -> None:
        if self._pass_check is not None:
            self._pass_check()

    def _producer_manifest(self, path: str | Path) -> _ProducerManifest:
        """Return one producer manifest, parsed and fingerprinted once per content.

        A folder measurement writes a single ``measurement_run.yaml`` naming
        every image in the folder, so every sample row of a cohort built from
        that folder points at the same file; re-parsing and re-fingerprinting
        it per row and per endpoint costs minutes of YAML scanning. Outside an
        analysis pass the file is still read and hashed on every call and the
        parsed manifest is keyed by that digest, so a rewrite is always parsed
        afresh even when it keeps the old size and timestamp. Within a pass the
        first read stands.
        """

        # Within a pass the path is looked up as written before it is
        # resolved: resolving is a filesystem call per lookup, and a cohort
        # of forty images asks for the same manifest forty times.
        if self._pass_manifests is not None:
            record = self._pass_manifests.get(Path(path))
            if record is not None:
                return record
        resolved = Path(path).resolve()
        if self._pass_manifests is not None:
            record = self._pass_manifests.get(resolved)
            if record is not None:
                self._pass_manifests[Path(path)] = record
                return record
        self._before_read()
        payload = resolved.read_bytes()
        key = (resolved, hashlib.sha256(payload).hexdigest())
        record = self._producer_manifests.get(key)
        if record is None:
            try:
                manifest = MeasurementRunManifest.from_dict(
                    read_yaml_bytes(payload, source=resolved)
                )
            except TableVersionNotRead as refusal:
                raise refusal.naming(str(resolved.parent / refusal.subject)) from refusal
            record = _ProducerManifest(manifest, manifest.scientific_fingerprint())
            self._producer_manifests[key] = record
        if self._pass_manifests is not None:
            self._pass_manifests[resolved] = record
            self._pass_manifests[Path(path)] = record
        return record

    def _table_document(
        self, path: Path, *, expected_sha256: str | None = None
    ) -> _TableDocument:
        """Read, hash and parse one final CSV; within a pass, once per file.

        With ``expected_sha256`` the bytes are checked against the verified
        digest before they are read as CSV, so a table rewritten after
        verification is reported as changed whatever the rewrite left behind.
        """

        document = None
        if self._pass_documents is not None:
            document = self._pass_documents.get(path)
        resolved = path.resolve(strict=False)
        if document is None and self._pass_documents is not None:
            document = self._pass_documents.get(resolved)
            if document is not None:
                self._pass_documents[path] = document
        if document is not None:
            if expected_sha256 is not None:
                _check_digest(path, expected_sha256, document.sha256)
            return document
        if not resolved.is_file():
            if expected_sha256 is not None:
                raise AvailabilityIntegrityError(
                    f"measurement artifact changed after verification: {path}; "
                    f"expected hash {expected_sha256}, but the file is gone"
                )
        # A missing table is reported like a missing property summary
            # (see EndpointNotProducedError).
            raise EndpointNotProducedError(f"measurement artifact does not exist: {path}")
        self._before_read()
        payload = resolved.read_bytes()
        sha256 = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None:
            _check_digest(path, expected_sha256, sha256)
        header, rows = parse_measurement_csv(payload, path)
        document = _TableDocument(sha256, header, rows)
        if self._pass_documents is not None:
            self._pass_documents[resolved] = document
            self._pass_documents[path] = document
        return document

    def table_rows(self, path: str | Path) -> tuple[dict[str, str], ...]:
        """The rows of one measurement table, read once per pass.

        Parameters
        ----------
        path : str or Path
            A measurement CSV.

        Returns
        -------
        tuple[dict[str, str], ...]
            Its rows, unverified: for a table the pass has not verified (a
            profile table read beside a verified per-cilium table) this is a
            plain read. Within a pass it is still the one read of that file,
            and ``check_cancelled`` is still called first.

        Raises
        ------
        EndpointNotProducedError
            If the file does not exist.
        AvailabilityIntegrityError
            If it is not UTF-8 CSV with a header.
        """

        return self._table_document(Path(path)).rows

    def _verified_document(self, path: Path, expected_sha256: str) -> _TableDocument:
        """The table as read, refused if its bytes no longer match the verified digest."""

        return self._table_document(path, expected_sha256=expected_sha256)

    def inspect_availability(
        self,
        manifest: CohortManifest,
        requests: tuple[EndpointCapabilityRequest, ...],
        *,
        required_reducers: Mapping[
            EndpointCapabilityRequest,
            tuple[str, str],
        ]
        | None = None,
    ) -> AvailabilitySnapshot:
        """Verify endpoint availability per sample, sharing table reads across requests
        and checking contract versions on every row. Package-free evidence requires a
        recorded annotator or mask model. Distinguish an unproduced endpoint from
        inconsistent evidence.
        """

        reducer_requirements = _normalize_reducer_requirements(
            requests,
            required_reducers,
        )

        entries = []
        for row in manifest.samples:
            producer_path = Path(row.measurement_run_manifest_path)
            producer_record = self._producer_manifest(producer_path)
            producer_manifest = producer_record.manifest
            _validate_manifest_profile(manifest, row, producer_manifest)
            producer_sample = _producer_sample(producer_manifest, row.producer_sample_id)
            if row.package_dir is None:
                if not _producer_record_present(producer_sample):
                    raise ValueError(
                        f"sample {row.producer_sample_id!r} is package-free and has no producer "
                        "on record (annotator or cilium_mask_model); it is not "
                        "cohort-eligible"
                    )
            else:
                package = load_sample_package(Path(row.package_dir))
                _validate_package_identity(package, producer_sample, row)
            # Every per-cilium endpoint reads the same per_cilium.csv; one
            # verification per path and contract serves them all.
            verified_tables: dict[tuple[Path, str, str], VerifiedTableMetadata] = {}
            for request in requests:
                declaration = get_analysis_endpoint_declaration(request.endpoint_id)
                artifact = _producer_artifact(producer_sample, declaration.source_table_role)
                table_path = producer_path.parent / artifact.relative_path
                contract_column, contract_version = _SOURCE_CONTRACT_COLUMNS[
                    declaration.source_table_role
                ]
                table_key = (table_path, contract_column, contract_version)
                verified_table = verified_tables.get(table_key)
                if verified_table is None:
                    document = self._table_document(table_path)
                    verified_table = VerifiedTableMetadata.from_document(
                        table_path,
                        relative_to=producer_path.parent,
                        sha256=document.sha256,
                        header=document.header,
                        rows=document.rows,
                        required_constant_columns={contract_column: contract_version},
                    )
                    verified_tables[table_key] = verified_table
                entries.append(
                    derive_endpoint_availability(
                        producer_sample=producer_sample,
                        sample_id=row.sample_id,
                        request=request,
                        declaration=declaration,
                        measurement_profile_fingerprint=(
                            producer_manifest.measurement_profile_fingerprint
                        ),
                        producer_manifest_fingerprint=producer_record.scientific_fingerprint,
                        verified_table=verified_table,
                        verified_evidence=_verified_evidence(
                            producer_sample,
                            declaration,
                            request,
                        ),
                        analysis_recipe=manifest.analysis_recipe,
                        analysis_intent=_analysis_intent_for_request(
                            manifest,
                            request,
                        ),
                        required_reducer=reducer_requirements.get(request),
                    )
                )
        return AvailabilitySnapshot.from_verified_entries(
            manifest,
            requests,
            tuple(entries),
        )

    def load_verified(
        self,
        manifest: CohortManifest,
        request: EndpointCapabilityRequest,
        *,
        required_reducer: tuple[str, str] | None = None,
    ) -> Cohort:
        """Load verified table data for one endpoint. Keep exclusions in the
        availability snapshot. Refuse a changed table or an endpoint unavailable in
        every sample.
        """

        if required_reducer is None:
            snapshot = self.inspect_availability(manifest, (request,))
        else:
            snapshot = self.inspect_availability(
                manifest,
                (request,),
                required_reducers={request: required_reducer},
            )
        left_out = {entry.sample_id for entry in snapshot.require_runnable(request)}
        cache_key = (
            manifest.fingerprint(),
            request.fingerprint(),
            snapshot.fingerprint(),
        )
        cached = self._cohort_cache.get(cache_key)
        if cached is not None:
            return cached
        loaded_samples = tuple(
            self._load_verified_sample(manifest, row, request, snapshot)
            for row in manifest.samples
            if row.sample_id not in left_out
        )
        joined_rows = tuple(
            joined
            for sample in loaded_samples
            for joined in join_manifest_metadata(
                sample.manifest_row,
                sample.per_cilium_rows,
            )
        )
        per_field_rows = tuple(
            _join_per_field_metadata(sample.manifest_row, sample.per_field_record)
            for sample in loaded_samples
            if sample.per_field_record is not None
        )
        cohort = Cohort(
            manifest=manifest,
            study_design=study_design_request_from_manifest(manifest),
            samples=loaded_samples,
            object_rows={
                "per_cilium": joined_rows,
                "per_nucleus": tuple(
                    joined
                    for sample in loaded_samples
                    for joined in join_manifest_metadata(
                        sample.manifest_row,
                        sample.per_nucleus_rows,
                    )
                ),
            },
            per_field_rows=per_field_rows,
            default_count_edge_touching_nuclei=_resolve_default_edge_toggle(
                loaded_samples, request=request
            ),
            request=request,
            availability_snapshot=snapshot,
            scientific_source_fingerprint=snapshot.scientific_source_fingerprint,
            cache_key=cache_key,
        )
        self._cohort_cache[cache_key] = cohort
        return cohort

    def _load_verified_sample(
        self,
        manifest: CohortManifest,
        row: CohortManifestRow,
        request: EndpointCapabilityRequest,
        snapshot: AvailabilitySnapshot,
    ) -> LoadedCohortSample:
        package = None if row.package_dir is None else load_sample_package(Path(row.package_dir))
        producer_tier = self._producer_manifest(
            row.measurement_run_manifest_path
        ).manifest.provenance_tier
        entry = next(
            entry for entry in snapshot.entries_for(request) if entry.sample_id == row.sample_id
        )
        producer_root = Path(row.measurement_run_manifest_path).parent
        source_path = producer_root / entry.source_artifact_relative_path
        profile_fingerprint = entry.measurement_profile_fingerprint or ""
        declaration = get_analysis_endpoint_declaration(request.endpoint_id)
        # Which table to open follows the endpoint's declared source role, not
        # the endpoint's name: every per-cilium scalar reads per_cilium.csv the
        # same way, and only a per-field rate reads the summary table.
        if declaration.source_table_role == "per_cilium":
            rows = _read_verified_csv_rows(
                source_path,
                row.producer_sample_id,
                document=self._verified_document(source_path, entry.source_artifact_sha256),
                required_columns=declaration.required_columns_for(request),
                table_role="per_cilium",
            )
            return LoadedCohortSample(
                manifest_row=row,
                sample_package=package,
                per_cilium_csv=source_path,
                per_cilium_csv_sha256=entry.source_artifact_sha256,
                per_field_summary_csv_sha256=None,
                measurement_profile_fingerprint=profile_fingerprint,
                per_cilium_rows=rows,
                count_edge_touching_nuclei=True,
                per_field_record=None,
                provenance_tier=producer_tier,
            )
        if declaration.source_table_role == "per_nucleus":
            rows = _read_verified_csv_rows(
                source_path,
                row.producer_sample_id,
                document=self._verified_document(source_path, entry.source_artifact_sha256),
                required_columns=declaration.required_columns_for(request),
                table_role="per_nucleus",
            )
            return LoadedCohortSample(
                manifest_row=row,
                sample_package=package,
                per_cilium_csv=None,
                per_cilium_csv_sha256=None,
                per_field_summary_csv_sha256=None,
                measurement_profile_fingerprint=profile_fingerprint,
                per_cilium_rows=(),
                # These endpoints declare only the edge-excluded variant, so
                # reaching this branch already means edge-touching nuclei are
                # out. Recording it keeps the loaded sample's own statement of
                # the policy true rather than carrying the measurement default.
                count_edge_touching_nuclei=False,
                per_field_record=None,
                per_nucleus_csv=source_path,
                per_nucleus_csv_sha256=entry.source_artifact_sha256,
                per_nucleus_rows=rows,
                provenance_tier=producer_tier,
            )
        field_record = (
            None
            if not source_path.exists()
            else _read_per_field_summary(
                source_path,
                row.producer_sample_id,
                document=self._verified_document(source_path, entry.source_artifact_sha256),
                required_columns=declaration.required_columns_for(request),
            )
        )
        if field_record is not None:
            # The table names the image as its run measured it; the cohort
            # names it by the row's own identity, as the object rows are.
            field_record["sample_id"] = row.sample_id
        return LoadedCohortSample(
            manifest_row=row,
            sample_package=package,
            per_cilium_csv=None,
            per_cilium_csv_sha256=None,
            per_field_summary_csv_sha256=entry.source_artifact_sha256,
            measurement_profile_fingerprint=profile_fingerprint,
            per_cilium_rows=(),
            # An endpoint that takes no edge policy did not filter on edge
            # contact, so every nucleus in the field is behind its value --
            # which is the same statement the include policy makes. Reading a
            # missing policy as "excluded" would record a restriction the
            # estimate never applied.
            count_edge_touching_nuclei=(
                request.ciliation_edge_policy != "exclude_edge_touching_nuclei"
            ),
            per_field_record=field_record,
            provenance_tier=producer_tier,
        )


def _analysis_intent_for_request(
    manifest: CohortManifest,
    request: EndpointCapabilityRequest,
) -> AnalysisIntent | None:
    recipe = manifest.analysis_recipe
    if recipe is None:
        return None
    bindings = tuple(
        binding for binding in recipe.endpoint_bindings if binding.endpoint_request == request
    )
    if not bindings:
        return None
    if len(bindings) != 1:
        raise AvailabilityIntegrityError(
            "analysis recipe contains duplicate endpoint capability bindings"
        )
    property_id = bindings[0].property_id
    intents = {
        family.analysis_intent
        for family in manifest.analyses_by_family.values()
        if property_id in family.properties
    }
    if len(intents) > 1:
        raise AvailabilityIntegrityError(
            f"analysis property {property_id!r} has conflicting analysis intents"
        )
    return next(iter(intents), None)


def _producer_record_present(producer_sample: MeasurementRunSample) -> bool:
    """Whether the run names an annotator or a cilium mask model for the sample."""

    return (
        producer_sample.annotator is not None
        or producer_sample.cilium_mask_model is not None
    )


def _producer_sample(
    manifest: MeasurementRunManifest,
    sample_id: str,
) -> MeasurementRunSample:
    matches = tuple(sample for sample in manifest.samples if sample.sample_id == sample_id)
    if len(matches) != 1:
        raise AvailabilityIntegrityError(
            f"measurement run must contain exactly one sample {sample_id!r}"
        )
    return matches[0]


def _validate_manifest_profile(
    cohort: CohortManifest,
    row: CohortManifestRow,
    producer: MeasurementRunManifest,
) -> None:
    fingerprint = producer.measurement_profile_fingerprint
    if cohort.mixed_measurement_profile:
        partition = cohort.profile_partition or {}
        declared_samples = partition.get(fingerprint or "", ())
        if row.sample_id not in declared_samples:
            raise AvailabilityIntegrityError(
                "profile_partition does not match producer measurement profile evidence"
            )
        return
    if fingerprint != cohort.measurement_profile_fingerprint:
        raise AvailabilityIntegrityError(
            "producer measurement_profile_fingerprint does not match cohort manifest"
        )


def _producer_artifact(
    sample: MeasurementRunSample,
    table_role: str,
):
    matches = tuple(artifact for artifact in sample.artifacts if artifact.table_role == table_role)
    if len(matches) != 1:
        raise AvailabilityIntegrityError(
            f"sample {sample.sample_id!r} must contain exactly one {table_role!r} artifact"
        )
    return matches[0]


def _validate_package_identity(
    package: SamplePackage,
    producer_sample: MeasurementRunSample,
    row: CohortManifestRow,
) -> None:
    if package.sample_id != row.producer_sample_id:
        raise AvailabilityIntegrityError(
            f"sample package has sample_id {package.sample_id!r}, "
            f"expected {row.producer_sample_id!r}"
        )
    observed = {
        "sample package": package.fingerprint(),
        "sample payload": package.payload_fingerprint,
        "image": package.image_sha256,
        "mask": package.mask_sha256,
    }
    expected = {
        "sample package": producer_sample.sample_package_fingerprint,
        "sample payload": producer_sample.sample_payload_fingerprint,
        "image": producer_sample.image_sha256,
        "mask": producer_sample.mask_sha256,
    }
    for label, value in observed.items():
        if value != expected[label]:
            raise AvailabilityIntegrityError(
                f"{label} identity for sample {row.producer_sample_id!r} does not match "
                "producer evidence"
            )


def _verified_evidence(
    sample: MeasurementRunSample,
    declaration,
    request: EndpointCapabilityRequest,
) -> frozenset[EndpointEvidenceRequirement]:
    variant = declaration.capability_variant_for(request)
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
    summary = matches[0]
    evidence = set(declaration.required_evidence)
    absent_by_reason = {
        "missing_calibration": "calibration",
        "missing_provenance": "source_provenance",
        "unresolved_parent_link_provenance": "parent_link_provenance",
        "missing_denominator": "nucleus_denominator",
    }
    for reason in summary.reason_counts:
        missing = absent_by_reason.get(reason)
        if missing is not None:
            evidence.discard(missing)
    return frozenset(evidence)


def _read_verified_csv_rows(
    path: Path,
    sample_id: str,
    *,
    document: _TableDocument,
    required_columns: tuple[str, ...] = (),
    table_role: str = "per_cilium",
) -> tuple[dict[str, str], ...]:
    """Read one verified row-per-object table under its own contract.

    Which contract column is checked follows the table's role rather than
    the reader: a per-nucleus table states its version in
    ``nucleus_measurement_contract_version`` and carries no per-cilium
    column at all, so requiring the per-cilium one would refuse every valid
    per-nucleus table.
    """

    header, rows = document.header, document.rows
    contract_column, contract_version = _SOURCE_CONTRACT_COLUMNS[table_role]
    required = ("sample_id", contract_column, *required_columns)
    missing = tuple(column for column in required if column not in header)
    if missing:
        raise AvailabilityIntegrityError(f"{path} missing required column(s): {', '.join(missing)}")
    observed_ids = {row.get("sample_id", "") for row in rows}
    if rows and observed_ids != {sample_id}:
        raise AvailabilityIntegrityError(
            f"{path} rows do not identify exactly sample {sample_id!r}"
        )
    observed_versions = {row.get(contract_column, "") for row in rows}
    if rows and observed_versions != {contract_version}:
        raise AvailabilityIntegrityError(
            f"{path} has incompatible {table_role} contract version(s) {sorted(observed_versions)}"
        )
    return rows


def _check_digest(path: Path, expected_sha256: str, observed_sha256: str) -> None:
    if observed_sha256 != expected_sha256:
        raise AvailabilityIntegrityError(
            f"measurement artifact changed after verification: {path}; "
            f"expected hash {expected_sha256}, got {observed_sha256}"
        )


def join_manifest_metadata(
    row: CohortManifestRow,
    per_cilium_rows: tuple[dict[str, str], ...],
) -> tuple[dict[str, str], ...]:
    """Attach one sample's manifest provenance to each of its measured rows.

    Parameters
    ----------
    row : CohortManifestRow
        The sample's manifest row.
    per_cilium_rows : tuple[dict[str, str], ...]
        The sample's measured rows, of any object table.

    Returns
    -------
    tuple[dict[str, str], ...]
        Each row with every manifest field except ``package_dir`` added as
        text (``None`` as ``""``); a manifest field overrides a measured
        column of the same name.

    Notes
    -----
    Public so that code reading these tables without a verified cohort
    describes an object the same way the loader does: two spellings of
    "which condition and replicate does this row belong to" are two chances
    for them to disagree.
    """

    metadata = {
        key: "" if value is None else str(value)
        for key, value in row.to_dict().items()
        if key != "package_dir"
    }
    return tuple({**measurement_row, **metadata} for measurement_row in per_cilium_rows)


def _read_per_field_summary(
    path: Path,
    sample_id: str,
    *,
    document: _TableDocument,
    required_columns: tuple[str, ...] = _PER_FIELD_COUNT_COLUMNS,
) -> dict[str, object]:
    """Read the per-field columns one endpoint requires from a verified table.

    The caller skips an absent file (a length-only cohort has no need of it)
    and passes the table it verified. The table is validated strictly: the
    contract version must match, the sample id must agree, and there must be
    exactly one field row. Each required column is parsed according to what
    it holds -- a count as a non-negative integer, a distance as a
    non-negative float -- with a blank cell read as ``None`` (an undefined
    value), never as ``0``.
    """
    header, verified_rows = document.header, document.rows
    required_header = (*_PER_FIELD_IDENTITY_COLUMNS, *required_columns)
    missing = [column for column in required_header if column not in header]
    if missing:
        raise AvailabilityIntegrityError(f"{path} missing required column(s): {', '.join(missing)}")
    rows = list(verified_rows)
    if len(rows) != 1:
        raise ValueError(f"{path} must contain exactly one per-field summary row")
    row = rows[0]
    contract_version = row["per_field_summary_contract_version"]
    if contract_version != PER_FIELD_SUMMARY_CONTRACT_VERSION:
        raise AvailabilityIntegrityError(
            f"{path} has per_field_summary_contract_version={contract_version!r}; "
            f"expected {PER_FIELD_SUMMARY_CONTRACT_VERSION!r}"
        )
    if row["sample_id"] != sample_id:
        raise ValueError(f"{path} has sample_id {row['sample_id']!r}, expected {sample_id!r}")
    record: dict[str, object] = {"sample_id": sample_id}
    for column in required_columns:
        if column in _PER_FIELD_MICROMETRE_COLUMNS:
            record[column] = _parse_optional_micrometres(row[column], column, path)
        else:
            record[column] = _parse_optional_count(row[column], column, path)
    for numerator_column, denominator_column in _CILIATION_COUNT_PAIRS:
        numerator = record.get(numerator_column)
        denominator = record.get(denominator_column)
        if isinstance(numerator, int) and isinstance(denominator, int) and numerator > denominator:
            raise AvailabilityIntegrityError(
                f"{path} ciliated nucleus count {numerator} exceeds total nuclei "
                f"count {denominator}"
            )
    return record


def _parse_optional_count(value: str, column: str, path: Path) -> int | None:
    text = value.strip()
    if text == "":
        return None
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(
            f"{path} column {column} must be a non-negative integer or blank, got {value!r}"
        ) from exc
    if parsed < 0:
        raise ValueError(f"{path} column {column} must be non-negative, got {parsed}")
    return parsed


def _parse_optional_micrometres(value: str, column: str, path: Path) -> float | None:
    """Read one per-field length, refusing anything that is not a real distance.

    A blank cell is an undefined value rather than zero -- a field whose
    estimate is not identified has no distance, and reading that as zero would
    put it at the bottom of every comparison instead of out of it. A negative
    or non-finite value is a measurement that cannot be true of a length, so it
    is refused rather than carried forward.
    """

    text = value.strip()
    if text == "":
        return None
    try:
        parsed = float(text)
    except ValueError as exc:
        raise ValueError(
            f"{path} column {column} must be a non-negative number or blank, got {value!r}"
        ) from exc
    if not isfinite(parsed):
        raise ValueError(f"{path} column {column} must be finite, got {parsed!r}")
    if parsed < 0:
        raise ValueError(f"{path} column {column} must be non-negative, got {parsed}")
    return parsed


def _join_per_field_metadata(
    row: CohortManifestRow,
    field_record: dict[str, object],
) -> dict[str, object]:
    metadata = {
        key: "" if value is None else str(value)
        for key, value in row.to_dict().items()
        if key != "package_dir"
    }
    # The typed count columns win on any collision, so a manifest column can
    # never shadow a count and stringify it. The categorical join fields
    # (condition, replicate, well, batch) are supplied by the metadata for the
    # keys the field record does not carry.
    return {**metadata, **field_record}


def _resolve_default_edge_toggle(
    samples: tuple[LoadedCohortSample, ...],
    *,
    request: EndpointCapabilityRequest | None = None,
) -> bool:
    """The cohort's default edge policy: whether edge-touching nuclei count.

    For ``percent_ciliated`` it is the request's ``ciliation_edge_policy``.
    Otherwise it is the samples' ``count_edge_touching_nuclei`` when they all
    agree, and the measurement default of counting edge-touching nuclei when
    they disagree or there are none. Both edge policies are always present in
    the per-field counts, so this is a default position only.
    """
    if request is not None and request.endpoint_id == "percent_ciliated":
        return request.ciliation_edge_policy == "include_edge_touching_nuclei"
    toggles = {sample.count_edge_touching_nuclei for sample in samples}
    if len(toggles) == 1:
        return next(iter(toggles))
    return True
