"""Per-row lineage stamps and ``measurement_run.yaml`` publication for measurement runs.

Captures sample, calibration, code, profile, and SHA-256 provenance without
experimental grouping metadata (which belongs in cohort manifests).
"""

from __future__ import annotations

import csv
import math
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import ciliascope
from ciliascope.contracts.analysis_endpoints import get_analysis_endpoint_declaration
from ciliascope.contracts.measurement_graph import GRAPH_CONTRACT_ID, GRAPH_CONTRACT_VERSION
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_MEASUREMENT_CONTRACT_ID,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_PROFILE_CONTRACT_ID,
    PER_CILIUM_PROFILE_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_ID,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
    MeasurementRunOutput,
    NucleusMeasurementRunOutput,
)
from ciliascope.contracts.measurement_profile import NOT_MEASURED_ESTIMATOR_ID
from ciliascope.contracts.measurement_run import (
    MeasurementArtifactSummary,
    MeasurementRunManifest,
    MeasurementRunSample,
    NucleusMeasurementIdentity,
)
from ciliascope.contracts.measurement_status import (
    MeasurementPropertySummary,
    MeasurementQuantityStatus,
)
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.signal_scalars import (
    BASE_SOURCE_COLUMN,
    SIGNAL_SCALAR_IDS,
    count_signal_scalar_outcomes,
    end_enrichment_reason_column,
    parse_signal_scalar_column,
    signal_source_columns,
)
from ciliascope.contracts.background_subtracted_scalars import (
    PER_UM_ID,
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    SUBTRACTED_TOTAL_ID,
    count_background_subtracted_outcomes,
    parse_background_subtracted_column,
    source_outcome_columns,
)
from ciliascope.contracts.within_mask_scalars import (
    count_within_mask_outcomes,
    parse_within_mask_scalar_column,
    within_mask_outcome_columns,
)
from ciliascope.hashing import sha256_of_file
from ciliascope.io.csv_tables import parse_flag_cell
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.graph_export import measurement_run_id_for
from ciliascope.measurement.output_files import (
    PER_CILIUM_CSV,
    PER_FIELD_SUMMARY_CSV,
    PER_NUCLEUS_CSV,
)
from ciliascope.measurement.registry import describe_estimator

MEASUREMENT_RUN_MANIFEST_FILENAME = "measurement_run.yaml"
FOLDER_RUN_SAMPLES_DIRNAME = "samples"
"""Where a folder run keeps the per-sample copies its manifest points at."""


def shared_run_identity_stamp(
    package: SamplePackage,
    *,
    timestamp_utc: str,
    measurement_profile_fingerprint: str | None,
    contract_version_column: str,
    contract_version: str,
) -> dict[str, object]:
    """Return the shared identity/lineage columns for one table row. Includes
    ``sample_id``, ``tool_version`` (empty when unavailable), ``timestamp_utc``,
    ``pixel_size_um`` (µm/px) and source, ``image_sha256``, ``mask_sha256``, and
    table contract version. It omits ``measurement_profile_fingerprint`` when
    ``None``.
    """

    stamp: dict[str, object] = {
        "sample_id": package.sample_id,
        "tool_version": ciliascope.provenance_version,
        "timestamp_utc": timestamp_utc,
        "pixel_size_um": float(package.pixel_size_um),
        "pixel_size_um_source": package.pixel_size_um_source,
        "image_sha256": package.image_sha256,
        "mask_sha256": package.mask_sha256,
        contract_version_column: contract_version,
    }
    # A table that is not profile-derived omits the fingerprint column
    # entirely, rather than carrying an empty cell that would imply a
    # measurement profile was involved.
    if measurement_profile_fingerprint is not None:
        stamp["measurement_profile_fingerprint"] = measurement_profile_fingerprint
    return stamp


def write_measurement_run_manifest(
    *,
    manifest_dir: Path,
    outputs: Sequence[MeasurementRunOutput | NucleusMeasurementRunOutput],
    published_output_dirs: Sequence[Path],
    provenance_tier: str = "standard",
) -> Path:
    """Verify published CSVs on disk and write ``measurement_run.yaml`` into
    ``manifest_dir``.

    Requires non-empty, homogeneous (cilium vs nucleus-only) ``outputs`` sharing run
    ID, tool version, timestamp, and profile identity. Re-reads every CSV to verify
    row identity, SHA-256 digests, row counts, and recounted property summaries.
    ``provenance_tier`` is ``"standard"`` or ``"quick_look"``. Raises ``ValueError``
    or ``FileNotFoundError`` on mismatch.
    """

    if not outputs:
        raise ValueError("outputs must be non-empty")
    if len(outputs) != len(published_output_dirs):
        raise ValueError("outputs and published_output_dirs must be the same length")
    first = outputs[0]
    nucleus_only = isinstance(first, NucleusMeasurementRunOutput)
    for output in outputs:
        if isinstance(output, NucleusMeasurementRunOutput) != nucleus_only:
            raise ValueError("measurement manifest cannot mix cilium and nucleus-only runs")
        for field_name in ("measurement_run_id", "tool_version", "timestamp_utc"):
            if getattr(output, field_name) != getattr(first, field_name):
                raise ValueError(f"all outputs must share {field_name}")
        if not nucleus_only:
            for field_name in (
                "measurement_profile_id",
                "measurement_profile_fingerprint",
            ):
                if getattr(output, field_name) != getattr(first, field_name):
                    raise ValueError(f"all outputs must share {field_name}")

    samples = tuple(
        _sample_from_final_output(
            manifest_dir=Path(manifest_dir),
            output=output,
            published_output_dir=Path(published_dir),
        )
        for output, published_dir in zip(
            outputs,
            published_output_dirs,
            strict=True,
        )
    )
    versions = (
        {"nucleus_measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION}
        if nucleus_only
        else {
            "per_cilium_measurement_contract_version": PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
            "per_cilium_profile_contract_version": PER_CILIUM_PROFILE_CONTRACT_VERSION,
            "per_field_summary_contract_version": PER_FIELD_SUMMARY_CONTRACT_VERSION,
            "nucleus_measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
            "measurement_graph_contract_version": GRAPH_CONTRACT_VERSION,
        }
    )
    manifest = MeasurementRunManifest(
        measurement_run_id=first.measurement_run_id,
        tool_version=first.tool_version,
        timestamp_utc=first.timestamp_utc,
        measurement_profile_id=(
            None if nucleus_only else first.measurement_profile_id  # type: ignore[union-attr]
        ),
        measurement_profile_fingerprint=(
            None
            if nucleus_only
            else first.measurement_profile_fingerprint  # type: ignore[union-attr]
        ),
        table_contract_versions=versions,
        nucleus_measurement_identity=(
            NucleusMeasurementIdentity(
                contract_id=NUCLEUS_MEASUREMENT_CONTRACT_ID,
                contract_version=NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
            )
            if nucleus_only
            else None
        ),
        samples=samples,
        provenance_tier=provenance_tier,
    )
    manifest_path = Path(manifest_dir) / MEASUREMENT_RUN_MANIFEST_FILENAME
    manifest.write_yaml(manifest_path)
    return manifest_path


_SHARED_FOLDER_RUN_FIELDS = (
    "measurement_run_schema_version",
    "tool_version",
    "measurement_profile_id",
    "measurement_profile_fingerprint",
    "provenance_tier",
    "nucleus_measurement_identity",
)


def publish_folder_run_manifest(
    *,
    run_root: Path,
    field_measure_dirs: Sequence[tuple[str, Path]],
    measurement_profile_fingerprint: str | None,
    timestamp_utc: str,
) -> Path:
    """Aggregate per-field manifests into a self-contained folder-run
    ``measurement_run.yaml``.

    Verifies shared schema/profile/tool/contract fields across all fields, copies
    each sample's artifacts under ``samples/<sample_id>/``, and re-checks SHA-256
    digests. Raises ``ValueError`` if ``field_measure_dirs`` is empty or any field
    differs or changed after manifest creation.
    """

    if not field_measure_dirs:
        raise ValueError("a folder run manifest needs at least one measured field")
    run_root = Path(run_root)
    gathered: list[tuple[MeasurementRunManifest, MeasurementRunSample, Path]] = []
    for sample_id, measure_dir in field_measure_dirs:
        manifest_path = Path(measure_dir) / MEASUREMENT_RUN_MANIFEST_FILENAME
        manifest = MeasurementRunManifest.read_yaml(manifest_path)
        if len(manifest.samples) != 1 or manifest.samples[0].sample_id != sample_id:
            raise ValueError(f"{manifest_path} must describe exactly the sample {sample_id!r}")
        gathered.append((manifest, manifest.samples[0], Path(measure_dir)))

    first = gathered[0][0]
    for manifest, _sample, measure_dir in gathered[1:]:
        for field_name in _SHARED_FOLDER_RUN_FIELDS:
            if getattr(manifest, field_name) != getattr(first, field_name):
                raise ValueError(
                    f"fields of one folder run must share {field_name}; {measure_dir} differs"
                )
        if dict(manifest.table_contract_versions) != dict(first.table_contract_versions):
            raise ValueError(
                "fields of one folder run must share table contract versions; "
                f"{measure_dir} differs"
            )
    if (
        measurement_profile_fingerprint is not None
        and first.measurement_profile_fingerprint != measurement_profile_fingerprint
    ):
        raise ValueError(
            "field manifests name a measurement profile fingerprint other than the run's"
        )

    samples_root = run_root / FOLDER_RUN_SAMPLES_DIRNAME
    if samples_root.exists():
        shutil.rmtree(samples_root)
    samples: list[MeasurementRunSample] = []
    for _manifest, sample, measure_dir in gathered:
        sample_dir = samples_root / sample.sample_id
        sample_dir.mkdir(parents=True)
        artifacts: list[MeasurementArtifactSummary] = []
        for artifact in sample.artifacts:
            source = measure_dir / artifact.relative_path
            destination = sample_dir / Path(artifact.relative_path).name
            shutil.copyfile(source, destination)
            if sha256_of_file(destination) != artifact.sha256:
                raise ValueError(f"{source} changed after its manifest was written")
            artifacts.append(
                replace(artifact, relative_path=destination.relative_to(run_root).as_posix())
            )
        samples.append(replace(sample, artifacts=tuple(artifacts)))

    manifest = replace(
        first,
        measurement_run_id=measurement_run_id_for(
            timestamp_utc=timestamp_utc,
            measurement_profile_fingerprint=first.measurement_profile_fingerprint,
            sample_ids=[sample.sample_id for sample in samples],
        ),
        timestamp_utc=timestamp_utc,
        samples=tuple(samples),
    )
    manifest_path = run_root / MEASUREMENT_RUN_MANIFEST_FILENAME
    manifest.write_yaml(manifest_path)
    return manifest_path


_ARTIFACT_METADATA = {
    "per_cilium": (
        "per_cilium_csv",
        PER_CILIUM_MEASUREMENT_CONTRACT_ID,
        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    ),
    "per_cilium_profiles": (
        "per_cilium_profiles_csv",
        PER_CILIUM_PROFILE_CONTRACT_ID,
        PER_CILIUM_PROFILE_CONTRACT_VERSION,
    ),
    "per_field_summary": (
        "per_field_summary_csv",
        PER_FIELD_SUMMARY_CONTRACT_ID,
        PER_FIELD_SUMMARY_CONTRACT_VERSION,
    ),
    "per_nucleus": (
        "per_nucleus_csv",
        NUCLEUS_MEASUREMENT_CONTRACT_ID,
        NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    ),
    "objects": ("objects_csv", GRAPH_CONTRACT_ID, GRAPH_CONTRACT_VERSION),
    "relationships": (
        "relationships_csv",
        GRAPH_CONTRACT_ID,
        GRAPH_CONTRACT_VERSION,
    ),
    "measurement_runs": (
        "measurement_runs_csv",
        GRAPH_CONTRACT_ID,
        GRAPH_CONTRACT_VERSION,
    ),
    "measurements_long": (
        "measurements_long_csv",
        GRAPH_CONTRACT_ID,
        GRAPH_CONTRACT_VERSION,
    ),
    "quality_control": (
        "quality_control_csv",
        GRAPH_CONTRACT_ID,
        GRAPH_CONTRACT_VERSION,
    ),
}


def _sample_from_final_output(
    *,
    manifest_dir: Path,
    output: MeasurementRunOutput | NucleusMeasurementRunOutput,
    published_output_dir: Path,
) -> MeasurementRunSample:
    manifest_root = manifest_dir.resolve(strict=False)
    artifacts: list[MeasurementArtifactSummary] = []
    for role, (attribute, contract_id, contract_version) in _ARTIFACT_METADATA.items():
        source_path = getattr(output, attribute, None)
        if source_path is None:
            continue
        final_path = (published_output_dir / Path(source_path).name).resolve(strict=False)
        if not final_path.is_file():
            raise FileNotFoundError(f"final measurement artifact is missing: {final_path}")
        row_count = _verify_final_artifact_identity(
            final_path,
            role=role,
            output=output,
        )
        artifacts.append(
            MeasurementArtifactSummary(
                table_role=role,  # type: ignore[arg-type]
                relative_path=final_path.relative_to(manifest_root).as_posix(),
                sha256=sha256_of_file(final_path),
                contract_id=contract_id,
                contract_version=contract_version,
                row_count=row_count,
            )
        )
    _verify_final_property_summaries(output, published_output_dir)
    return MeasurementRunSample(
        sample_id=output.sample_id,
        sample_package_fingerprint=output.sample_package_fingerprint,
        sample_payload_fingerprint=output.sample_payload_fingerprint,
        pixel_size_um=output.pixel_size_um,
        pixel_size_um_source=output.pixel_size_um_source,
        image_sha256=output.image_sha256,
        mask_sha256=output.mask_sha256,
        artifacts=tuple(artifacts),
        property_summaries=output.property_summaries,
        cilium_mask_model=getattr(output, "cilium_mask_model", None),
        nucleus_mask_model=getattr(output, "nucleus_mask_model", None),
        annotator=getattr(output, "annotator", None),
        pixel_size_cross_check=output.pixel_size_cross_check,
        cilium_length_bounds=getattr(output, "cilium_length_bounds", None),
        cilium_length_bounds_objects_edited_by_hand=getattr(
            output, "cilium_length_bounds_objects_edited_by_hand", None
        ),
    )


def _verify_final_property_summaries(
    output: MeasurementRunOutput | NucleusMeasurementRunOutput,
    published_output_dir: Path,
) -> None:
    """Refuse a property summary whose counts its published table does not reproduce."""
    for summary in output.property_summaries:
        if summary.source_table_role == "per_cilium":
            observed = _final_per_cilium_outcomes(
                published_output_dir / PER_CILIUM_CSV,
                summary=summary,
                bound_signal_markers=getattr(output, "bound_signal_markers", ()),
            )
        elif summary.property_id == "percent_ciliated":
            observed = _final_percent_outcomes(
                published_output_dir / PER_FIELD_SUMMARY_CSV,
                summary.capability_variant,
            )
        elif summary.key == ("cilia_per_100_nuclei", "default"):
            observed = _final_burden_outcomes(
                published_output_dir / PER_FIELD_SUMMARY_CSV
            )
        elif summary.key == ("nucleus_count", "default"):
            observed = _all_success_outcomes(
                published_output_dir / PER_NUCLEUS_CSV
            )
        elif summary.property_id == (
            "edge_corrected_mean_nearest_neighbour_nucleus_distance_um"
        ):
            observed = _final_edge_corrected_neighbour_outcomes(
                published_output_dir / PER_FIELD_SUMMARY_CSV
            )
        elif summary.source_table_role == "per_nucleus":
            observed = _final_per_nucleus_outcomes(
                published_output_dir / PER_NUCLEUS_CSV,
                summary=summary,
            )
        else:
            raise ValueError(
                f"final artifact verification is not defined for property "
                f"summary {summary.key!r}"
            )
        _require_matching_property_outcomes(summary, observed)


def _final_per_nucleus_outcomes(
    path: Path,
    *,
    summary: MeasurementPropertySummary,
) -> dict[str, object]:
    """Recount one nucleus morphology property's outcomes from the published
    ``per_nucleus.csv``.

    Uses the endpoint's declared eligibility column: blank eligibility is
    ``skipped``, ineligible is ``ineligible``, blank eligible value is
    ``failed_input``, and finite numeric value is ``successful``. Raises
    ``ValueError`` on missing eligibility declaration or non-numeric/non-finite
    values.
    """

    value_column = summary.property_id
    eligibility = get_analysis_endpoint_declaration(
        summary.property_id
    ).row_eligibility
    if eligibility is None:
        raise ValueError(
            f"{summary.property_id} declares no row eligibility, so a published "
            "per-nucleus row cannot be judged"
        )
    rows = _read_required_csv_rows(
        path,
        (value_column, eligibility.column),
    )
    successful = 0
    ineligible = 0
    failed_input = 0
    reason_counts: dict[str, int] = {}
    skipped = 0
    for row_number, row in enumerate(rows, start=2):
        value = row.get(value_column, "").strip()
        verdict = row[eligibility.column].strip()
        if not verdict:
            reason = "not_requested"
            skipped += 1
        elif (
            _parse_final_bool(row[eligibility.column], path, row_number, eligibility.column)
            != eligibility.eligible_when
        ):
            reason = "usable_range_refused"
            ineligible += 1
        elif not value:
            reason = "missing_geometry"
            failed_input += 1
        else:
            try:
                parsed = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"final {value_column} value is not numeric at {path}:{row_number}"
                ) from exc
            if not math.isfinite(parsed):
                raise ValueError(
                    f"final {value_column} value is non-finite at {path}:{row_number}"
                )
            successful += 1
            continue
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": successful,
        "skipped": skipped,
        "failed_input": failed_input,
        "failed_computation": 0,
        "ineligible": ineligible,
        "reasons": reason_counts,
    }


def _final_edge_corrected_neighbour_outcomes(path: Path) -> dict[str, object]:
    """Recount the single-row field outcome for
    ``edge_corrected_mean_nearest_neighbour_nucleus_distance_um``. Finite values
    succeed. Blank cells record ``failed_input`` (``missing_required_input`` or
    ``missing_geometry``). Raises ``ValueError`` if row count is not 1 or value is
    non-finite.
    """

    value_column = "edge_corrected_mean_nearest_neighbour_nucleus_distance_um"
    complete_column = "edge_corrected_neighbour_distance_complete_count"
    rows = _read_required_csv_rows(path, (value_column, complete_column))
    if len(rows) != 1:
        raise ValueError(f"{path} must contain exactly one per-field summary row")
    value = rows[0].get(value_column, "").strip()
    if value:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"final {value_column} value is non-finite at {path}:2")
        successful, failed_input, reasons = 1, 0, {}
    elif rows[0].get(complete_column, "").strip():
        successful, failed_input, reasons = 0, 1, {"missing_required_input": 1}
    else:
        successful, failed_input, reasons = 0, 1, {"missing_geometry": 1}
    return {
        "expected": 1,
        "emitted": 1,
        "successful": successful,
        "skipped": 0,
        "failed_input": failed_input,
        "failed_computation": 0,
        "ineligible": 0,
        "reasons": reasons,
    }


def _parse_final_bool(value: str, path: Path, row_number: int, column: str) -> bool:
    """Read one serialized boolean, refusing anything it is not.

    Treating an unrecognized cell as False would silently admit a row the
    endpoint's eligibility contract excludes, so the refusal is the point.
    """

    parsed = parse_flag_cell(value)
    if parsed is not None:
        return parsed
    raise ValueError(
        f"final {column} value {value!r} is not a serialized "
        f"boolean at {path}:{row_number}"
    )


def _final_per_cilium_outcomes(
    path: Path,
    *,
    summary: MeasurementPropertySummary,
    bound_signal_markers: tuple[str, ...] = (),
) -> dict[str, object]:
    """Recount per-cilium outcomes from the CSV. Apply marker-specific cell rules where
    appropriate. Other quantities require finite values on successful rows and blank
    cells otherwise. Treat omitted outputs as not requested.
    """

    quantity = summary.producer_quantity_id
    if quantity is None:
        raise ValueError(
            f"per-cilium property summary {summary.key!r} names no producing quantity"
        )
    background = parse_background_subtracted_column(summary.property_id)
    if background is not None:
        return _final_background_subtracted_outcomes(
            path,
            column=summary.property_id,
            channel_present=background[1] in bound_signal_markers,
        )
    if summary.property_id in SUBTRACTED_INTENSITY_IDS and summary.requested:
        return _final_background_subtracted_outcomes(
            path, column=summary.property_id, channel_present=True
        )
    within_mask = parse_within_mask_scalar_column(summary.property_id)
    if within_mask is not None:
        return _final_within_mask_outcomes(
            path,
            column=summary.property_id,
            channel_present=within_mask[1] in bound_signal_markers,
        )
    parsed = parse_signal_scalar_column(summary.property_id)
    if parsed is not None:
        return _final_signal_scalar_outcomes(
            path,
            column=summary.property_id,
            channel_present=parsed[1] in bound_signal_markers,
        )
    if summary.property_id in SIGNAL_SCALAR_IDS and summary.requested:
        # An unrequested scalar was summarized from the sampling quantity's
        # status alone and its column may not exist; it falls through to the
        # status recount below like any other unrequested per-cilium property.
        return _final_signal_scalar_outcomes(
            path, column=summary.property_id, channel_present=True
        )
    ensure_builtin_estimators_registered()
    emitted_columns = describe_estimator(quantity, summary.producer_id).scalar_columns
    value_column = summary.property_id
    require_value = summary.requested and value_column in emitted_columns
    # A measuring estimator that does not write this endpoint's column (the
    # tip-to-tip length under a length estimator that does not extend the
    # centre line to the mask's edge) leaves every row an observation nobody
    # asked for, whatever the quantity's status says of the columns it wrote.
    column_not_written = (
        summary.producer_id != NOT_MEASURED_ESTIMATOR_ID
        and value_column not in emitted_columns
    )
    status_column = f"{quantity}_status"
    reason_column = f"{quantity}_reason_code"
    error_column = f"{quantity}_error"
    required_columns = (
        status_column,
        reason_column,
        error_column,
        *((value_column,) if require_value else ()),
    )
    rows = _read_required_csv_rows(
        path,
        required_columns,
    )
    status_counts = {
        "ok": 0,
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
    }
    reason_counts: dict[str, int] = {}
    for row_number, row in enumerate(rows, start=2):
        status = MeasurementQuantityStatus(
            status=row[status_column],  # type: ignore[arg-type]
            reason_code=row[reason_column] or None,  # type: ignore[arg-type]
            error=row[error_column] or None,
        )
        if column_not_written:
            status_counts["skipped"] += 1
            reason_counts["not_requested"] = reason_counts.get("not_requested", 0) + 1
            continue
        status_counts[status.status] += 1
        if status.reason_code is not None:
            reason_counts[status.reason_code] = reason_counts.get(status.reason_code, 0) + 1
        if not require_value:
            continue
        value = row.get(value_column, "").strip()
        if status.status == "ok":
            try:
                parsed = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"final {value_column} value is not numeric at {path}:{row_number}"
                ) from exc
            if not value or not math.isfinite(parsed):
                raise ValueError(
                    f"final successful {value_column} value is blank or non-finite at "
                    f"{path}:{row_number}"
                )
        elif value:
            raise ValueError(
                f"final unsuccessful {quantity} row carries a {value_column} value at "
                f"{path}:{row_number}"
            )
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": status_counts["ok"],
        "skipped": status_counts["skipped"],
        "failed_input": status_counts["failed_input"],
        "failed_computation": status_counts["failed_computation"],
        "ineligible": 0,
        "reasons": reason_counts,
    }


def _final_within_mask_outcomes(
    path: Path, *, column: str, channel_present: bool
) -> dict[str, object]:
    parsed = parse_within_mask_scalar_column(column)
    if parsed is None:
        raise ValueError(f"{column!r} is not a marker-suffixed within-mask column")
    rows = _read_required_csv_rows(path, (column, *within_mask_outcome_columns(parsed[1])))
    try:
        status_counts, reason_counts = count_within_mask_outcomes(
            rows, column, channel_present=channel_present
        )
    except ValueError as exc:
        raise ValueError(f"final {column} column cannot be counted in {path}: {exc}") from exc
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": status_counts["ok"],
        "skipped": status_counts["skipped"],
        "failed_input": status_counts["failed_input"],
        "failed_computation": status_counts["failed_computation"],
        "ineligible": status_counts["ineligible"],
        "reasons": reason_counts,
    }


def _final_background_subtracted_outcomes(
    path: Path, *, column: str, channel_present: bool
) -> dict[str, object]:
    parsed = parse_background_subtracted_column(column)
    scalar_id = column if parsed is None else parsed[0]
    required = [column, *source_outcome_columns(column)]  # type: ignore[misc]
    if scalar_id == PER_UM_ID:
        required.extend(("length_um", "length_status", "length_reason_code"))
    if scalar_id == RATIO_ID:
        required.extend((SUBTRACTED_TOTAL_ID, *source_outcome_columns(SUBTRACTED_TOTAL_ID)))  # type: ignore[misc]
    rows = _read_required_csv_rows(path, tuple(dict.fromkeys(required)))
    try:
        status_counts, reason_counts = count_background_subtracted_outcomes(
            rows, column, channel_present=channel_present
        )
    except ValueError as exc:
        raise ValueError(f"final {column} column cannot be counted in {path}: {exc}") from exc
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": status_counts["ok"],
        "skipped": status_counts["skipped"],
        "failed_input": status_counts["failed_input"],
        "failed_computation": status_counts["failed_computation"],
        "ineligible": status_counts["ineligible"],
        "reasons": reason_counts,
    }


def _final_signal_scalar_outcomes(
    path: Path, *, column: str, channel_present: bool
) -> dict[str, object]:
    rows = _read_required_csv_rows(
        path,
        (
            column,
            BASE_SOURCE_COLUMN,
            *signal_source_columns(column),
            end_enrichment_reason_column(column),
        ),
    )
    try:
        status_counts, reason_counts = count_signal_scalar_outcomes(
            rows, column, channel_present=channel_present
        )
    except ValueError as exc:
        raise ValueError(f"final {column} column cannot be counted in {path}: {exc}") from exc
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": status_counts["ok"],
        "skipped": status_counts["skipped"],
        "failed_input": status_counts["failed_input"],
        "failed_computation": status_counts["failed_computation"],
        "ineligible": status_counts["ineligible"],
        "reasons": reason_counts,
    }


def _final_percent_outcomes(path: Path, variant: str) -> dict[str, object]:
    """Recount one percent-ciliated variant of the field from the final table.

    Failed for a blank or zero denominator (``missing_denominator``) or a
    blank numerator (``unresolved_parent_link_provenance``); a numerator
    above its denominator is refused.
    """
    if variant not in {"edge_included", "edge_excluded"}:
        raise ValueError(f"unknown percent-ciliation capability variant {variant!r}")
    numerator_column = f"ciliated_nucleus_count_{variant}"
    denominator_column = f"total_nuclei_{variant}"
    rows = _read_required_csv_rows(path, (numerator_column, denominator_column))
    if len(rows) != 1:
        raise ValueError(f"final per-field summary must contain exactly one row: {path}")
    numerator = _optional_nonnegative_count(rows[0][numerator_column], numerator_column, path)
    denominator = _optional_nonnegative_count(
        rows[0][denominator_column], denominator_column, path
    )
    if denominator is None or denominator == 0:
        successful = 0
        reason = "missing_denominator"
    elif numerator is None:
        successful = 0
        reason = "unresolved_parent_link_provenance"
    elif numerator > denominator:
        raise ValueError(
            f"final ciliated nucleus count {numerator} exceeds total nuclei count "
            f"{denominator} for {variant}: {path}"
        )
    else:
        successful = 1
        reason = None
    return {
        "expected": 1,
        "emitted": 1,
        "successful": successful,
        "skipped": 0,
        "failed_input": 0 if reason is None else 1,
        "failed_computation": 0,
        "ineligible": 0,
        "reasons": {} if reason is None else {reason: 1},
    }


def _final_burden_outcomes(path: Path) -> dict[str, object]:
    """Recount the cilia-per-100-nuclei field outcomes from the final table."""

    rows = _read_required_csv_rows(
        path, ("cilia_per_100_nuclei", "total_nuclei")
    )
    successful = 0
    failed_input = 0
    reasons: dict[str, int] = {}
    for row_number, row in enumerate(rows, start=2):
        value = row["cilia_per_100_nuclei"].strip()
        denominator = _optional_nonnegative_count(
            row["total_nuclei"], "total_nuclei", path
        )
        if value:
            try:
                parsed = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"final cilia_per_100_nuclei value is not numeric at "
                    f"{path}:{row_number}"
                ) from exc
            if not math.isfinite(parsed):
                raise ValueError(
                    f"final cilia_per_100_nuclei value is non-finite at {path}:{row_number}"
                )
            if denominator is None or denominator == 0:
                raise ValueError(
                    f"final cilia_per_100_nuclei has no positive denominator at "
                    f"{path}:{row_number}"
                )
            successful += 1
        else:
            if denominator is not None and denominator > 0:
                raise ValueError(
                    f"final cilia_per_100_nuclei is blank despite a positive denominator "
                    f"at {path}:{row_number}"
                )
            failed_input += 1
            reasons["missing_denominator"] = (
                reasons.get("missing_denominator", 0) + 1
            )
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": successful,
        "skipped": 0,
        "failed_input": failed_input,
        "failed_computation": 0,
        "ineligible": 0,
        "reasons": reasons,
    }


def _all_success_outcomes(path: Path) -> dict[str, object]:
    rows = _read_required_csv_rows(path, ())
    return {
        "expected": len(rows),
        "emitted": len(rows),
        "successful": len(rows),
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
        "ineligible": 0,
        "reasons": {},
    }


def _read_required_csv_rows(
    path: Path,
    required_columns: tuple[str, ...],
) -> tuple[dict[str, str], ...]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"final measurement artifact has no CSV header: {path}")
        missing = tuple(
            column for column in required_columns if column not in reader.fieldnames
        )
        if missing:
            raise ValueError(
                f"final measurement artifact is missing property evidence columns "
                f"{missing}: {path}"
            )
        return tuple(dict(row) for row in reader)


def _optional_nonnegative_count(value: str, column: str, path: Path) -> int | None:
    text = value.strip()
    if not text:
        return None
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(
            f"final {column} must be a non-negative integer or blank: {path}"
        ) from exc
    if parsed < 0:
        raise ValueError(f"final {column} must be non-negative: {path}")
    return parsed


def _require_matching_property_outcomes(
    summary: MeasurementPropertySummary,
    observed: dict[str, object],
) -> None:
    expected = {
        "expected": summary.expected_observation_count,
        "emitted": summary.emitted_row_count,
        "successful": summary.successful_observation_count,
        "skipped": summary.skipped_observation_count,
        "failed_input": summary.failed_input_count,
        "failed_computation": summary.failed_computation_count,
        "ineligible": summary.ineligible_observation_count,
        "reasons": dict(summary.reason_counts),
    }
    if observed != expected:
        raise ValueError(
            f"final artifact outcomes contradict property summary {summary.key!r}: "
            f"expected {expected}, observed {observed}"
        )


def _verify_final_artifact_identity(
    path: Path,
    *,
    role: str,
    output: MeasurementRunOutput | NucleusMeasurementRunOutput,
) -> int:
    """Check every row's identity columns against the output and return the row count."""
    expected = _expected_artifact_identity(role, output)
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"measurement artifact has no CSV header: {path}")
        header = tuple(reader.fieldnames)
        if not header or any(not column for column in header):
            raise ValueError(f"measurement artifact has an empty CSV header: {path}")
        missing = tuple(field for field in expected if field not in header)
        if missing:
            raise ValueError(
                f"measurement artifact header for {role} is missing identity "
                f"column(s) {missing}: {path}"
            )
        row_count = 0
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            for field, expected_value in expected.items():
                actual = row.get(field)
                if actual != expected_value:
                    raise ValueError(
                        f"measurement artifact {field} mismatch for {role} at "
                        f"{path}:{row_number}: expected {expected_value!r}, got "
                        f"{actual!r}"
                    )
        return row_count


def _expected_artifact_identity(
    role: str,
    output: MeasurementRunOutput | NucleusMeasurementRunOutput,
) -> dict[str, str]:
    sample = {"sample_id": output.sample_id}
    shared = {
        **sample,
        # A CSV cell holding no version reads back as the empty string.
        "tool_version": "" if output.tool_version is None else output.tool_version,
        "timestamp_utc": output.timestamp_utc,
        "pixel_size_um": str(float(output.pixel_size_um)),
        "pixel_size_um_source": output.pixel_size_um_source,
        "image_sha256": output.image_sha256,
        "mask_sha256": output.mask_sha256,
    }
    run = {
        **sample,
        "measurement_run_id": output.measurement_run_id,
    }
    if role == "per_cilium":
        if isinstance(output, NucleusMeasurementRunOutput):
            raise TypeError("nucleus-only output cannot publish per_cilium")
        return {
            **shared,
            "sample_package_fingerprint": output.sample_package_fingerprint,
            "sample_payload_fingerprint": output.sample_payload_fingerprint,
            "measurement_profile_fingerprint": output.measurement_profile_fingerprint,
            "per_cilium_measurement_contract_version": (
                PER_CILIUM_MEASUREMENT_CONTRACT_VERSION
            ),
        }
    if role == "per_cilium_profiles":
        if isinstance(output, NucleusMeasurementRunOutput):
            raise TypeError("nucleus-only output cannot publish per_cilium_profiles")
        return {
            **shared,
            "measurement_profile_fingerprint": output.measurement_profile_fingerprint,
            "per_cilium_profile_contract_version": PER_CILIUM_PROFILE_CONTRACT_VERSION,
        }
    if role == "per_field_summary":
        if isinstance(output, NucleusMeasurementRunOutput):
            raise TypeError("nucleus-only output cannot publish per_field_summary")
        return {
            **shared,
            "measurement_profile_fingerprint": output.measurement_profile_fingerprint,
            "per_field_summary_contract_version": PER_FIELD_SUMMARY_CONTRACT_VERSION,
        }
    if role == "per_nucleus":
        return {
            **shared,
            "nucleus_measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
            "nucleus_measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
        }
    if role == "objects":
        return {
            **run,
            "sample_package_fingerprint": output.sample_package_fingerprint,
            "sample_payload_fingerprint": output.sample_payload_fingerprint,
        }
    if role == "relationships":
        return {
            **run,
            "source_package_fingerprint": output.sample_package_fingerprint,
            "source_payload_fingerprint": output.sample_payload_fingerprint,
        }
    if role == "measurement_runs":
        expected = {
            **run,
            "graph_contract_id": GRAPH_CONTRACT_ID,
            "graph_contract_version": GRAPH_CONTRACT_VERSION,
            "sample_package_fingerprint": output.sample_package_fingerprint,
            "sample_payload_fingerprint": output.sample_payload_fingerprint,
            "nucleus_measurement_contract_version": (
                NUCLEUS_MEASUREMENT_CONTRACT_VERSION
            ),
        }
        if isinstance(output, MeasurementRunOutput):
            expected.update(
                {
                    "measurement_profile_fingerprint": (
                        output.measurement_profile_fingerprint
                    ),
                    "per_cilium_measurement_contract_version": (
                        PER_CILIUM_MEASUREMENT_CONTRACT_VERSION
                    ),
                }
            )
        return expected
    if role in {"measurements_long", "quality_control"}:
        return run
    raise ValueError(f"unsupported measurement artifact role {role!r}")
