"""Long-form measurement-graph export (``objects``, ``relationships``,
``measurement_runs``, ``measurements_long``, ``quality_control``). Reformats existing
wide per-cilium, profile, and per-nucleus rows plus package metadata without
recomputing measurements. Schemas live in
:mod:`ciliascope.contracts.measurement_graph`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import ciliascope
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_SUBTRACTED_QUANTITY,
    BINNED_PROFILE_MEASUREMENT_IDS,
)
from ciliascope.contracts.measurement_graph import (
    GRAPH_CONTRACT_ID,
    GRAPH_CONTRACT_VERSION,
    MEASUREMENT_RUNS_COLUMNS,
    MEASUREMENT_RUNS_FILENAME,
    MEASUREMENTS_LONG_COLUMNS,
    MEASUREMENTS_LONG_FILENAME,
    OBJECTS_COLUMNS,
    OBJECTS_FILENAME,
    QUALITY_CONTROL_COLUMNS,
    QUALITY_CONTROL_FILENAME,
    RELATIONSHIPS_COLUMNS,
    RELATIONSHIPS_FILENAME,
    ScalarMigration,
)
from ciliascope.contracts.measurement_output import (
    is_non_numeric_scalar_column,
    CORE_PER_NUCLEUS_COLUMNS,
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
)
from ciliascope.contracts.measurement_profile import ALL_QUANTITIES, MeasurementProfile
from ciliascope.contracts.sample_package import (
    MACHINE_PARENT_ASSIGNMENT_SOURCES,
    REVIEWED_ASSIGNMENT_SOURCES,
    SamplePackage,
)
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.output_files import (
    PER_CILIUM_CSV,
    PER_CILIUM_PROFILES_CSV,
    PER_NUCLEUS_CSV,
)
from ciliascope.measurement.registry import describe_estimator, iter_registered


@dataclass(frozen=True)
class MeasurementGraphRows:
    """The rows of the five graph tables for one sample, in write order."""

    objects: tuple[dict[str, object], ...]
    relationships: tuple[dict[str, object], ...]
    measurement_runs: tuple[dict[str, object], ...]
    measurements_long: tuple[dict[str, object], ...]
    quality_control: tuple[dict[str, object], ...]


def measurement_run_id_for(
    *,
    timestamp_utc: str,
    measurement_profile_fingerprint: str | None,
    sample_ids: Sequence[str],
    sample_package_fingerprint: str | None = None,
    sample_payload_fingerprint: str | None = None,
) -> str:
    """Return the run id for one sample-scoped measurement run.

    The id is ``measurement-run-`` followed by the first 16 hex digits of the
    SHA-256 of the timestamp, the profile fingerprint (``nucleus-only`` when
    there is none), the sample ids and the two package fingerprints. The same
    inputs always give the same id; the timestamp makes each run's distinct.
    """

    payload = "\0".join(
        [
            timestamp_utc,
            measurement_profile_fingerprint or "nucleus-only",
            *[str(sample_id) for sample_id in sample_ids],
            sample_package_fingerprint or "",
            sample_payload_fingerprint or "",
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"measurement-run-{digest}"


def graph_csv_entries(
    output_dir: Path,
    rows: MeasurementGraphRows,
) -> tuple[tuple[Path, tuple[dict[str, object], ...], tuple[str, ...]], ...]:
    """Return graph CSV write entries in the bundle writer's (path, rows, columns) shape."""

    return (
        (output_dir / OBJECTS_FILENAME, rows.objects, OBJECTS_COLUMNS),
        (output_dir / RELATIONSHIPS_FILENAME, rows.relationships, RELATIONSHIPS_COLUMNS),
        (
            output_dir / MEASUREMENT_RUNS_FILENAME,
            rows.measurement_runs,
            MEASUREMENT_RUNS_COLUMNS,
        ),
        (
            output_dir / MEASUREMENTS_LONG_FILENAME,
            rows.measurements_long,
            MEASUREMENTS_LONG_COLUMNS,
        ),
        (
            output_dir / QUALITY_CONTROL_FILENAME,
            rows.quality_control,
            QUALITY_CONTROL_COLUMNS,
        ),
    )


def measurement_graph_rows(
    *,
    package: SamplePackage,
    measurement_run_id: str,
    timestamp_utc: str,
    measurement_profile_id: str | None,
    measurement_profile_fingerprint: str | None,
    measurement_profile: MeasurementProfile | None = None,
    per_cilium_rows: Iterable[Mapping[str, object]],
    profile_rows: Iterable[Mapping[str, object]],
    per_field_summary_row: Mapping[str, object],
    per_nucleus_rows: Iterable[Mapping[str, object]],
) -> MeasurementGraphRows:
    """Assemble the five graph tables from package metadata and wide measurement rows.
    Uses explicit package object/link records when present, else wide-table label
    IDs. It maps per-cilium scalars via ``measurement_profile`` (or all registered
    estimators if ``None``). Raises ``ValueError`` on conflicting
    ``measurement_run_id`` or on
    ``failed_input``/``failed_computation``/``ambiguous`` rows lacking a reason.
    """

    per_cilium = tuple(dict(row) for row in per_cilium_rows)
    profiles = tuple(dict(row) for row in profile_rows)
    per_nucleus = tuple(dict(row) for row in per_nucleus_rows)
    _reject_conflicting_run_ids(
        measurement_run_id,
        [*per_cilium, *profiles, dict(per_field_summary_row), *per_nucleus],
    )
    run = _measurement_run_row(
        package=package,
        measurement_run_id=measurement_run_id,
        timestamp_utc=timestamp_utc,
        measurement_profile_id=measurement_profile_id,
        measurement_profile_fingerprint=measurement_profile_fingerprint,
    )
    long_rows = _long_measurement_rows(
        measurement_run_id=measurement_run_id,
        per_cilium_rows=per_cilium,
        profile_rows=profiles,
        per_nucleus_rows=per_nucleus,
        package=package,
        cilium_scalar_migration=(
            _cilium_scalar_migration_candidates_for_profile(measurement_profile)
            if measurement_profile is not None
            else {
                column: (migration,) for column, migration in cilium_scalar_migration_map().items()
            }
        ),
    )
    qc_rows = _quality_control_rows(long_rows)
    return MeasurementGraphRows(
        objects=tuple(
            _object_rows(
                package=package,
                measurement_run_id=measurement_run_id,
                per_cilium_rows=per_cilium,
                per_nucleus_rows=per_nucleus,
            )
        ),
        relationships=tuple(
            _relationship_rows(
                package=package,
                measurement_run_id=measurement_run_id,
                per_cilium_rows=per_cilium,
            )
        ),
        measurement_runs=(run,),
        measurements_long=tuple(long_rows),
        quality_control=tuple(qc_rows),
    )


def cilium_scalar_migration_map() -> dict[str, ScalarMigration]:
    """Return the wide-to-long map for every registered per-cilium scalar column.

    A column that more than one registered estimator writes maps to the
    first one :func:`~ciliascope.measurement.registry.iter_registered` yields.
    """

    migration: dict[str, ScalarMigration] = {}
    for quantity, column in _registered_cilium_scalar_column_pairs():
        migration.setdefault(column, _migration_for(quantity, column))
    return migration


def _cilium_scalar_migration_candidates_for_profile(
    profile: MeasurementProfile,
) -> dict[str, tuple[ScalarMigration, ...]]:
    migration: dict[str, list[ScalarMigration]] = {}
    for quantity, column in _active_cilium_scalar_column_pairs_for_profile(profile):
        migration.setdefault(column, []).append(_migration_for(quantity, column))
    return {column: tuple(candidates) for column, candidates in migration.items()}


def _active_cilium_scalar_column_pairs_for_profile(
    profile: MeasurementProfile,
) -> tuple[tuple[str, str], ...]:
    ensure_builtin_estimators_registered()
    pairs: list[tuple[str, str]] = []
    for quantity in ALL_QUANTITIES:
        estimator = profile.estimators[quantity]
        schema = describe_estimator(quantity, estimator.estimator_id)
        for column in schema.scalar_columns:
            pairs.append((quantity, column))
    return tuple(pairs)


def _registered_cilium_scalar_column_pairs() -> tuple[tuple[str, str], ...]:
    ensure_builtin_estimators_registered()
    pairs: list[tuple[str, str]] = []
    for quantity, estimator_id in iter_registered():
        schema = describe_estimator(quantity, estimator_id)
        for column in schema.scalar_columns:
            pairs.append((quantity, column))
    return tuple(pairs)


def _migration_for(quantity: str, column: str) -> ScalarMigration:
    value_kind = "scalar"
    if is_non_numeric_scalar_column(column):
        value_kind = "status" if column.endswith("_status") else "reason"
    return ScalarMigration(
        measurement_id=column,
        quantity=quantity,
        unit=_unit_for_column(column),
        status_column=f"{quantity}_status",
        reason_column=f"{quantity}_error",
        value_kind=value_kind,
        channel_marker_id_source="measurement_row",
    )


def _object_rows(
    *,
    package: SamplePackage,
    measurement_run_id: str,
    per_cilium_rows: Iterable[Mapping[str, object]],
    per_nucleus_rows: Iterable[Mapping[str, object]],
) -> Iterable[dict[str, object]]:
    base = _source_fingerprint_fields(package)
    if package.cilium_objects:
        for obj in sorted(package.cilium_objects, key=lambda item: int(item.cilium_id)):
            yield {
                **base,
                "measurement_run_id": measurement_run_id,
                "sample_id": package.sample_id,
                "object_type": "cilium",
                "object_id": int(obj.cilium_id),
                "object_id_namespace": "cilium_object_id",
                "geometry_source": "explicit_object_mask",
                "projection_label_id": None,
                "overlap_preserving": True,
                "review_status": obj.review_status,
                "mask_sha256": obj.mask_sha256,
                "label_mask_sha256": package.mask_sha256,
                "projection_lift_policy": package.cilium_object_projection_policy,
            }
    else:
        seen: set[int] = set()
        for row in per_cilium_rows:
            cilium_id = int(row["cilium_id"])
            if cilium_id in seen:
                continue
            seen.add(cilium_id)
            projection_label = _optional_int(row.get("cilium_label_id")) or cilium_id
            yield {
                **base,
                "measurement_run_id": measurement_run_id,
                "sample_id": package.sample_id,
                "object_type": "cilium",
                "object_id": cilium_id,
                "object_id_namespace": "cilium_label_id",
                "geometry_source": "projection_lifted_label",
                "projection_label_id": projection_label,
                "overlap_preserving": False,
                "review_status": None,
                "mask_sha256": None,
                "label_mask_sha256": package.mask_sha256,
                "projection_lift_policy": "primary_label_projection",
            }

    if package.nucleus_objects:
        for obj in sorted(package.nucleus_objects, key=lambda item: int(item.nucleus_id)):
            yield {
                **base,
                "measurement_run_id": measurement_run_id,
                "sample_id": package.sample_id,
                "object_type": "nucleus",
                "object_id": int(obj.nucleus_id),
                "object_id_namespace": "nucleus_object_id",
                "geometry_source": "explicit_object_mask",
                "projection_label_id": None,
                "overlap_preserving": True,
                "review_status": obj.review_status,
                "mask_sha256": obj.mask_sha256,
                "label_mask_sha256": _nucleus_label_mask_sha256(package),
                "projection_lift_policy": package.nucleus_object_projection_policy,
            }
    else:
        for row in per_nucleus_rows:
            nucleus_id = int(row["nucleus_id"])
            yield {
                **base,
                "measurement_run_id": measurement_run_id,
                "sample_id": package.sample_id,
                "object_type": "nucleus",
                "object_id": nucleus_id,
                "object_id_namespace": "nucleus_label_id",
                "geometry_source": (
                    "primary_projection"
                    if package.mask_schema == "nucleus-instance"
                    else "companion_projection"
                ),
                "projection_label_id": nucleus_id,
                "overlap_preserving": False,
                "review_status": None,
                "mask_sha256": None,
                "label_mask_sha256": row.get("nucleus_label_mask_sha256"),
                "projection_lift_policy": row.get("nucleus_label_mask_source"),
            }


def _relationship_rows(
    *,
    package: SamplePackage,
    measurement_run_id: str,
    per_cilium_rows: Iterable[Mapping[str, object]],
) -> Iterable[dict[str, object]]:
    base = {
        "measurement_run_id": measurement_run_id,
        "sample_id": package.sample_id,
        "source_package_fingerprint": package.fingerprint(),
        "source_payload_fingerprint": package.payload_fingerprint,
    }
    per_cilium_by_id = {
        int(row["cilium_id"]): row for row in per_cilium_rows if not _is_empty(row.get("cilium_id"))
    }
    cilium_namespace = _cilium_id_namespace(package)
    nucleus_namespace = _nucleus_id_namespace(package)
    for link in sorted(package.parent_links, key=lambda item: int(item.cilium_id)):
        positive = link.parent_nucleus_id is not None
        per_cilium_row = per_cilium_by_id.get(int(link.cilium_id), {})
        yield {
            **base,
            "edge_kind": "cilium_parent_nucleus",
            "source_role": "child",
            "source_object_type": "cilium",
            "source_object_id": int(link.cilium_id),
            "source_object_id_namespace": cilium_namespace,
            "target_role": "parent" if positive else None,
            "target_object_type": "nucleus" if positive else None,
            "target_object_id": (
                None if link.parent_nucleus_id is None else int(link.parent_nucleus_id)
            ),
            "target_object_id_namespace": nucleus_namespace if positive else None,
            "directed": True,
            "relationship_state": "assigned" if positive else "explicit_absent",
            "assignment_source": link.assignment_source,
            "review_status": _parent_link_review_status(link.assignment_source),
            "scope": link.scope,
            "distance_um": (
                per_cilium_row.get("distance_to_parent_nucleus_um") if positive else None
            ),
            "score": None,
            "confidence": link.predicted_confidence,
            "point_row_px": None,
            "point_col_px": None,
            "point_status": None,
            "source_recipe_id": link.parent_assignment_recipe_id,
            "sample_annotator": (
                package.annotator if link.assignment_source in REVIEWED_ASSIGNMENT_SOURCES else None
            ),
        }

    for annotation in sorted(
        package.basal_body_annotations,
        key=lambda item: int(item.cilium_id),
    ):
        point_present = annotation.status in {"annotated", "predicted"}
        yield {
            **base,
            "edge_kind": "cilium_basal_body",
            "source_role": "cilium",
            "source_object_type": "cilium",
            "source_object_id": int(annotation.cilium_id),
            "source_object_id_namespace": cilium_namespace,
            "target_role": "basal_body",
            "target_object_type": "basal_body_point",
            "target_object_id": None,
            "target_object_id_namespace": "point_status_record",
            "directed": True,
            "relationship_state": "point_present" if point_present else "explicit_absent",
            "assignment_source": annotation.status,
            "review_status": (
                "machine_suggested" if annotation.status == "predicted" else "reviewed"
            ),
            "scope": annotation.scope,
            "distance_um": None,
            "score": None,
            "confidence": None,
            "point_row_px": annotation.row_px,
            "point_col_px": annotation.col_px,
            "point_status": annotation.status,
            "source_recipe_id": annotation.source_recipe_id,
            "source_model_profile_id": annotation.source_model_profile_id,
            "sample_annotator": (package.annotator if annotation.status != "predicted" else None),
        }


def _measurement_run_row(
    *,
    package: SamplePackage,
    measurement_run_id: str,
    timestamp_utc: str,
    measurement_profile_id: str | None,
    measurement_profile_fingerprint: str | None,
) -> dict[str, object]:
    return {
        "measurement_run_id": measurement_run_id,
        "sample_id": package.sample_id,
        "graph_contract_id": GRAPH_CONTRACT_ID,
        "graph_contract_version": GRAPH_CONTRACT_VERSION,
        "tool_version": ciliascope.provenance_version,
        "timestamp_utc": timestamp_utc,
        "measurement_profile_id": measurement_profile_id,
        "measurement_profile_fingerprint": measurement_profile_fingerprint,
        "nucleus_measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
        "nucleus_measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
        "per_cilium_measurement_contract_version": PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
        "pixel_size_um": float(package.pixel_size_um),
        "pixel_size_um_source": package.pixel_size_um_source,
        "image_sha256": package.image_sha256,
        "mask_sha256": package.mask_sha256,
        "sample_package_fingerprint": package.fingerprint(),
        "sample_payload_fingerprint": package.payload_fingerprint,
    }


def _long_measurement_rows(
    *,
    measurement_run_id: str,
    per_cilium_rows: Iterable[Mapping[str, object]],
    profile_rows: Iterable[Mapping[str, object]],
    per_nucleus_rows: Iterable[Mapping[str, object]],
    package: SamplePackage,
    cilium_scalar_migration: Mapping[str, tuple[ScalarMigration, ...]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cilium_namespace = _cilium_id_namespace(package)
    per_cilium_by_id = {
        int(row["cilium_id"]): row for row in per_cilium_rows if not _is_empty(row.get("cilium_id"))
    }
    for row in per_cilium_rows:
        cilium_id = int(row["cilium_id"])
        for column, candidates in cilium_scalar_migration.items():
            mapping = _select_cilium_scalar_migration(row, column, candidates)
            if mapping is None:
                continue
            if mapping.value_kind != "scalar":
                continue
            if column not in row:
                continue
            status = _row_text(row.get(mapping.status_column)) or "ok"
            value = row.get(column)
            reason = _row_text(row.get(mapping.reason_column))
            if mapping.quantity == BACKGROUND_SUBTRACTED_QUANTITY and not _is_empty(value):
                # A cilium with an empty background ring still reports its raw
                # grown-region total, pixel counts and edge fractions; only its
                # subtracted values are blank under the failed status.
                status, reason = "ok", None
            if status == "ok" and _is_empty(value):
                continue
            if status != "ok":
                reason = _required_status_reason(
                    status=status,
                    reason=reason,
                    source_table=PER_CILIUM_CSV,
                    source_column=column,
                )
            rows.append(
                {
                    "measurement_run_id": measurement_run_id,
                    "sample_id": row.get("sample_id"),
                    "object_type": "cilium",
                    "object_id": cilium_id,
                    "object_id_namespace": cilium_namespace,
                    "compartment_id": "cilium_mask",
                    "channel_index": row.get("image_channel_index"),
                    "channel_marker_id": row.get("image_channel_marker_id"),
                    "measurement_id": mapping.measurement_id,
                    "axis_name": None,
                    "axis_value": None,
                    "axis_unit": None,
                    "bin_index": None,
                    "coordinate_frame": None,
                    "value": value if status == "ok" else None,
                    "unit": mapping.unit,
                    "status": status,
                    "status_reason": reason,
                    "source_table": PER_CILIUM_CSV,
                    "source_column": column,
                }
            )

    for row in profile_rows:
        measurement_id = str(row.get("measurement_id") or "")
        if _is_empty(row.get("value")):
            # A bin holding no pixel has no mean; the profile table leaves the
            # cell blank and the long table writes no measured value for it.
            continue
        source_row = per_cilium_by_id.get(int(row["cilium_id"]), {})
        uses_image_channel = measurement_id in _PROFILE_IMAGE_CHANNEL_MEASUREMENTS
        # A declared channel-role row names its own source channel (marker_id on
        # the row, plus the channel index the orchestrator stamped). The cilium's
        # own profile rows carry no stamped channel_index, so they resolve to the
        # per-cilium image channel.
        if "channel_index" in row:
            channel_index = row.get("channel_index") if uses_image_channel else None
            channel_marker_id = row.get("marker_id") if uses_image_channel else None
        else:
            channel_index = (
                source_row.get("image_channel_index") if uses_image_channel else None
            )
            channel_marker_id = (
                source_row.get("image_channel_marker_id") if uses_image_channel else None
            )
        rows.append(
            {
                "measurement_run_id": measurement_run_id,
                "sample_id": row.get("sample_id"),
                "object_type": "cilium",
                "object_id": row.get("cilium_id"),
                "object_id_namespace": cilium_namespace,
                "compartment_id": "cilium_centerline",
                "channel_index": channel_index,
                "channel_marker_id": channel_marker_id,
                "measurement_id": measurement_id,
                "axis_name": "arclength",
                "axis_value": row.get("arclength_um"),
                "axis_unit": "micrometer",
                "bin_index": None,
                "coordinate_frame": "cilium_centerline",
                "value": row.get("value"),
                "unit": _unit_for_profile_measurement(measurement_id),
                "status": "ok",
                "status_reason": None,
                "source_table": PER_CILIUM_PROFILES_CSV,
                "source_column": "value",
            }
        )

    nucleus_namespace = _nucleus_id_namespace(package)
    for row in per_nucleus_rows:
        for column in _nucleus_measurement_columns():
            if column not in row:
                continue
            status, reason = _nucleus_measurement_status(row, column)
            value = row.get(column)
            if status == "ok" and _is_empty(value):
                continue
            if status != "ok":
                reason = _required_status_reason(
                    status=status,
                    reason=reason,
                    source_table=PER_NUCLEUS_CSV,
                    source_column=column,
                )
            rows.append(
                {
                    "measurement_run_id": measurement_run_id,
                    "sample_id": row.get("sample_id"),
                    "object_type": "nucleus",
                    "object_id": row.get("nucleus_id"),
                    "object_id_namespace": nucleus_namespace,
                    "compartment_id": "nucleus_mask",
                    "channel_index": row.get("nucleus_dapi_channel_index"),
                    "channel_marker_id": row.get("nucleus_dapi_channel_marker_id"),
                    "measurement_id": column,
                    "axis_name": None,
                    "axis_value": None,
                    "axis_unit": None,
                    "bin_index": None,
                    "coordinate_frame": None,
                    "value": value if status == "ok" else None,
                    "unit": _unit_for_column(column),
                    "status": status,
                    "status_reason": reason,
                    "source_table": PER_NUCLEUS_CSV,
                    "source_column": column,
                }
            )
    return rows


def _select_cilium_scalar_migration(
    row: Mapping[str, object],
    column: str,
    candidates: tuple[ScalarMigration, ...],
) -> ScalarMigration | None:
    """Choose which quantity a column shared by several estimators belongs to.

    With a value present, the first candidate whose status is ``ok``; else
    the last candidate with a non-``ok`` status; else the first candidate.
    """
    if not candidates:
        return None
    value = row.get(column)
    if not _is_empty(value):
        for mapping in candidates:
            if (_row_text(row.get(mapping.status_column)) or "ok") == "ok":
                return mapping
    for mapping in reversed(candidates):
        if (_row_text(row.get(mapping.status_column)) or "ok") != "ok":
            return mapping
    return candidates[0]


def _quality_control_rows(
    long_rows: Iterable[Mapping[str, object]],
) -> Iterable[dict[str, object]]:
    for row in long_rows:
        if row.get("status") == "ok":
            continue
        yield {
            "measurement_run_id": row.get("measurement_run_id"),
            "sample_id": row.get("sample_id"),
            "object_type": row.get("object_type"),
            "object_id": row.get("object_id"),
            "object_id_namespace": row.get("object_id_namespace"),
            "measurement_id": row.get("measurement_id"),
            "status": row.get("status"),
            "reason": row.get("status_reason"),
            "source_table": row.get("source_table"),
            "source_column": row.get("source_column"),
        }


def _nucleus_measurement_columns() -> tuple[str, ...]:
    excluded = {
        "sample_id",
        "nucleus_id",
        "annotator",
        "slide_id",
        "pixel_size_um",
        "pixel_size_um_source",
        "image_sha256",
        "primary_mask_schema",
        "primary_mask_sha256",
        "nucleus_label_mask_sha256",
        "nucleus_label_mask_source",
        "nucleus_geometry_mask_sha256",
        "nucleus_geometry_mask_source",
        "nucleus_measurement_contract_id",
        "nucleus_measurement_contract_version",
        "tool_version",
        "timestamp_utc",
        "nucleus_dapi_status",
        "nucleus_dapi_error",
        "nucleus_dapi_channel_index",
        "nucleus_dapi_channel_marker_id",
        "parent_links_complete",
        "ciliation_state",
    }
    return tuple(column for column in CORE_PER_NUCLEUS_COLUMNS if column not in excluded)


def _nucleus_measurement_status(
    row: Mapping[str, object],
    column: str,
) -> tuple[str, str | None]:
    if column in {
        "integrated_dapi_au",
        "nucleus_mean_dapi_au",
        "dapi_cv_within_nucleus",
    }:
        status = _row_text(row.get("nucleus_dapi_status")) or "ok"
        reason = _row_text(row.get("nucleus_dapi_error"))
        return status, reason
    return "ok", None


def _reject_conflicting_run_ids(
    measurement_run_id: str,
    rows: Iterable[Mapping[str, object]],
) -> None:
    for row in rows:
        row_run_id = row.get("measurement_run_id")
        if _is_empty(row_run_id):
            continue
        if row_run_id != measurement_run_id:
            raise ValueError(
                "measurement_run_id conflict between graph run "
                f"{measurement_run_id!r} and row {row_run_id!r}"
            )


def _source_fingerprint_fields(package: SamplePackage) -> dict[str, object]:
    return {
        "sample_package_fingerprint": package.fingerprint(),
        "sample_payload_fingerprint": package.payload_fingerprint,
    }


def _cilium_id_namespace(package: SamplePackage) -> str:
    return "cilium_object_id" if package.cilium_objects else "cilium_label_id"


def _nucleus_id_namespace(package: SamplePackage) -> str:
    return "nucleus_object_id" if package.nucleus_objects else "nucleus_label_id"


def _nucleus_label_mask_sha256(package: SamplePackage) -> str | None:
    entry = package.companion_masks.get("nucleus")
    if entry is None:
        return package.mask_sha256 if package.mask_schema == "nucleus-instance" else None
    return entry.sha256


def _parent_link_review_status(assignment_source: str) -> str:
    if assignment_source in REVIEWED_ASSIGNMENT_SOURCES:
        return "reviewed"
    if assignment_source in MACHINE_PARENT_ASSIGNMENT_SOURCES:
        return "machine_suggested"
    return "unreviewed"


def _optional_int(value: object) -> int | None:
    if _is_empty(value):
        return None
    return int(value)


def _row_text(value: object) -> str | None:
    if _is_empty(value):
        return None
    return str(value)


def _required_status_reason(
    *,
    status: str,
    reason: str | None,
    source_table: str,
    source_column: str,
) -> str | None:
    if reason:
        return reason
    if status not in {"failed_input", "failed_computation", "ambiguous"}:
        return None
    raise ValueError(
        f"{source_table} column {source_column!r} has non-ok status {status!r} "
        "without a status reason"
    )


def _is_empty(value: object) -> bool:
    return value is None or value == ""


# Columns whose unit the suffix rules below would get wrong, or cannot see.
# The suffix rules read the *last* suffix only, so a column naming a product
# of two units, or carrying its unit mid-name, has to say so here.
_EXPLICIT_UNITS = {
    "curvature_sign_changes": "count",
    "n_peaks": "count",
    "local_background_n_pixels_sampled": "count",
    "width_constriction_count": "count",
    "width_bulge_count": "count",
    # An intensity integrated over arclength is arbitrary units times
    # micrometres. The trailing "_um" would otherwise resolve it to a plain
    # length, which is the silent unit error the column's own "_au_um" name
    # was chosen to prevent.
    "integrated_intensity_on_centerline_au_um": "arbitrary_unit_micrometer",
    # A first moment of intensity along the centerline, in micrometres from
    # the base. The unit sits mid-name, so no suffix rule matches it and it
    # would otherwise fall through to dimensionless.
    "intensity_first_moment_um_from_base": "micrometer",
    # A background-subtracted total per micrometre of cilium length is
    # arbitrary units per micrometre; the trailing "_per_um" alone would read
    # it as an inverse length.
    "total_intensity_subtracted_per_um_au_per_um": "arbitrary_unit_per_micrometer",
}

_PROFILE_MEASUREMENT_UNITS = {
    "curvature_per_um": "per_micrometer",
    "intensity_au": "arbitrary_unit",
    "tangent_row": "dimensionless",
    "tangent_col": "dimensionless",
    "width_along_arclength": "micrometer",
}

# Profile measurements read from one channel's pixels: the intensity samples
# along the centerline and the grown region binned base to tip.
_PROFILE_IMAGE_CHANNEL_MEASUREMENTS = frozenset(
    {"intensity_au", *BINNED_PROFILE_MEASUREMENT_IDS}
)


def _unit_for_profile_measurement(measurement_id: str) -> str:
    return _PROFILE_MEASUREMENT_UNITS.get(measurement_id, _unit_for_column(measurement_id))


def _unit_for_column(column: str) -> str:
    if column in _EXPLICIT_UNITS:
        return _EXPLICIT_UNITS[column]
    if column.endswith("_um2"):
        return "square_micrometer"
    if column.endswith("_per_um"):
        return "per_micrometer"
    if column.endswith("_um"):
        return "micrometer"
    if column.endswith("_px"):
        return "pixel"
    if column.endswith("_au"):
        return "arbitrary_unit"
    if column.endswith("_deg"):
        return "degree"
    if column.endswith("_rad"):
        return "radian"
    if column.endswith("_count") or column.startswith("n_"):
        return "count"
    return "dimensionless"
