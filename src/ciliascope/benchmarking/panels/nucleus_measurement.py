"""Benchmark nucleus measurement agreement over persisted instance predictions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

import ciliascope.numerics
from ciliascope.analysis.statistics.correlations import pearson_correlation
from ciliascope.contracts.validators import require_sha256
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    NucleusDapiSource,
)
from ciliascope.data.labels import label_ids
from ciliascope.hashing import hash_sample_array
from ciliascope.measurement.nucleus_rows import _nucleus_dapi_values
from ciliascope.numerics.nucleus.geometry import nucleus_object_features
from ciliascope.code_identity import compute_source_tree_sha256

from ciliascope.benchmarking.metrics.matching import hungarian_instance_matches
from .base import PanelEvaluation

MEASUREMENT_IOU_THRESHOLDS = (0.3, 0.5)

SCALAR_MEASUREMENT_IDS = (
    "nucleus_visible_area_px",
    "nucleus_visible_area_um2",
    "nucleus_eccentricity",
    "nucleus_solidity",
    "nucleus_centroid_row_px",
    "nucleus_centroid_col_px",
    "nucleus_nearest_neighbour_distance_um",
    "integrated_dapi_au",
    "nucleus_mean_dapi_au",
    "dapi_cv_within_nucleus",
)

EDGE_MEASUREMENT_IDS = (
    "nucleus_touches_image_edge",
    "nucleus_touches_top_edge",
    "nucleus_touches_bottom_edge",
    "nucleus_touches_left_edge",
    "nucleus_touches_right_edge",
)

INSTANCE_MEASUREMENT_COLUMNS = (
    "sample_id",
    "annotator",
    "instance_role",
    "instance_id",
    "pixel_size_um",
    "array_sha256",
    "nucleus_measurement_contract_id",
    "nucleus_measurement_contract_version",
    *SCALAR_MEASUREMENT_IDS[:6],
    "nucleus_nearest_neighbour_distance_um",
    *EDGE_MEASUREMENT_IDS,
    "nucleus_dapi_status",
    "nucleus_dapi_error",
    "nucleus_dapi_channel_index",
    "nucleus_dapi_channel_marker_id",
    *SCALAR_MEASUREMENT_IDS[7:],
)

MATCHED_EDGE_PAIR_COLUMNS = (
    "iou_threshold",
    "sample_id",
    "annotator",
    "prediction_id",
    "annotation_id",
    "iou",
    "measurement_id",
    "predicted_value",
    "reference_value",
    "agreement_status",
)

EDGE_SUMMARY_COLUMNS = (
    "scope",
    "annotator",
    "iou_threshold",
    "measurement_id",
    "total_fovs",
    "reference_positive_fovs",
    "estimable_fovs",
    "zero_match_fovs",
    "matched_pairs",
    "comparable_pairs",
    "agreeing_pairs",
    "agreement_fraction",
    "estimand_status",
)

# Unseen-annotator comparisons use the frozen 0.4.0 row schema. These rows
# omit the additional columns of contracts 0.5.0 and 0.6.0.
BENCHMARK_NUCLEUS_MEASUREMENT_CONTRACT_VERSION = "0.4.0"


def current_nucleus_measurement_identity() -> dict[str, object]:
    """Return contract ID/version, ``ciliascope.numerics`` source SHA-256
    (LF-normalized), and ``numba`` version.
    """

    numerics_root = Path(ciliascope.numerics.__file__).resolve().parent
    return {
        "measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
        "measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
        "numerical_owner": "ciliascope.numerics",
        "ciliascope_numerics_sha256": compute_source_tree_sha256(numerics_root),
        "numba_version": version("numba"),
    }


def measure_nucleus_label_image(
    *,
    sample_id: str,
    annotator: str,
    instance_role: str,
    labels: np.ndarray,
    pixel_size_um: float,
    array_sha256: str,
    dapi_source: NucleusDapiSource,
    contract_version: str = NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
) -> tuple[dict[str, object], ...]:
    """Measure geometry, edge-contact, and DAPI scalars for every nucleus in a verified
    2-D label image.

    Requires ``instance_role`` in ``{"prediction", "reference"}``, non-empty
    ``sample_id``/``annotator``/``contract_version``, nonnegative 2-D integer
    ``labels``, finite positive ``pixel_size_um`` (µm/px), and matching
    ``array_sha256``. Raises ``ValueError`` on invalid input or ``RuntimeError`` on
    schema drift.
    """

    if instance_role not in {"prediction", "reference"}:
        raise ValueError("instance_role must be 'prediction' or 'reference'")
    sample = str(sample_id).strip()
    author = str(annotator).strip()
    if not sample or not author:
        raise ValueError("sample_id and annotator must be populated")
    array = np.asarray(labels)
    if array.ndim != 2 or array.dtype.kind not in "iu" or np.any(array < 0):
        raise ValueError("labels must be a non-negative 2-D integer array")
    size_um = float(pixel_size_um)
    if not np.isfinite(size_um) or size_um <= 0.0:
        raise ValueError("pixel_size_um must be positive and finite")
    require_sha256(array_sha256, "array_sha256")
    if hash_sample_array(array) != array_sha256:
        raise ValueError("array_sha256 differs from the measured label array")
    contract_text = str(contract_version).strip()
    if not contract_text:
        raise ValueError("contract_version must be populated")

    features: tuple[Mapping[str, object], ...] = tuple(
        nucleus_object_features(np.ascontiguousarray(array, dtype=np.int64), size_um)
    )
    rows: list[dict[str, object]] = []
    for feature in features:
        instance_id = int(feature["label"])
        dapi = _nucleus_dapi_values(dapi_source, array == instance_id)
        row = {
            "sample_id": sample,
            "annotator": author,
            "instance_role": instance_role,
            "instance_id": instance_id,
            "pixel_size_um": size_um,
            "array_sha256": array_sha256,
            "nucleus_measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
            "nucleus_measurement_contract_version": contract_text,
            "nucleus_visible_area_px": feature["visible_area_px"],
            "nucleus_visible_area_um2": feature["visible_area_um2"],
            "nucleus_eccentricity": feature["eccentricity"],
            "nucleus_solidity": feature["solidity"],
            "nucleus_centroid_row_px": feature["centroid_row_px"],
            "nucleus_centroid_col_px": feature["centroid_col_px"],
            "nucleus_nearest_neighbour_distance_um": feature["nearest_neighbour_distance_um"],
            "nucleus_touches_image_edge": feature["touches_image_edge"],
            "nucleus_touches_top_edge": feature["touches_top_edge"],
            "nucleus_touches_bottom_edge": feature["touches_bottom_edge"],
            "nucleus_touches_left_edge": feature["touches_left_edge"],
            "nucleus_touches_right_edge": feature["touches_right_edge"],
            "nucleus_dapi_status": dapi["nucleus_dapi_status"],
            "nucleus_dapi_error": dapi["nucleus_dapi_error"],
            "nucleus_dapi_channel_index": dapi["nucleus_dapi_channel_index"],
            "nucleus_dapi_channel_marker_id": dapi["nucleus_dapi_channel_marker_id"],
            "integrated_dapi_au": dapi["integrated_dapi_au"],
            "nucleus_mean_dapi_au": dapi["nucleus_mean_dapi_au"],
            "dapi_cv_within_nucleus": dapi["dapi_cv_within_nucleus"],
        }
        if tuple(row) != INSTANCE_MEASUREMENT_COLUMNS:
            raise RuntimeError("instance measurement row drifted from its schema")
        rows.append(row)
    return tuple(rows)


def _measurement_rows_by_id(
    rows: Sequence[Mapping[str, object]],
    *,
    role: str,
    expected_ids: Sequence[int],
) -> dict[int, Mapping[str, object]]:
    indexed: dict[int, Mapping[str, object]] = {}
    for row in rows:
        if tuple(row) != INSTANCE_MEASUREMENT_COLUMNS:
            raise ValueError("instance measurement row has an unexpected schema")
        if row["instance_role"] != role:
            raise ValueError(f"{role} measurement ledger contains the wrong role")
        instance_id = int(row["instance_id"])
        if instance_id in indexed:
            raise ValueError(f"duplicate {role} measurement instance id {instance_id}")
        indexed[instance_id] = row
    if tuple(sorted(indexed)) != tuple(sorted(int(item) for item in expected_ids)):
        raise ValueError(f"{role} measurement ledger does not cover every instance")
    return indexed


def _measurement_error_text(
    predicted: Mapping[str, object],
    reference: Mapping[str, object],
    measurement_id: str,
) -> str:
    messages: list[str] = []
    if measurement_id in {"integrated_dapi_au", "nucleus_mean_dapi_au", "dapi_cv_within_nucleus"}:
        for row in (predicted, reference):
            raw = row.get("nucleus_dapi_error")
            if raw is not None and str(raw).strip() and str(raw) not in messages:
                messages.append(str(raw))
    if not messages:
        messages.append(f"{measurement_id} is unavailable for one or both instances")
    return "; ".join(messages)


def _measurement_status(
    predicted: Mapping[str, object],
    reference: Mapping[str, object],
    measurement_id: str,
) -> tuple[str, str | None]:
    if predicted[measurement_id] is not None and reference[measurement_id] is not None:
        return "estimable", None
    if measurement_id == "nucleus_nearest_neighbour_distance_um":
        return (
            "not_applicable",
            "nearest-neighbour distance requires at least two nuclei in each label image",
        )
    if measurement_id in {"integrated_dapi_au", "nucleus_mean_dapi_au", "dapi_cv_within_nucleus"}:
        statuses = {str(predicted["nucleus_dapi_status"]), str(reference["nucleus_dapi_status"])}
        error = _measurement_error_text(predicted, reference, measurement_id)
        if "failed_computation" in statuses:
            return "not_estimable_computation_failure", error
        if statuses & {"failed_input", "ambiguous"}:
            return "not_estimable_input_failure", error
        if statuses & {"absent", "not_available"}:
            return "not_available", error
        if measurement_id == "dapi_cv_within_nucleus" and statuses == {"ok"}:
            return "not_applicable", "DAPI CV is undefined when mean DAPI is not positive"
        return "not_estimable_computation_failure", error
    return (
        "not_estimable_computation_failure",
        _measurement_error_text(predicted, reference, measurement_id),
    )


def build_measurement_agreement_rows(
    *,
    sample_id: str,
    annotator: str,
    predicted_instances: np.ndarray,
    annotated_instances: np.ndarray,
    prediction_measurements: Sequence[Mapping[str, object]],
    reference_measurements: Sequence[Mapping[str, object]],
    thresholds: Sequence[float] = MEASUREMENT_IOU_THRESHOLDS,
) -> tuple[
    tuple[dict[str, object], ...],
    tuple[dict[str, object], ...],
    tuple[dict[str, object], ...],
]:
    """Build matched scalar pair, per-field summary, and edge-contact agreement rows at
    ``thresholds == (0.3, 0.5)``.

    Uses Hungarian matching and signed error ``predicted - reference``. Field MAE,
    RMSE, and signed mean require at least one match and all matched pairs estimable
    for the quantity (else ``None``). Raises ``ValueError`` on wrong thresholds,
    schema/role mismatch, incomplete/duplicate IDs, or non-finite estimable values.
    """

    frozen_thresholds = tuple(float(value) for value in thresholds)
    if frozen_thresholds != MEASUREMENT_IOU_THRESHOLDS:
        raise ValueError("measurement agreement thresholds must be exactly 0.3 and 0.5")
    prediction_ids = label_ids(np.asarray(predicted_instances))
    annotation_ids = label_ids(np.asarray(annotated_instances))
    predictions = _measurement_rows_by_id(
        prediction_measurements,
        role="prediction",
        expected_ids=prediction_ids,
    )
    references = _measurement_rows_by_id(
        reference_measurements,
        role="reference",
        expected_ids=annotation_ids,
    )
    pair_rows: list[dict[str, object]] = []
    fov_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    for threshold in frozen_thresholds:
        matching = hungarian_instance_matches(
            np.asarray(predicted_instances),
            np.asarray(annotated_instances),
            iou_threshold=threshold,
        )
        scalar_by_measurement: dict[str, list[dict[str, object]]] = {
            measurement_id: [] for measurement_id in SCALAR_MEASUREMENT_IDS
        }
        for prediction_id, annotation_id, iou in matching.pairs:
            predicted = predictions[prediction_id]
            reference = references[annotation_id]
            for measurement_id in SCALAR_MEASUREMENT_IDS:
                raw_predicted = predicted[measurement_id]
                raw_reference = reference[measurement_id]
                measurement_status, error_text = _measurement_status(
                    predicted,
                    reference,
                    measurement_id,
                )
                measurable = measurement_status == "estimable"
                if measurable:
                    predicted_value = float(raw_predicted)
                    reference_value = float(raw_reference)
                    if not math.isfinite(predicted_value) or not math.isfinite(reference_value):
                        raise ValueError(f"{measurement_id} must be finite when marked available")
                    signed_error = predicted_value - reference_value
                else:
                    predicted_value = float(raw_predicted) if raw_predicted is not None else None
                    reference_value = float(raw_reference) if raw_reference is not None else None
                    signed_error = None
                row = {
                    "iou_threshold": threshold,
                    "sample_id": sample_id,
                    "annotator": annotator,
                    "prediction_id": prediction_id,
                    "annotation_id": annotation_id,
                    "iou": iou,
                    "measurement_id": measurement_id,
                    "predicted_value": predicted_value,
                    "reference_value": reference_value,
                    "signed_error": signed_error,
                    "absolute_error": abs(signed_error) if signed_error is not None else None,
                    "squared_error": (
                        signed_error * signed_error if signed_error is not None else None
                    ),
                    "measurement_status": measurement_status,
                    "measurement_error": error_text,
                }
                pair_rows.append(row)
                scalar_by_measurement[measurement_id].append(row)
            for measurement_id in EDGE_MEASUREMENT_IDS:
                raw_predicted = predicted[measurement_id]
                raw_reference = reference[measurement_id]
                comparable = raw_predicted is not None and raw_reference is not None
                predicted_value = bool(raw_predicted) if comparable else None
                reference_value = bool(raw_reference) if comparable else None
                edge_rows.append(
                    {
                        "iou_threshold": threshold,
                        "sample_id": sample_id,
                        "annotator": annotator,
                        "prediction_id": prediction_id,
                        "annotation_id": annotation_id,
                        "iou": iou,
                        "measurement_id": measurement_id,
                        "predicted_value": predicted_value,
                        "reference_value": reference_value,
                        "agreement_status": (
                            "not_comparable"
                            if not comparable
                            else ("agree" if predicted_value == reference_value else "disagree")
                        ),
                    }
                )
        for measurement_id in SCALAR_MEASUREMENT_IDS:
            selected = scalar_by_measurement[measurement_id]
            measurable_rows = [
                row for row in selected if row["measurement_status"] == "estimable"
            ]
            if not annotation_ids:
                status = "not_applicable_no_annotations"
            elif not matching.pairs:
                status = "not_estimable_zero_matches"
            elif len(measurable_rows) != len(matching.pairs):
                pair_states = {str(row["measurement_status"]) for row in selected}
                if "not_estimable_computation_failure" in pair_states:
                    status = "not_estimable_computation_failure"
                elif "not_estimable_input_failure" in pair_states:
                    status = "not_estimable_input_failure"
                elif "not_available" in pair_states:
                    status = "not_available_measurement"
                else:
                    status = "not_applicable_measurement"
            else:
                status = "estimable"
            errors = [float(row["signed_error"]) for row in measurable_rows]
            fov_rows.append(
                {
                    "iou_threshold": threshold,
                    "sample_id": sample_id,
                    "annotator": annotator,
                    "measurement_id": measurement_id,
                    "reference_instances": len(annotation_ids),
                    "predicted_instances": len(prediction_ids),
                    "matched_pairs": len(matching.pairs),
                    "measurable_pairs": len(measurable_rows),
                    "unmatched_predictions": len(matching.unmatched_predictions),
                    "unmatched_annotations": len(matching.unmatched_annotations),
                    "fov_mean_absolute_error": (
                        float(np.mean(np.abs(errors))) if status == "estimable" else None
                    ),
                    "fov_root_mean_squared_error": (
                        float(np.sqrt(np.mean(np.square(errors)))) if status == "estimable" else None
                    ),
                    "fov_signed_mean_error": (
                        float(np.mean(errors)) if status == "estimable" else None
                    ),
                    "estimand_status": status,
                }
            )
    return tuple(pair_rows), tuple(fov_rows), tuple(edge_rows)


def _correlation_summary(
    *,
    measurement_id: str,
    measurable_pairs: Sequence[Mapping[str, object]],
) -> tuple[str, float | None, float | None]:
    if not measurable_pairs:
        return "not_estimable_no_measurable_pairs", None, None
    if len(measurable_pairs) < 3:
        return "not_estimable_too_few_pairs", None, None
    x = [float(row["predicted_value"]) for row in measurable_pairs]
    y = [float(row["reference_value"]) for row in measurable_pairs]
    try:
        result = pearson_correlation(measurement_id, measurement_id, x, y)
    except ValueError as exc:
        if "variation" in str(exc):
            return "not_estimable_constant_series", None, None
        raise
    return "estimable", float(result.statistic), float(result.p_value)


def _scalar_summaries_for_scope(
    *,
    scope: str,
    annotator: str,
    fov_rows: Sequence[Mapping[str, object]],
    pair_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for threshold in MEASUREMENT_IOU_THRESHOLDS:
        for measurement_id in SCALAR_MEASUREMENT_IDS:
            selected_fovs = [
                row
                for row in fov_rows
                if float(row["iou_threshold"]) == threshold and row["measurement_id"] == measurement_id
            ]
            selected_pairs = [
                row
                for row in pair_rows
                if float(row["iou_threshold"]) == threshold and row["measurement_id"] == measurement_id
            ]
            estimable_fovs = [row for row in selected_fovs if row["estimand_status"] == "estimable"]
            measurable_pairs = [
                row for row in selected_pairs if row["measurement_status"] == "estimable"
            ]
            reference_positive = sum(int(row["reference_instances"]) > 0 for row in selected_fovs)
            if not estimable_fovs:
                estimand_status = "not_estimable_no_estimable_fovs"
            elif len(estimable_fovs) == reference_positive:
                estimand_status = "estimable_complete_fov_coverage"
            else:
                estimand_status = "estimable_incomplete_fov_coverage"
            if not measurable_pairs:
                pair_status = "not_estimable_no_measurable_pairs"
            elif len(measurable_pairs) == len(selected_pairs):
                pair_status = "estimable_complete_pair_coverage"
            else:
                pair_status = "estimable_incomplete_pair_coverage"
            correlation_status, pearson_r, pearson_p_value = _correlation_summary(
                measurement_id=measurement_id,
                measurable_pairs=measurable_pairs,
            )
            fov_maes = [float(row["fov_mean_absolute_error"]) for row in estimable_fovs]
            squared = [float(row["squared_error"]) for row in measurable_pairs]
            signed = [float(row["signed_error"]) for row in measurable_pairs]
            summaries.append(
                {
                    "scope": scope,
                    "annotator": annotator,
                    "iou_threshold": threshold,
                    "measurement_id": measurement_id,
                    "total_fovs": len(selected_fovs),
                    "reference_positive_fovs": reference_positive,
                    "estimable_fovs": len(estimable_fovs),
                    "zero_match_fovs": sum(
                        row["estimand_status"] == "not_estimable_zero_matches"
                        for row in selected_fovs
                    ),
                    "not_applicable_fovs": sum(
                        row["estimand_status"] == "not_applicable_measurement"
                        for row in selected_fovs
                    ),
                    "not_available_fovs": sum(
                        row["estimand_status"] == "not_available_measurement"
                        for row in selected_fovs
                    ),
                    "input_failure_fovs": sum(
                        row["estimand_status"] == "not_estimable_input_failure"
                        for row in selected_fovs
                    ),
                    "computation_failure_fovs": sum(
                        row["estimand_status"] == "not_estimable_computation_failure"
                        for row in selected_fovs
                    ),
                    "estimand_status": estimand_status,
                    "matched_pair_summary_status": pair_status,
                    "matched_pair_correlation_status": correlation_status,
                    "matched_pair_pearson_r": pearson_r,
                    "matched_pair_pearson_p_value": pearson_p_value,
                    "fov_aggregated_mean_absolute_error": (
                        float(np.mean(fov_maes)) if fov_maes else None
                    ),
                    "matched_pair_root_mean_squared_error": (
                        float(np.sqrt(np.mean(squared))) if squared else None
                    ),
                    "matched_pair_signed_mean_error": (
                        float(np.mean(signed)) if signed else None
                    ),
                }
            )
    return summaries


def _edge_summaries_for_scope(
    *,
    scope: str,
    annotator: str,
    edge_rows: Sequence[Mapping[str, object]],
    fov_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for threshold in MEASUREMENT_IOU_THRESHOLDS:
        for measurement_id in EDGE_MEASUREMENT_IDS:
            selected = [
                row
                for row in edge_rows
                if float(row["iou_threshold"]) == threshold and row["measurement_id"] == measurement_id
            ]
            comparable = [row for row in selected if row["agreement_status"] != "not_comparable"]
            matching_fovs = [
                row
                for row in fov_rows
                if float(row["iou_threshold"]) == threshold
                and row["measurement_id"] == SCALAR_MEASUREMENT_IDS[0]
            ]
            reference_positive = sum(int(row["reference_instances"]) > 0 for row in matching_fovs)
            comparable_fov_keys = {
                (str(row["sample_id"]), str(row["annotator"])) for row in comparable
            }
            estimable_fovs = sum(
                (str(row["sample_id"]), str(row["annotator"])) in comparable_fov_keys
                for row in matching_fovs
            )
            agreeing = sum(row["agreement_status"] == "agree" for row in comparable)
            summaries.append(
                {
                    "scope": scope,
                    "annotator": annotator,
                    "iou_threshold": threshold,
                    "measurement_id": measurement_id,
                    "total_fovs": len(matching_fovs),
                    "reference_positive_fovs": reference_positive,
                    "estimable_fovs": estimable_fovs,
                    "zero_match_fovs": sum(
                        int(row["reference_instances"]) > 0 and int(row["matched_pairs"]) == 0
                        for row in matching_fovs
                    ),
                    "matched_pairs": len(selected),
                    "comparable_pairs": len(comparable),
                    "agreeing_pairs": agreeing,
                    "agreement_fraction": agreeing / len(comparable) if comparable else None,
                    "estimand_status": (
                        "not_estimable_no_comparable_pairs"
                        if not comparable
                        else (
                            "estimable_complete_fov_coverage"
                            if estimable_fovs == reference_positive
                            else "estimable_incomplete_fov_coverage"
                        )
                    ),
                }
            )
    return summaries


def summarize_measurement_agreement(
    *,
    fov_rows: Sequence[Mapping[str, object]],
    pair_rows: Sequence[Mapping[str, object]],
    edge_rows: Sequence[Mapping[str, object]],
    annotators: Sequence[str],
) -> tuple[
    tuple[dict[str, object], ...],
    tuple[dict[str, object], ...],
    tuple[dict[str, object], ...],
]:
    """Average field MAE across estimable fields. Pool pairs for RMSE, signed mean and
    Pearson correlation by annotator and overall. Correlation requires at least three
    pairs with variation in both series. Edge agreement is undefined without
    comparable pairs.
    """

    per_annotator: list[dict[str, object]] = []
    edge_summary: list[dict[str, object]] = []
    for raw_annotator in annotators:
        author = str(raw_annotator).strip()
        author_fovs = [row for row in fov_rows if row["annotator"] == author]
        author_pairs = [row for row in pair_rows if row["annotator"] == author]
        author_edges = [row for row in edge_rows if row["annotator"] == author]
        if not author or not author_fovs:
            raise ValueError(f"annotator {author!r} has no measurement FOV rows")
        per_annotator.extend(
            _scalar_summaries_for_scope(
                scope="annotator",
                annotator=author,
                fov_rows=author_fovs,
                pair_rows=author_pairs,
            )
        )
        edge_summary.extend(
            _edge_summaries_for_scope(
                scope="annotator",
                annotator=author,
                edge_rows=author_edges,
                fov_rows=author_fovs,
            )
        )
    pooled = _scalar_summaries_for_scope(
        scope="pooled",
        annotator="",
        fov_rows=fov_rows,
        pair_rows=pair_rows,
    )
    edge_summary.extend(
        _edge_summaries_for_scope(
            scope="pooled",
            annotator="",
            edge_rows=edge_rows,
            fov_rows=fov_rows,
        )
    )
    return tuple(per_annotator), tuple(pooled), tuple(edge_summary)


@dataclass(frozen=True)
class NucleusMeasurementField:
    """One field for nucleus measurement agreement with co-registered ``int32`` labels,
    finite positive ``pixel_size_um`` (µm/px), ``dapi_source``, and non-empty
    identifiers.

    Raises ``ValueError`` on blank identifiers, shape mismatch, or invalid pixel
    size.
    """

    sample_id: str
    annotator: str
    predicted_instances: np.ndarray
    annotated_instances: np.ndarray
    pixel_size_um: float
    dapi_source: NucleusDapiSource

    def __post_init__(self) -> None:
        sample_id = str(self.sample_id).strip()
        annotator = str(self.annotator).strip()
        predicted = np.asarray(self.predicted_instances)
        annotated = np.asarray(self.annotated_instances)
        pixel_size_um = float(self.pixel_size_um)
        if not sample_id or not annotator:
            raise ValueError("sample_id and annotator must be populated")
        if predicted.shape != annotated.shape:
            raise ValueError(
                "predicted_instances and annotated_instances must have the same shape, got "
                f"{predicted.shape!r} and {annotated.shape!r}"
            )
        if not np.isfinite(pixel_size_um) or pixel_size_um <= 0.0:
            raise ValueError("pixel_size_um must be positive and finite")
        object.__setattr__(self, "sample_id", sample_id)
        object.__setattr__(self, "annotator", annotator)
        object.__setattr__(self, "pixel_size_um", pixel_size_um)
        object.__setattr__(self, "predicted_instances", predicted.astype(np.int32, copy=False))
        object.__setattr__(self, "annotated_instances", annotated.astype(np.int32, copy=False))


@dataclass(frozen=True)
class NucleusMeasurementResult(PanelEvaluation):
    """Nucleus measurement agreement result holding instance, pair, FOV, per-annotator,
    and pooled summary rows.
    """

    instance_rows: tuple[dict[str, object], ...] = ()
    pair_rows: tuple[dict[str, object], ...] = ()
    fov_rows: tuple[dict[str, object], ...] = ()
    per_annotator_summary_rows: tuple[dict[str, object], ...] = ()
    pooled_summary_rows: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        for attribute in (
            "instance_rows",
            "pair_rows",
            "fov_rows",
            "per_annotator_summary_rows",
            "pooled_summary_rows",
        ):
            object.__setattr__(
                self,
                attribute,
                tuple(dict(row) for row in getattr(self, attribute)),
            )


@dataclass(frozen=True, kw_only=True)
class NucleusMeasurementPanel:
    """Benchmark panel for nucleus scalar measurement agreement at fixed
    ``match_thresholds == (0.3, 0.5)`` (raises ``ValueError`` otherwise).
    """

    stable_id: str = "nucleus_measurement"
    requires_measurement_profile: bool = False
    match_thresholds: tuple[float, ...] = MEASUREMENT_IOU_THRESHOLDS

    def __post_init__(self) -> None:
        if tuple(float(value) for value in self.match_thresholds) != MEASUREMENT_IOU_THRESHOLDS:
            raise ValueError("nucleus_measurement match_thresholds must be exactly (0.3, 0.5)")

    def evaluate(self, fields: Sequence[NucleusMeasurementField]) -> NucleusMeasurementResult:
        """Measure and compare predicted and annotated nuclei across ``fields`` under
        ``BENCHMARK_NUCLEUS_MEASUREMENT_CONTRACT_VERSION``.

        Raises ``ValueError`` if ``fields`` is empty or label validation fails.
        """
        if not fields:
            raise ValueError("fields must be non-empty")

        instance_rows: list[dict[str, object]] = []
        pair_rows: list[dict[str, object]] = []
        fov_rows: list[dict[str, object]] = []
        edge_rows: list[dict[str, object]] = []
        ordered_annotators = tuple(dict.fromkeys(field.annotator for field in fields))
        for field in fields:
            prediction_measurements = measure_nucleus_label_image(
                sample_id=field.sample_id,
                annotator=field.annotator,
                instance_role="prediction",
                labels=field.predicted_instances,
                pixel_size_um=field.pixel_size_um,
                array_sha256=hash_sample_array(field.predicted_instances),
                dapi_source=field.dapi_source,
                contract_version=BENCHMARK_NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
            )
            reference_measurements = measure_nucleus_label_image(
                sample_id=field.sample_id,
                annotator=field.annotator,
                instance_role="reference",
                labels=field.annotated_instances,
                pixel_size_um=field.pixel_size_um,
                array_sha256=hash_sample_array(field.annotated_instances),
                dapi_source=field.dapi_source,
                contract_version=BENCHMARK_NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
            )
            instance_rows.extend(prediction_measurements)
            instance_rows.extend(reference_measurements)
            sample_pairs, sample_fovs, sample_edges = build_measurement_agreement_rows(
                sample_id=field.sample_id,
                annotator=field.annotator,
                predicted_instances=field.predicted_instances,
                annotated_instances=field.annotated_instances,
                prediction_measurements=prediction_measurements,
                reference_measurements=reference_measurements,
                thresholds=self.match_thresholds,
            )
            pair_rows.extend(sample_pairs)
            fov_rows.extend(sample_fovs)
            edge_rows.extend(sample_edges)

        per_annotator, pooled, _edge_summary = summarize_measurement_agreement(
            fov_rows=fov_rows,
            pair_rows=pair_rows,
            edge_rows=edge_rows,
            annotators=ordered_annotators,
        )
        return NucleusMeasurementResult(
            metrics={},
            provenance={
                "measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
                "measurement_contract_version": (
                    BENCHMARK_NUCLEUS_MEASUREMENT_CONTRACT_VERSION
                ),
                "measurement_code_identity": current_nucleus_measurement_identity(),
            },
            instance_rows=tuple(instance_rows),
            pair_rows=tuple(pair_rows),
            fov_rows=tuple(fov_rows),
            per_annotator_summary_rows=tuple(per_annotator),
            pooled_summary_rows=tuple(pooled),
        )
