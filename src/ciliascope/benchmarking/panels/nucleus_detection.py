"""Benchmark nucleus detection panel over persisted instance predictions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.detection_rates import detection_rates
from ciliascope.benchmarking.metrics.matching import hungarian_instance_matches
from ciliascope.data.labels import label_ids
from ciliascope.benchmarking.metrics.nucleus_average_precision import nucleus_average_precision

from .base import PanelEvaluation


@dataclass(frozen=True)
class NucleusDetectionField:
    """One field for nucleus detection evaluation with co-registered ``int32`` masks and
    non-empty ``annotator``.

    Raises ``ValueError`` on shape mismatch or blank ``annotator``.
    """

    sample_id: str
    predicted_instances: np.ndarray
    annotated_instances: np.ndarray
    annotator: str = ""

    def __post_init__(self) -> None:
        predicted = np.asarray(self.predicted_instances)
        annotated = np.asarray(self.annotated_instances)
        annotator = str(self.annotator).strip()
        if predicted.shape != annotated.shape:
            raise ValueError(
                "predicted_instances and annotated_instances must have the same shape, got "
                f"{predicted.shape!r} and {annotated.shape!r}"
            )
        if not annotator:
            raise ValueError("annotator must be a non-empty string")
        object.__setattr__(self, "predicted_instances", predicted.astype(np.int32, copy=False))
        object.__setattr__(self, "annotated_instances", annotated.astype(np.int32, copy=False))
        object.__setattr__(self, "annotator", annotator)


@dataclass(frozen=True)
class NucleusDetectionResult(PanelEvaluation):
    """Aggregate nucleus detection metrics plus per-field/threshold ``fov_metric_rows``
    and ``match_rows`` at ``count_threshold``.
    """

    fov_metric_rows: tuple[dict[str, object], ...] = ()
    match_rows: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "fov_metric_rows", tuple(dict(row) for row in self.fov_metric_rows))
        object.__setattr__(self, "match_rows", tuple(dict(row) for row in self.match_rows))


@dataclass(frozen=True, kw_only=True)
class NucleusDetectionPanel:
    """Compare Cellpose AP including 0.5 and 0.75 with Hungarian counts at IoU 0.5
    (absolute tolerance 1e−9).
    """

    stable_id: str = "nucleus_detection"
    requires_measurement_profile: bool = False
    ap_thresholds: tuple[float, ...] = tuple(round(0.5 + (0.05 * i), 2) for i in range(10))
    count_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not math.isclose(float(self.count_threshold), 0.5, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "nucleus_detection count_threshold must be 0.5 because the published "
                "metric ids are fixed at iou50"
            )

    def evaluate(self, fields: Sequence[NucleusDetectionField]) -> NucleusDetectionResult:
        """Evaluate Cellpose AP across ``fields`` and Hungarian detection rates/ledgers
        at ``count_threshold``. Per-field AP is ``TP / (TP + FP + FN)`` (``NaN`` if
        zero denominator). Pooled rates use ``detection_rates`` with undefined
        precision/recall as ``NaN``. Raises ``ValueError`` if ``fields`` is empty or
        0.5/0.75 is missing.
        """
        if not fields:
            raise ValueError("fields must be non-empty")

        predicted_masks = [field.predicted_instances for field in fields]
        annotated_masks = [field.annotated_instances for field in fields]
        ap_result = nucleus_average_precision(
            annotated_masks,
            predicted_masks,
            thresholds=self.ap_thresholds,
        )

        fov_metric_rows: list[dict[str, object]] = []
        match_rows: list[dict[str, object]] = []
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_predictions = 0
        total_references = 0
        for field in fields:
            total_predictions += len(label_ids(field.predicted_instances))
            total_references += len(label_ids(field.annotated_instances))
            for threshold in self.ap_thresholds:
                matching = hungarian_instance_matches(
                    field.predicted_instances,
                    field.annotated_instances,
                    iou_threshold=float(threshold),
                )
                tp = matching.n_matched
                fp = len(matching.unmatched_predictions)
                fn = len(matching.unmatched_annotations)
                denominator = tp + fp + fn
                fov_metric_rows.append(
                    {
                        "sample_id": field.sample_id,
                        "annotator": field.annotator,
                        "threshold": float(threshold),
                        "true_positives": tp,
                        "false_positives": fp,
                        "false_negatives": fn,
                        "average_precision": (tp / denominator) if denominator else float("nan"),
                    }
                )
            counting = hungarian_instance_matches(
                field.predicted_instances,
                field.annotated_instances,
                iou_threshold=float(self.count_threshold),
            )
            total_tp += counting.n_matched
            total_fp += len(counting.unmatched_predictions)
            total_fn += len(counting.unmatched_annotations)
            for prediction_id, annotation_id, iou in counting.pairs:
                match_rows.append(
                    {
                        "sample_id": field.sample_id,
                        "annotator": field.annotator,
                        "status": "matched",
                        "prediction_id": prediction_id,
                        "annotation_id": annotation_id,
                        "iou": iou,
                    }
                )
            for prediction_id in counting.unmatched_predictions:
                match_rows.append(
                    {
                        "sample_id": field.sample_id,
                        "annotator": field.annotator,
                        "status": "unmatched_prediction",
                        "prediction_id": prediction_id,
                        "annotation_id": None,
                        "iou": None,
                    }
                )
            for annotation_id in counting.unmatched_annotations:
                match_rows.append(
                    {
                        "sample_id": field.sample_id,
                        "annotator": field.annotator,
                        "status": "unmatched_annotation",
                        "prediction_id": None,
                        "annotation_id": annotation_id,
                        "iou": None,
                    }
                )

        rates = detection_rates(total_tp, total_fp, total_fn)
        metrics = {
            "val_ap50": float(ap_result.ap_50),
            "val_ap75": float(ap_result.ap_75),
            "val_ap50_95": float(ap_result.ap_50_95),
            "val_instance_precision_iou50": rates.precision_or_nan(),
            "val_instance_recall_iou50": rates.recall_or_nan(),
            "val_instance_f1_iou50": rates.f1,
            "val_true_positives_iou50": float(total_tp),
            "val_false_positives_iou50": float(total_fp),
            "val_false_negatives_iou50": float(total_fn),
            "val_predicted_instances": float(total_predictions),
            "val_reference_instances": float(total_references),
        }
        statuses = {
            "val_instance_precision_iou50": rates.precision_status,
            "val_instance_recall_iou50": rates.recall_status,
            "val_instance_f1_iou50": rates.f1_status,
        }
        return NucleusDetectionResult(
            metrics=metrics,
            statuses=statuses,
            fov_metric_rows=tuple(fov_metric_rows),
            match_rows=tuple(match_rows),
        )
