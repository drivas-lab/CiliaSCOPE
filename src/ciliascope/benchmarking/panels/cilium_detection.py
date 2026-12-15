"""Benchmark cilium detection panel over persisted instance predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.matching import (
    InstanceMasks,
    hungarian_instance_matches,
    instance_canvas_shape,
    instance_iou_matrix,
    instance_labels,
)
from ciliascope.benchmarking.metrics.cilium_instance_metrics import (
    average_precision_from_detections,
)
from ciliascope.benchmarking.metrics.detection_rates import detection_rates

from .base import PanelEvaluation, threshold_percent_suffix, threshold_suffix


def _scores_for_instances(
    predicted_instances: InstanceMasks, prediction_scores: Mapping[int, float] | None
) -> dict[int, float]:
    labels = instance_labels(predicted_instances)
    if prediction_scores is None:
        return {label: 1.0 for label in labels}
    return {label: float(prediction_scores.get(label, 0.0)) for label in labels}


def _ranked_detection_events(
    predicted_instances: InstanceMasks,
    annotated_instances: InstanceMasks,
    prediction_scores: Mapping[int, float] | None,
    *,
    iou_threshold: float,
) -> tuple[list[tuple[float, bool]], int]:
    prediction_ids = instance_labels(predicted_instances)
    annotation_ids = instance_labels(annotated_instances)
    scores = _scores_for_instances(predicted_instances, prediction_scores)
    overlaps = instance_iou_matrix(
        predicted_instances,
        annotated_instances,
        predicted_labels=prediction_ids,
        annotated_labels=annotation_ids,
    )
    prediction_row = {instance_id: index for index, instance_id in enumerate(prediction_ids)}
    annotation_col = {instance_id: index for index, instance_id in enumerate(annotation_ids)}
    unmatched_annotations = set(annotation_ids)
    events: list[tuple[float, bool]] = []
    for prediction_id in sorted(prediction_ids, key=lambda value: (-scores[value], value)):
        is_true_positive = False
        if unmatched_annotations:
            best_annotation = max(
                unmatched_annotations,
                key=lambda annotation_id: (
                    overlaps[
                        prediction_row[prediction_id], annotation_col[annotation_id]
                    ],
                    -annotation_id,
                ),
            )
            if (
                overlaps[prediction_row[prediction_id], annotation_col[best_annotation]]
                >= iou_threshold
            ):
                is_true_positive = True
                unmatched_annotations.remove(best_annotation)
        events.append((scores[prediction_id], is_true_positive))
    return events, len(annotation_ids)


@dataclass(frozen=True)
class CiliumDetectionField:
    """One field for cilium detection evaluation (``int32`` predictions, annotations,
    optional confidence scores). Missing score keys default to ``0.0``.
    ``prediction_scores=None`` assigns ``1.0`` to all predictions. Raises
    ``ValueError`` on canvas shape mismatch.
    """

    sample_id: str
    predicted_instances: np.ndarray
    annotated_instances: InstanceMasks
    prediction_scores: dict[int, float] | None = None

    def __post_init__(self) -> None:
        predicted = np.asarray(self.predicted_instances)
        annotated = self.annotated_instances
        annotated_shape = instance_canvas_shape(annotated)
        if annotated_shape is not None and predicted.shape != annotated_shape:
            raise ValueError(
                "predicted_instances and annotated instance masks must have the same "
                f"shape, got {predicted.shape!r} and {annotated_shape!r}"
            )
        object.__setattr__(self, "predicted_instances", predicted.astype(np.int32, copy=False))
        if isinstance(annotated, Mapping):
            object.__setattr__(self, "annotated_instances", dict(annotated))
        else:
            object.__setattr__(
                self,
                "annotated_instances",
                np.asarray(annotated).astype(np.int32, copy=False),
            )
        object.__setattr__(
            self,
            "prediction_scores",
            None if self.prediction_scores is None else dict(self.prediction_scores),
        )


@dataclass(frozen=True)
class CiliumDetectionResult(PanelEvaluation):
    """Aggregate cilium detection ``metrics`` and per-rate denominator ``statuses``."""


@dataclass(frozen=True, kw_only=True)
class CiliumDetectionPanel:
    """Benchmark panel computing pooled all-points AP (at ``ap_threshold``) and
    Hungarian count metrics (at ``count_thresholds``).
    """

    stable_id: str = "cilium_detection"
    requires_measurement_profile: bool = False
    ap_threshold: float = 0.5
    count_thresholds: tuple[float, ...] = (0.5, 0.3)

    def evaluate(
        self, fields: Sequence[CiliumDetectionField]
    ) -> CiliumDetectionResult:
        """Score pooled greedy all-points AP and pooled Hungarian precision, recall, and
        F1 over ``fields``. Breaks score/overlap ties by lower ID within a field and
        input order across fields. It encodes undefined precision or recall as
        ``NaN`` with status annotations.
        """
        detections: list[tuple[float, bool]] = []
        total_gt = 0
        counts_by_threshold = {
            float(threshold): [0, 0, 0] for threshold in self.count_thresholds
        }
        for field in fields:
            field_detections, field_gt = _ranked_detection_events(
                field.predicted_instances,
                field.annotated_instances,
                field.prediction_scores,
                iou_threshold=self.ap_threshold,
            )
            detections.extend(field_detections)
            total_gt += field_gt
            for threshold in self.count_thresholds:
                matching = hungarian_instance_matches(
                    field.predicted_instances,
                    field.annotated_instances,
                    iou_threshold=float(threshold),
                )
                counts = counts_by_threshold[float(threshold)]
                counts[0] += matching.n_matched
                counts[1] += len(matching.unmatched_predictions)
                counts[2] += len(matching.unmatched_annotations)

        metrics = {
            f"val_cilium_ap{threshold_percent_suffix(self.ap_threshold)}": float(
                average_precision_from_detections(detections, total_gt)
            )
        }
        statuses: dict[str, str] = {}
        for threshold, (tp, fp, fn) in counts_by_threshold.items():
            suffix = threshold_suffix(threshold)
            rates = detection_rates(tp, fp, fn)
            metrics[f"val_true_positives_{suffix}"] = float(tp)
            metrics[f"val_false_positives_{suffix}"] = float(fp)
            metrics[f"val_false_negatives_{suffix}"] = float(fn)
            metrics[f"val_instance_precision_{suffix}"] = rates.precision_or_nan()
            metrics[f"val_instance_recall_{suffix}"] = rates.recall_or_nan()
            metrics[f"val_instance_f1_{suffix}"] = rates.f1
            statuses[f"val_instance_precision_{suffix}"] = rates.precision_status
            statuses[f"val_instance_recall_{suffix}"] = rates.recall_status
            statuses[f"val_instance_f1_{suffix}"] = rates.f1_status
        return CiliumDetectionResult(metrics=metrics, statuses=statuses)
