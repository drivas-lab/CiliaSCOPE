"""Instance-level cilium detection and base localisation for validation.

Connected components of the two-class segmentation give candidate cilia.
Average precision sweeps confidence over detections pooled across images.
Counting metrics and per-pair errors instead use the optimal assignment in
:func:`ciliascope.benchmarking.metrics.matching.hungarian_instance_matches`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.matching import instance_iou_matrix
from ciliascope.data.labels import label_ids
from ciliascope.inference.postprocess.base_endpoint_side import (
    DEFAULT_ENDPOINT_POOL_RADIUS,
    pooled_endpoint_pair_scores,
)
from ciliascope.numerics.geometry import euclidean
from ciliascope.numerics.mask.connected_components import label


def connected_component_instances(foreground: np.ndarray) -> np.ndarray:
    """Label a binary foreground map into 8-connected-component instances.

    Parameters
    ----------
    foreground : np.ndarray
        Image with positive values on cilia.

    Returns
    -------
    np.ndarray
        An int32 label image with zero for background.
    """
    labels, _ = label(np.asarray(foreground) > 0, connectivity=8)
    return labels.astype(np.int32)


def component_mean_scores(values: np.ndarray, instances: np.ndarray) -> dict[int, float]:
    """Mean ``values`` for each nonzero instance label without per-label masks.

    Parameters
    ----------
    values : np.ndarray
        Pixel scores, typically cilium-class probabilities.
    instances : np.ndarray
        Co-registered component labels.

    Returns
    -------
    dict[int, float]
        Mean score by nonzero label, empty for a blank image.

    Raises
    ------
    ValueError
        The images have different shapes.

    Notes
    -----
    Accumulate float64 scores with ``np.bincount`` and divide by pixel counts.
    """
    values = np.asarray(values)
    instances = np.asarray(instances)
    if values.shape != instances.shape:
        raise ValueError(
            "values and instances must have the same shape, got "
            f"{values.shape!r} and {instances.shape!r}"
        )

    labels = instances.ravel()
    value_flat = values.ravel()
    foreground = labels != 0
    if not np.any(foreground):
        return {}

    present, inverse = np.unique(labels[foreground], return_inverse=True)
    sums = np.bincount(inverse, weights=value_flat[foreground].astype(np.float64))
    counts = np.bincount(inverse)
    means = sums / counts
    return {int(label): float(mean) for label, mean in zip(present, means, strict=True)}


def _all_points_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """All-points (VOC-2010+) area under the precision-recall curve."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))


def match_detections(
    pred_instances: np.ndarray,
    pred_scores: dict[int, float],
    gt_instances: np.ndarray,
    *,
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[float, bool]], int]:
    """Greedily match predicted components to ground-truth instances.

    Parameters
    ----------
    pred_instances : np.ndarray
        Predicted component labels for one field.
    pred_scores : dict[int, float]
        Confidence by component, defaulting to zero for absent keys.
    gt_instances : np.ndarray
        Annotated cilium labels in the same field.
    iou_threshold : float
        Minimum intersection over union (IoU) for a match, inclusive.

    Returns
    -------
    tuple[list[tuple[float, bool]], int]
        One ``(score, is_true_positive)`` record per prediction and the number of
        annotations. With no annotations every prediction is a false positive.

    Notes
    -----
    For fields with annotations, process predictions in descending confidence order,
    retaining ascending label order for ties. Each prediction takes the unmatched
    annotation with greatest qualifying IoU, choosing the first label on a tie
    (``np.argmax``). Pool the records across fields before computing AP.
    """
    pred_labels = list(label_ids(pred_instances))
    gt_labels = list(label_ids(gt_instances))
    n_gt = len(gt_labels)
    if not pred_labels:
        return [], n_gt
    if n_gt == 0:
        # Every prediction on a cilium-free image is a false positive.
        return [(pred_scores.get(label, 0.0), False) for label in pred_labels], 0

    iou = instance_iou_matrix(
        pred_instances,
        gt_instances,
        predicted_labels=pred_labels,
        annotated_labels=gt_labels,
    )
    order = sorted(
        range(len(pred_labels)),
        key=lambda i: pred_scores.get(pred_labels[i], 0.0),
        reverse=True,
    )
    matched_gt: set[int] = set()
    detections: list[tuple[float, bool]] = []
    for pred_index in order:
        candidate_ious = iou[pred_index].copy()
        for gt_index in matched_gt:
            candidate_ious[gt_index] = -1.0
        best_gt = int(np.argmax(candidate_ious))
        is_tp = candidate_ious[best_gt] >= iou_threshold
        if is_tp:
            matched_gt.add(best_gt)
        detections.append((pred_scores.get(pred_labels[pred_index], 0.0), bool(is_tp)))
    return detections, n_gt


def mask_overlap_counts(
    pred_foreground: np.ndarray,
    gt_foreground: np.ndarray,
) -> tuple[int, int, int]:
    """Count overlapping, predicted and annotated foreground pixels.

    Parameters
    ----------
    pred_foreground : np.ndarray
        Predicted foreground where positive.
    gt_foreground : np.ndarray
        Annotated foreground where positive.

    Returns
    -------
    tuple[int, int, int]
        ``(intersection, predicted, annotated)`` pixel counts.

    Raises
    ------
    ValueError
        Input shapes differ.

    Notes
    -----
    Pooling counts gives dataset-level Dice or IoU. Averaging per-image scores gives
    each field equal weight, which can change the result when cilium burden varies.
    """
    predicted = np.asarray(pred_foreground) > 0
    annotated = np.asarray(gt_foreground) > 0
    if predicted.shape != annotated.shape:
        raise ValueError(
            "predicted and annotated foreground must have the same shape, got "
            f"{predicted.shape!r} and {annotated.shape!r}"
        )
    intersection = int(np.count_nonzero(predicted & annotated))
    return intersection, int(np.count_nonzero(predicted)), int(np.count_nonzero(annotated))


def average_precision_from_detections(
    detections: Sequence[tuple[float, bool]],
    total_gt: int,
) -> float:
    """Compute all-points AP from pooled detections.

    Parameters
    ----------
    detections : Sequence[tuple[float, bool]]
        One ``(score, is_true_positive)`` record per detection across fields.
    total_gt : int
        Number of annotated instances across the same fields.

    Returns
    -------
    float
        Area under the precision-recall curve. With no ground truth, AP is 1.0 for no
        detections and 0.0 otherwise. With annotations but no detections it is 0.0.

    Notes
    -----
    Sort by descending score, preserving input order for ties. Recall is cumulative TP
    / total_gt and precision is cumulative TP divided by max(cumulative TP +
    cumulative FP, 1e-12). Sum recall increments times the right-hand precision
    envelope (PASCAL-VOC-2010+ all-points AP, distinct from COCO’s 101-point recall
    interpolation).
    """
    if total_gt == 0:
        return 1.0 if not detections else 0.0
    if not detections:
        return 0.0
    ordered = sorted(detections, key=lambda record: record[0], reverse=True)
    true_positives = np.array([1.0 if is_tp else 0.0 for _, is_tp in ordered])
    false_positives = 1.0 - true_positives
    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(false_positives)
    recalls = cumulative_tp / total_gt
    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    return _all_points_ap(recalls, precisions)


def base_endpoint_error_per_cilium(
    pred_heatmap: np.ndarray,
    gt_heatmap: np.ndarray,
    cilium_instances: np.ndarray,
    *,
    peak_threshold: float = 0.5,
) -> tuple[float, int]:
    """Pooled base-endpoint localisation error over base-annotated cilia.

    Parameters
    ----------
    pred_heatmap : np.ndarray
        Predicted base scores.
    gt_heatmap : np.ndarray
        Reference base scores.
    cilium_instances : np.ndarray
        Instance labels, zero for background.
    peak_threshold : float
        Minimum reference peak, exclusive.

    Returns
    -------
    tuple[float, int]
        ``(error_sum, count)`` in pixels and cilia, for pooling across images. Both
        are zero when no cilium qualifies.

    Notes
    -----
    For each instance with ``max > peak_threshold`` in the reference heatmap, take the
    Euclidean distance between the two within-instance maxima. Each ``argmax``
    resolves ties in row-major order.
    """
    pred_heatmap = np.asarray(pred_heatmap)
    gt_heatmap = np.asarray(gt_heatmap)
    cilium_instances = np.asarray(cilium_instances)
    error_sum = 0.0
    count = 0
    for cilium_id in np.unique(cilium_instances):
        if cilium_id == 0:
            continue
        rows, cols = np.nonzero(cilium_instances == cilium_id)
        gt_values = gt_heatmap[rows, cols]
        if gt_values.max() <= peak_threshold:
            continue  # no reviewed base on this cilium
        gt_index = int(np.argmax(gt_values))
        pred_index = int(np.argmax(pred_heatmap[rows, cols]))
        gt_point = np.array([rows[gt_index], cols[gt_index]], dtype=np.float64)
        pred_point = np.array([rows[pred_index], cols[pred_index]], dtype=np.float64)
        delta = pred_point - gt_point
        error_sum += euclidean(delta[0], delta[1])
        count += 1
    return error_sum, count


#: Why a scored cilium has no base call: one or both of its pooled end scores
#: is NaN or infinite, so the base head gives no comparison between its ends.
NON_FINITE_END_SCORE = "non_finite_end_score"


@dataclass(frozen=True)
class EndpointSideDecision:
    """One cilium's base-side decision as the endpoint-side panel scores it.

    Attributes
    ----------
    cilium_id : int
        Nonzero instance label.
    predicted_base_end : tuple[int, int] | None
        Chosen endpoint in (row, column) pixels; ``None`` when the cilium has
        no base call (``no_prediction_reason``).
    true_base_end : tuple[int, int]
        Reviewed endpoint in (row, column) pixels.
    logit_at_predicted_end : float | None
        Pooled base-head logit at the chosen end; ``None`` without a call.
    logit_at_other_end : float | None
        Pooled base-head logit at the opposite end; ``None`` without a call.
    no_prediction_reason : str | None
        :data:`NON_FINITE_END_SCORE` when the cilium has no base call, else
        ``None``.
    """

    cilium_id: int
    predicted_base_end: tuple[int, int] | None
    true_base_end: tuple[int, int]
    logit_at_predicted_end: float | None
    logit_at_other_end: float | None
    no_prediction_reason: str | None = None

    def __post_init__(self) -> None:
        undecided = self.no_prediction_reason is not None
        absent = (
            self.predicted_base_end is None,
            self.logit_at_predicted_end is None,
            self.logit_at_other_end is None,
        )
        if undecided and self.no_prediction_reason != NON_FINITE_END_SCORE:
            raise ValueError(f"unknown no-prediction reason {self.no_prediction_reason!r}")
        if (not all(absent)) if undecided else any(absent):
            raise ValueError(
                "a base-side decision carries an end and both logits, or a "
                "no-prediction reason and none of them"
            )

    @property
    def correct(self) -> bool:
        """Whether the chosen and reviewed endpoints coincide; False without a call."""
        return self.predicted_base_end is not None and self.predicted_base_end == self.true_base_end

    @property
    def decision_margin_logit(self) -> float | None:
        """Chosen logit minus the opposite logit; ``None`` without a call."""
        if self.logit_at_predicted_end is None or self.logit_at_other_end is None:
            return None
        return self.logit_at_predicted_end - self.logit_at_other_end


def base_endpoint_side_decisions(
    pred_heatmap: np.ndarray,
    endpoint_candidates: np.ndarray,
    endpoint_target: np.ndarray,
    endpoint_valid: np.ndarray,
    cilium_instances: np.ndarray,
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> list[EndpointSideDecision]:
    """Decide each supervised cilium's base end from the base-head logits.

    Parameters
    ----------
    pred_heatmap : np.ndarray
        Base-head logits on the cilium grid.
    endpoint_candidates : np.ndarray
        Candidate centreline endpoints.
    endpoint_target : np.ndarray
        Reviewed base endpoints.
    endpoint_valid : np.ndarray
        Valid pixels, with exactly the candidate support.
    cilium_instances : np.ndarray
        Instance labels, zero for background.
    pool_radius : int
        Nonnegative radius in pixels. Zero selects the endpoint pixel alone.

    Returns
    -------
    list[EndpointSideDecision]
        Decisions in ascending cilium id, omitting cilia without candidates. A
        cilium whose two pooled scores are not both finite is kept, with no
        predicted end and :data:`NON_FINITE_END_SCORE` as its reason.

    Raises
    ------
    ValueError
        Shapes differ, candidate and valid masks disagree, a candidate lies on
        background, a target lies outside the candidates or a cilium with candidates
        lacks exactly two candidates and one marked base. Scoring a pair with a
        negative pooling radius also fails.

    Notes
    -----
    Compare the masked local means from ``pooled_endpoint_pair_scores``. Each
    endpoint uses cilium pixels in its square neighbourhood strictly closer to
    it than to the other endpoint. The higher score wins, with ``argmax``
    choosing the first endpoint in row-major order on a tie.

    A NaN or infinite score is no comparison between the ends: ``argmax``
    would return the NaN's position, or the infinite end, as though the head
    had chosen it. Such a cilium has no base call, as in the served decoder,
    and the accuracy counts it as scored and not correct.
    """
    pred_heatmap = np.asarray(pred_heatmap)
    endpoint_candidates = np.asarray(endpoint_candidates, dtype=bool)
    endpoint_target = np.asarray(endpoint_target, dtype=bool)
    endpoint_valid = np.asarray(endpoint_valid, dtype=bool)
    cilium_instances = np.asarray(cilium_instances)
    expected_shape = cilium_instances.shape
    for name, values in {
        "pred_heatmap": pred_heatmap,
        "endpoint_candidates": endpoint_candidates,
        "endpoint_target": endpoint_target,
        "endpoint_valid": endpoint_valid,
    }.items():
        if values.shape != expected_shape:
            raise ValueError(
                f"{name} shape {values.shape!r} does not match "
                f"cilium_instances shape {expected_shape!r}"
            )

    if np.any(endpoint_candidates ^ endpoint_valid):
        raise ValueError(
            "endpoint-side candidate and valid masks must have identical support"
        )
    target_support = endpoint_candidates & endpoint_valid
    if np.any(endpoint_target & ~target_support):
        raise ValueError(
            "endpoint-side targets must mark the base only at valid candidate endpoints"
        )
    if np.any(target_support & (cilium_instances == 0)):
        raise ValueError(
            "endpoint-side candidate endpoints must belong to cilium instances"
        )

    decisions: list[EndpointSideDecision] = []
    for cilium_id in np.unique(cilium_instances):
        if cilium_id == 0:
            continue
        cilium_mask = cilium_instances == cilium_id
        candidate_mask = cilium_mask & endpoint_candidates & endpoint_valid
        rows, cols = np.nonzero(candidate_mask)
        if len(rows) == 0:
            continue
        if len(rows) != 2:
            raise ValueError(
                f"endpoint-side targets for cilium {int(cilium_id)} must have "
                f"exactly two valid candidate endpoints, got {len(rows)}"
            )
        target_flags = endpoint_target[rows, cols]
        if int(np.count_nonzero(target_flags)) != 1:
            raise ValueError(
                f"endpoint-side targets for cilium {int(cilium_id)} must mark "
                "exactly one candidate as the reviewed base side"
            )
        end0 = (int(rows[0]), int(cols[0]))
        end1 = (int(rows[1]), int(cols[1]))
        score0, score1 = pooled_endpoint_pair_scores(
            pred_heatmap, cilium_mask, (end0, end1), pool_radius=pool_radius
        )
        logits = np.array([score0, score1], dtype=np.float64)
        target_index = int(np.flatnonzero(target_flags)[0])
        true_base_end = (int(rows[target_index]), int(cols[target_index]))
        if not np.all(np.isfinite(logits)):
            decisions.append(
                EndpointSideDecision(
                    cilium_id=int(cilium_id),
                    predicted_base_end=None,
                    true_base_end=true_base_end,
                    logit_at_predicted_end=None,
                    logit_at_other_end=None,
                    no_prediction_reason=NON_FINITE_END_SCORE,
                )
            )
            continue
        predicted_index = int(np.argmax(logits))
        decisions.append(
            EndpointSideDecision(
                cilium_id=int(cilium_id),
                predicted_base_end=(int(rows[predicted_index]), int(cols[predicted_index])),
                true_base_end=true_base_end,
                logit_at_predicted_end=float(logits[predicted_index]),
                logit_at_other_end=float(logits[1 - predicted_index]),
            )
        )
    return decisions


def base_endpoint_side_accuracy(
    pred_heatmap: np.ndarray,
    endpoint_candidates: np.ndarray,
    endpoint_target: np.ndarray,
    endpoint_valid: np.ndarray,
    cilium_instances: np.ndarray,
) -> tuple[int, int]:
    """Count cilia whose higher-scored endpoint matches the reviewed base side.

    Parameters
    ----------
    pred_heatmap : np.ndarray
        Base-head logits on the cilium grid.
    endpoint_candidates : np.ndarray
        Candidate centreline endpoints.
    endpoint_target : np.ndarray
        Reviewed base endpoints.
    endpoint_valid : np.ndarray
        Valid pixels, with exactly the candidate support.
    cilium_instances : np.ndarray
        Instance labels, zero for background.

    Returns
    -------
    tuple[int, int]
        Number correct and number scored by :func:`base_endpoint_side_decisions`, both
        zero without supervised cilia. A cilium with no base call (its end
        scores not both finite) is scored and not correct.

    Raises
    ------
    ValueError
        Shapes differ, candidate and valid masks disagree, a candidate lies on
        background, a target lies outside the candidates or a cilium with candidates
        lacks exactly two candidates and one marked base.
    """
    decisions = base_endpoint_side_decisions(
        pred_heatmap,
        endpoint_candidates,
        endpoint_target,
        endpoint_valid,
        cilium_instances,
    )
    return sum(int(decision.correct) for decision in decisions), len(decisions)
