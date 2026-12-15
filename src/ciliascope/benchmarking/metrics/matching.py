"""Generic instance-overlap matching for benchmark and training panels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import label_ids

InstanceMask = np.ndarray | BBoxMask
InstanceMasks = np.ndarray | Mapping[int, InstanceMask]


def instance_labels(instances: InstanceMasks) -> tuple[int, ...]:
    """Return sorted instance ids.

    Parameters
    ----------
    instances : InstanceMasks
        A label image or mapping of ids to boolean masks or bounding-box masks.

    Returns
    -------
    tuple[int, ...]
        Nonzero image labels or positive mapping keys as integers.

    Raises
    ------
    ValueError
        An explicit id is nonpositive or ids collide after integer conversion.
    """
    if isinstance(instances, Mapping):
        labels = tuple(sorted(int(label) for label in instances))
        if any(label <= 0 for label in labels):
            raise ValueError("explicit instance ids must be positive")
        if len(set(labels)) != len(labels):
            raise ValueError("explicit instance ids must be unique after integer conversion")
        return labels
    return label_ids(np.asarray(instances))


def instance_mask(instances: InstanceMasks, label: int) -> np.ndarray:
    """Return one full-canvas boolean instance mask.

    Parameters
    ----------
    instances : InstanceMasks
        A label image or mapping of ids to boolean masks or bounding-box masks.
    label : int
        Instance id to select.

    Returns
    -------
    np.ndarray
        Boolean mask on the full image grid, empty for an absent image label.

    Raises
    ------
    ValueError
        An explicit mask is empty, a dense mask is not 2D boolean, or an image is not
        2D.
    KeyError
        The id is absent from an explicit mapping.
    """
    raw_mask = _raw_instance_mask(instances, int(label))
    return raw_mask.to_full_canvas() if isinstance(raw_mask, BBoxMask) else raw_mask


def _raw_instance_mask(instances: InstanceMasks, label: int) -> InstanceMask:
    instance_id = int(label)
    if isinstance(instances, Mapping):
        raw_mask = instances[instance_id]
        if isinstance(raw_mask, BBoxMask):
            if not np.any(raw_mask.dense):
                raise ValueError(f"explicit instance mask {instance_id} must be non-empty")
            return raw_mask
        mask = np.asarray(raw_mask)
        if mask.dtype != np.bool_:
            raise ValueError(
                f"explicit instance mask {instance_id} must have bool dtype, got {mask.dtype}"
            )
        if mask.ndim != 2:
            raise ValueError(
                f"explicit instance mask {instance_id} must be two-dimensional"
            )
        if not np.any(mask):
            raise ValueError(f"explicit instance mask {instance_id} must be non-empty")
        return mask
    labels = np.asarray(instances)
    if labels.ndim != 2:
        raise ValueError(f"instance label images must be two-dimensional, got {labels.shape!r}")
    return np.asarray(labels == instance_id, dtype=bool)


def _mask_shape(mask: InstanceMask) -> tuple[int, int]:
    if isinstance(mask, BBoxMask):
        return mask.canvas_shape
    return tuple(int(value) for value in mask.shape)


def instance_canvas_shape(instances: InstanceMasks) -> tuple[int, int] | None:
    """Find the common image size.

    Parameters
    ----------
    instances : InstanceMasks
        A label image or mapping of ids to boolean masks or bounding-box masks.

    Returns
    -------
    tuple[int, int] | None
        Height and width in pixels, or ``None`` for an empty mapping.

    Raises
    ------
    ValueError
        An image is not 2D, masks have different canvas sizes, or explicit masks or
        ids are invalid.
    """
    labels = instance_labels(instances)
    if isinstance(instances, Mapping):
        if not labels:
            return None
        shapes = {
            _mask_shape(_raw_instance_mask(instances, label)) for label in labels
        }
        if len(shapes) != 1:
            raise ValueError("all explicit instance masks must share one canvas shape")
        return next(iter(shapes))
    labels_array = np.asarray(instances)
    if labels_array.ndim != 2:
        raise ValueError(
            f"instance label images must be two-dimensional, got {labels_array.shape!r}"
        )
    return tuple(int(value) for value in labels_array.shape)


def _mask_area(mask: InstanceMask) -> float:
    dense = mask.dense if isinstance(mask, BBoxMask) else mask
    return float(np.count_nonzero(dense))


def _intersection_count(left: InstanceMask, right: InstanceMask) -> float:
    if isinstance(left, BBoxMask) and isinstance(right, BBoxMask):
        if not left.intersects_bbox(right):
            return 0.0
        left_y, left_x = left.origin_yx
        right_y, right_x = right.origin_yx
        y0 = max(left_y, right_y)
        x0 = max(left_x, right_x)
        y1 = min(left_y + left.dense.shape[0], right_y + right.dense.shape[0])
        x1 = min(left_x + left.dense.shape[1], right_x + right.dense.shape[1])
        left_crop = left.dense[y0 - left_y : y1 - left_y, x0 - left_x : x1 - left_x]
        right_crop = right.dense[
            y0 - right_y : y1 - right_y,
            x0 - right_x : x1 - right_x,
        ]
        return float(np.count_nonzero(left_crop & right_crop))
    if isinstance(left, BBoxMask):
        y0, x0 = left.origin_yx
        height, width = left.dense.shape
        return float(
            np.count_nonzero(left.dense & right[y0 : y0 + height, x0 : x0 + width])
        )
    if isinstance(right, BBoxMask):
        return _intersection_count(right, left)
    return float(np.count_nonzero(left & right))


def _label_areas(instances: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pixel counts for sorted nonzero labels without materializing masks."""
    nonzero = np.asarray(instances).ravel()
    nonzero = nonzero[nonzero != 0]
    if nonzero.size == 0:
        return np.zeros(len(labels), dtype=np.float64)
    present, counts = np.unique(nonzero, return_counts=True)
    positions = np.searchsorted(labels, present)
    areas = np.zeros(len(labels), dtype=np.float64)
    areas[positions] = counts
    return areas


def instance_iou_matrix(
    predicted_instances: InstanceMasks,
    annotated_instances: InstanceMasks,
    *,
    predicted_labels: Sequence[int] | None = None,
    annotated_labels: Sequence[int] | None = None,
) -> np.ndarray:
    """IoU matrix for explicit predicted and annotated instance labels.

    Parameters
    ----------
    predicted_instances : InstanceMasks
        Predicted instances on the shared canvas.
    annotated_instances : InstanceMasks
        Annotated instances on the shared canvas.
    predicted_labels : Sequence[int] | None
        Row ids. For a label image supply all nonzero ids in sorted order, or use
        ``None`` to infer them.
    annotated_labels : Sequence[int] | None
        Column ids, with the same ordering requirement.

    Returns
    -------
    np.ndarray
        A float64 matrix with predictions as rows and annotations as columns.

    Raises
    ------
    ValueError
        Explicit ids are invalid, an explicit mask is empty or malformed, or the
        canvases differ.

    Notes
    -----
    Each entry is intersection / (predicted area + annotated area - intersection),
    zero for disjoint masks. An empty side gives a matrix with zero rows or columns
    before any shape check. Label images use ``np.searchsorted`` to index the supplied
    ids.
    """
    predicted_label_array = np.asarray(
        instance_labels(predicted_instances)
        if predicted_labels is None
        else tuple(int(label) for label in predicted_labels),
        dtype=np.int32,
    )
    annotated_label_array = np.asarray(
        instance_labels(annotated_instances)
        if annotated_labels is None
        else tuple(int(label) for label in annotated_labels),
        dtype=np.int32,
    )
    iou = np.zeros(
        (len(predicted_label_array), len(annotated_label_array)), dtype=np.float64
    )
    if predicted_label_array.size == 0 or annotated_label_array.size == 0:
        return iou

    if isinstance(predicted_instances, Mapping) or isinstance(
        annotated_instances, Mapping
    ):
        predicted_mapping_masks = (
            [
                _raw_instance_mask(predicted_instances, int(label))
                for label in predicted_label_array
            ]
            if isinstance(predicted_instances, Mapping)
            else None
        )
        annotated_mapping_masks = (
            [
                _raw_instance_mask(annotated_instances, int(label))
                for label in annotated_label_array
            ]
            if isinstance(annotated_instances, Mapping)
            else None
        )
        predicted_shape = (
            np.asarray(predicted_instances).shape
            if predicted_mapping_masks is None
            else _mask_shape(predicted_mapping_masks[0])
        )
        annotated_shape = (
            np.asarray(annotated_instances).shape
            if annotated_mapping_masks is None
            else _mask_shape(annotated_mapping_masks[0])
        )
        shapes = {predicted_shape, annotated_shape}
        if predicted_mapping_masks is not None:
            shapes.update(_mask_shape(mask) for mask in predicted_mapping_masks)
        if annotated_mapping_masks is not None:
            shapes.update(_mask_shape(mask) for mask in annotated_mapping_masks)
        if len(shapes) != 1:
            raise ValueError("predicted and annotated instance masks must share one shape")
        predicted_areas = (
            _label_areas(np.asarray(predicted_instances), predicted_label_array)
            if predicted_mapping_masks is None
            else np.asarray(
                [_mask_area(mask) for mask in predicted_mapping_masks],
                dtype=np.float64,
            )
        )
        annotated_areas = (
            _label_areas(np.asarray(annotated_instances), annotated_label_array)
            if annotated_mapping_masks is None
            else np.asarray(
                [_mask_area(mask) for mask in annotated_mapping_masks],
                dtype=np.float64,
            )
        )
        for row, predicted_label in enumerate(predicted_label_array):
            predicted_mask = (
                _raw_instance_mask(predicted_instances, int(predicted_label))
                if predicted_mapping_masks is None
                else predicted_mapping_masks[row]
            )
            for col, annotated_label in enumerate(annotated_label_array):
                annotated_mask = (
                    _raw_instance_mask(annotated_instances, int(annotated_label))
                    if annotated_mapping_masks is None
                    else annotated_mapping_masks[col]
                )
                intersection = _intersection_count(predicted_mask, annotated_mask)
                if intersection == 0.0:
                    continue
                union = predicted_areas[row] + annotated_areas[col] - intersection
                iou[row, col] = intersection / union
        return iou

    predicted_instances = np.asarray(predicted_instances)
    annotated_instances = np.asarray(annotated_instances)
    if predicted_instances.shape != annotated_instances.shape:
        raise ValueError(
            "predicted and annotated instances must have the same shape, got "
            f"{predicted_instances.shape!r} and {annotated_instances.shape!r}"
        )

    predicted_areas = _label_areas(predicted_instances, predicted_label_array)
    annotated_areas = _label_areas(annotated_instances, annotated_label_array)

    predicted_flat = predicted_instances.ravel()
    annotated_flat = annotated_instances.ravel()
    overlap = (predicted_flat != 0) & (annotated_flat != 0)
    if not np.any(overlap):
        return iou

    predicted_indices = np.searchsorted(predicted_label_array, predicted_flat[overlap])
    annotated_indices = np.searchsorted(annotated_label_array, annotated_flat[overlap])
    pair_codes = predicted_indices * len(annotated_label_array) + annotated_indices
    unique_codes, intersections = np.unique(pair_codes, return_counts=True)
    rows = unique_codes // len(annotated_label_array)
    cols = unique_codes % len(annotated_label_array)
    intersections = intersections.astype(np.float64)
    unions = predicted_areas[rows] + annotated_areas[cols] - intersections
    iou[rows, cols] = intersections / unions
    return iou


@dataclass(frozen=True)
class InstanceMatching:
    """Optimal one-to-one assignment between predicted and annotated instances.

    Attributes
    ----------
    pairs : tuple[tuple[int, int, float], ...]
        Predicted id, annotated id and IoU for each match, sorted by decreasing IoU
        then increasing ids.
    unmatched_predictions : tuple[int, ...]
        Prediction ids with no match.
    unmatched_annotations : tuple[int, ...]
        Annotation ids with no match.
    """

    pairs: tuple[tuple[int, int, float], ...]
    unmatched_predictions: tuple[int, ...]
    unmatched_annotations: tuple[int, ...]

    @property
    def n_matched(self) -> int:
        """Number of accepted pairs."""
        return len(self.pairs)

    @property
    def n_predicted(self) -> int:
        """Number of predictions including unmatched objects."""
        return len(self.pairs) + len(self.unmatched_predictions)

    @property
    def n_annotated(self) -> int:
        """Number of annotations including unmatched objects."""
        return len(self.pairs) + len(self.unmatched_annotations)


def hungarian_instance_matches(
    predicted_instances: InstanceMasks,
    annotated_instances: InstanceMasks,
    *,
    iou_threshold: float = 0.5,
) -> InstanceMatching:
    """Threshold-aware one-to-one assignment with explicit unmatched accounting.

    Parameters
    ----------
    predicted_instances : InstanceMasks
        Predicted instances on the shared canvas.
    annotated_instances : InstanceMasks
        Annotated instances on the shared canvas.
    iou_threshold : float
        Minimum qualifying IoU, inclusive.

    Returns
    -------
    InstanceMatching
        Matched pairs and unmatched ids. If either side is empty all objects are
        unmatched.

    Raises
    ------
    ValueError
        Explicit ids are invalid, an explicit mask is empty or malformed, or the
        canvases differ.

    Notes
    -----
    Maximize the number of qualifying pairs first, then their total IoU. Each
    qualifying edge scores min(n_predicted, n_annotated) + 1.0 + IoU. This bonus
    exceeds any gain in total IoU from sacrificing one pair. Other edges score zero
    and are discarded after ``scipy.optimize.linear_sum_assignment`` maximizes the
    objective.
    """
    threshold = float(iou_threshold)
    predicted_labels = instance_labels(predicted_instances)
    annotated_labels = instance_labels(annotated_instances)
    if not predicted_labels or not annotated_labels:
        return InstanceMatching(
            pairs=(),
            unmatched_predictions=predicted_labels,
            unmatched_annotations=annotated_labels,
        )

    iou = instance_iou_matrix(
        predicted_instances,
        annotated_instances,
        predicted_labels=predicted_labels,
        annotated_labels=annotated_labels,
    )
    qualified = iou >= threshold
    cardinality_bonus = min(len(predicted_labels), len(annotated_labels)) + 1.0
    objective = np.where(qualified, cardinality_bonus + iou, 0.0)
    rows, cols = linear_sum_assignment(objective, maximize=True)

    pairs: list[tuple[int, int, float]] = []
    matched_predictions: set[int] = set()
    matched_annotations: set[int] = set()
    for row, col in zip(rows, cols, strict=True):
        overlap = float(iou[row, col])
        if not qualified[row, col]:
            continue
        predicted_label = predicted_labels[row]
        annotated_label = annotated_labels[col]
        pairs.append((predicted_label, annotated_label, overlap))
        matched_predictions.add(predicted_label)
        matched_annotations.add(annotated_label)

    pairs.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    return InstanceMatching(
        pairs=tuple(pairs),
        unmatched_predictions=tuple(
            label for label in predicted_labels if label not in matched_predictions
        ),
        unmatched_annotations=tuple(
            label for label in annotated_labels if label not in matched_annotations
        ),
    )
