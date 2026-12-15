"""Nucleus instance average precision over a sweep of IoU thresholds.

The nucleus detection panel and fine-tuning cross-validation use the same
Cellpose scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.detection_rates import detection_rates

_AP_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


@dataclass(frozen=True)
class NucleusApResult:
    """Aggregated Cellpose nucleus AP (``ap_50``, ``ap_75``, ``ap_50_95``,
    ``per_threshold``), micro ``f1_50``, and ``n_images``.
    """
    ap_50: float
    ap_75: float
    ap_50_95: float
    f1_50: float
    per_threshold: dict[float, float]
    n_images: int


def nucleus_average_precision(
    gt_masks: Sequence[np.ndarray],
    pred_masks: Sequence[np.ndarray],
    *,
    thresholds: Sequence[float] = _AP_THRESHOLDS,
) -> NucleusApResult:
    """Compute macro Cellpose AP and micro F1 at IoU 0.5. Round TP, FP and FN after
    summing across images. Require matching nonempty inputs and thresholds including
    0.50 and 0.75.
    """

    from cellpose import metrics

    gt = [np.asarray(m) for m in gt_masks]
    pred = [np.asarray(m) for m in pred_masks]
    if len(gt) != len(pred):
        raise ValueError("gt_masks and pred_masks must have the same length")
    if not gt:
        raise ValueError("no masks to score")

    thresholds = list(thresholds)
    ap, tp, fp, fn = metrics.average_precision(gt, pred, threshold=thresholds)
    ap = np.atleast_2d(np.asarray(ap, dtype=float))
    tp = np.atleast_2d(np.asarray(tp, dtype=float))
    fp = np.atleast_2d(np.asarray(fp, dtype=float))
    fn = np.atleast_2d(np.asarray(fn, dtype=float))

    ap_per_threshold = ap.mean(axis=0)
    per_threshold = {
        float(t): float(value) for t, value in zip(thresholds, ap_per_threshold)
    }
    index_50 = thresholds.index(0.5)
    index_75 = thresholds.index(0.75)

    tp_50 = int(round(float(tp[:, index_50].sum())))
    fp_50 = int(round(float(fp[:, index_50].sum())))
    fn_50 = int(round(float(fn[:, index_50].sum())))
    f1_50 = detection_rates(tp_50, fp_50, fn_50).f1

    return NucleusApResult(
        ap_50=float(ap_per_threshold[index_50]),
        ap_75=float(ap_per_threshold[index_75]),
        ap_50_95=float(ap_per_threshold.mean()),
        f1_50=f1_50,
        per_threshold=per_threshold,
        n_images=len(gt),
    )
