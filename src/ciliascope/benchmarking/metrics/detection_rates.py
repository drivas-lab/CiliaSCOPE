"""Precision, recall, and F1 from matched object-detection counts.

Every benchmark panel, validation scorer, held-out comparison, and across-fold
summary computes detection rates through :func:`detection_rates`, so every
one of them applies the same empty-field rule, stated in that function's
``Notes``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DetectionRateStatus = Literal[
    "defined",
    "empty_on_both_sides",
    "no_predictions",
    "no_references",
]


def _require_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class DetectionRates:
    """Precision, recall, and F1 for one set of detection counts, with statuses.

    Attributes
    ----------
    precision, recall : float or None
        The rate, or ``None`` when it is undefined.
    f1 : float
        Always defined.
    precision_status, recall_status, f1_status : DetectionRateStatus
        ``"defined"`` when the denominator was positive; otherwise which side
        was empty: ``"empty_on_both_sides"``, ``"no_predictions"`` or
        ``"no_references"``.
    """

    precision: float | None
    recall: float | None
    f1: float
    precision_status: DetectionRateStatus
    recall_status: DetectionRateStatus
    f1_status: DetectionRateStatus

    def precision_or_nan(self) -> float:
        """Represent precision in a numeric table.

        Returns
        -------
        float
            Precision, or ``NaN`` when undefined.
        """
        return float("nan") if self.precision is None else self.precision

    def recall_or_nan(self) -> float:
        """Represent recall in a numeric table.

        Returns
        -------
        float
            Recall, or ``NaN`` when undefined.
        """
        return float("nan") if self.recall is None else self.recall


def detection_rates(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> DetectionRates:
    """Compute precision, recall, and F1 from matched detection counts.

    Parameters
    ----------
    true_positives : int
        Matched objects (``TP``), non-negative.
    false_positives : int
        Predicted objects with no match (``FP``), non-negative.
    false_negatives : int
        Reference objects with no match (``FN``), non-negative.

    Returns
    -------
    DetectionRates

    Raises
    ------
    ValueError
        If a count is not a non-negative ``int`` (``bool`` is refused).

    Notes
    -----
    Where its denominator is positive each rate is, in order, ``TP / (TP + FP)``,
    ``TP / (TP + FN)`` and ``2 * TP / (2 * TP + FP + FN)``. When a
    denominator is zero the object-detection rule of Metrics Reloaded
    applies; an undefined rate is ``None``, never a placeholder number, and
    is excluded from averages:

    * No reference objects and no predictions (``TP = FP = FN = 0``):
      precision is ``1.0``, recall is ``None``, and F1 is ``1.0``.
    * No reference objects, predictions present (``TP = FN = 0, FP > 0``):
      precision is ``0.0``, recall is ``None``, and F1 is ``0.0``.
    * Reference objects present, no predictions (``TP = FP = 0, FN > 0``):
      precision is ``None``, recall is ``0.0``, and F1 is ``0.0``.

    References
    ----------
    Metrics Reloaded (Maier-Hein et al., *Nature Methods* 2024, Suppl. Note
    2.4), object-detection convention for empty fields.
    """

    tp = _require_non_negative_int("true_positives", true_positives)
    fp = _require_non_negative_int("false_positives", false_positives)
    fn = _require_non_negative_int("false_negatives", false_negatives)

    precision_denominator = tp + fp
    recall_denominator = tp + fn
    f1_denominator = (2 * tp) + fp + fn

    if precision_denominator > 0:
        precision: float | None = tp / precision_denominator
        precision_status: DetectionRateStatus = "defined"
    elif fn == 0:
        precision = 1.0
        precision_status = "empty_on_both_sides"
    else:
        precision = None
        precision_status = "no_predictions"

    if recall_denominator > 0:
        recall: float | None = tp / recall_denominator
        recall_status: DetectionRateStatus = "defined"
    elif fp == 0:
        recall = None
        recall_status = "empty_on_both_sides"
    else:
        recall = None
        recall_status = "no_references"

    if f1_denominator > 0:
        f1 = (2 * tp) / f1_denominator
        f1_status: DetectionRateStatus = "defined"
    else:
        f1 = 1.0
        f1_status = "empty_on_both_sides"

    return DetectionRates(
        precision=precision,
        recall=recall,
        f1=f1,
        precision_status=precision_status,
        recall_status=recall_status,
        f1_status=f1_status,
    )


__all__ = [
    "DetectionRateStatus",
    "DetectionRates",
    "detection_rates",
]
