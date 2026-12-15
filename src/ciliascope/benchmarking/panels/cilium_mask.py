"""Whole-image agreement for cilium masks.

The union of each field’s instances supports overlap, centerline, surface
distance and connected-component scores without matching individual cilia.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.centerline_dice import cl_dice
from ciliascope.numerics.mask.connected_components import label
from ciliascope.numerics.mask.surface_distance import surface_distance_summary
from ciliascope.benchmarking.metrics.matching import (
    InstanceMasks,
    instance_canvas_shape,
    instance_labels,
    instance_mask,
)

from .base import PanelEvaluation

def _instance_foreground(instances: InstanceMasks, shape: tuple[int, int]) -> np.ndarray:
    """Union of all instance masks as a boolean foreground on ``shape``."""

    if isinstance(instances, Mapping):
        foreground = np.zeros(shape, dtype=bool)
        for lbl in instance_labels(instances):
            foreground |= instance_mask(instances, lbl)
        return foreground
    return np.asarray(instances) > 0


def _dice_iou(pred: np.ndarray, annot: np.ndarray) -> tuple[float | None, float | None]:
    intersection = float(np.count_nonzero(pred & annot))
    pred_area = float(np.count_nonzero(pred))
    annot_area = float(np.count_nonzero(annot))
    denom = pred_area + annot_area
    if denom == 0.0:
        # Both masks empty: overlap ratios are undefined, not zero.
        return None, None
    dice = 2.0 * intersection / denom
    union = pred_area + annot_area - intersection
    iou = 0.0 if union == 0.0 else intersection / union
    return dice, iou


def _component_count(foreground: np.ndarray) -> int:
    if not foreground.any():
        return 0
    _, count = label(
        np.ascontiguousarray(foreground, dtype=bool), 8
    )
    return int(count)


@dataclass(frozen=True)
class CiliumMaskField:
    """One field for whole-image cilium mask evaluation at ``pixel_size_um`` µm/px.
    Raises ``ValueError`` on shape mismatch.
    """

    sample_id: str
    predicted_instances: np.ndarray
    annotated_instances: InstanceMasks
    pixel_size_um: float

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


@dataclass(frozen=True)
class CiliumMaskFieldMetrics:
    """Per-field overlap, clDice and surface distances (µm) can be undefined. Count
    8-connected components for β₀ and report predicted minus annotated.
    """

    sample_id: str
    dice: float | None
    iou: float | None
    cl_dice: float | None
    assd_um: float | None
    hd95_um: float | None
    beta0_signed_error: int
    predicted_components: int
    annotated_components: int


@dataclass(frozen=True)
class CiliumMaskResult(PanelEvaluation):
    """Aggregate mask metrics with per-field results in input order for bootstrap
    resampling.
    """

    fields: tuple[CiliumMaskFieldMetrics, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "fields", tuple(self.fields))


def _measure_field(field: CiliumMaskField) -> CiliumMaskFieldMetrics:
    shape = instance_canvas_shape(field.annotated_instances)
    if shape is None:
        shape = np.asarray(field.predicted_instances).shape
    predicted = _instance_foreground(field.predicted_instances, shape)
    annotated = _instance_foreground(field.annotated_instances, shape)
    dice, iou = _dice_iou(predicted, annotated)
    # Like Dice, clDice is undefined when neither mask has foreground and zero
    # when only one does.
    centerline_dice = (
        cl_dice(predicted, annotated) if predicted.any() or annotated.any() else None
    )
    if not predicted.any() or not annotated.any():
        assd_um: float | None = None
        hd95_um: float | None = None
    else:
        surface_summary = surface_distance_summary(
            np.ascontiguousarray(predicted, dtype=bool),
            np.ascontiguousarray(annotated, dtype=bool),
            field.pixel_size_um,
        )
        assd_um = float(surface_summary["average_symmetric_um"])
        hd95_um = float(surface_summary["percentile95_hausdorff_um"])
    predicted_components = _component_count(predicted)
    annotated_components = _component_count(annotated)
    return CiliumMaskFieldMetrics(
        sample_id=field.sample_id,
        dice=dice,
        iou=iou,
        cl_dice=centerline_dice,
        assd_um=assd_um,
        hd95_um=hd95_um,
        beta0_signed_error=predicted_components - annotated_components,
        predicted_components=predicted_components,
        annotated_components=annotated_components,
    )


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


@dataclass(frozen=True, kw_only=True)
class CiliumMaskPanel:
    """Benchmark panel for whole-image cilium mask overlap, surface distance, and β₀
    agreement.
    """

    stable_id: str = "cilium_mask"
    requires_measurement_profile: bool = False

    def evaluate(self, fields: Sequence[CiliumMaskField]) -> CiliumMaskResult:
        """Average whole-image agreement over contributing fields.

        Parameters
        ----------
        fields : Sequence[CiliumMaskField]
            Fields with predictions and annotations.

        Returns
        -------
        CiliumMaskResult
            Per-field values, means and contributing counts. A metric with no values
            has status ``no_contributing_fields``.

        Notes
        -----
        Dice is twice the intersection divided by the sum of foreground areas. IoU
        divides the intersection by the union. clDice is the harmonic mean of topology
        precision and sensitivity, the fractions of each skeleton inside the other
        foreground. It captures loss of connectivity along thin cilia. All three
        scores are absent for two empty masks and zero for one empty mask.

        ASSD averages pooled boundary distances in both directions. HD95 takes the
        larger directional 95th percentile. Both use
        :mod:`ciliascope.numerics.mask.surface_distance` with four-edge-neighbour
        background, including outside the image. Both require two nonempty masks.
        Pixel size scales each distance to micrometres.

        Every field contributes to mean signed and mean absolute β₀ error, where β₀
        counts 8-connected foreground components.

        References
        ----------
        cite-id: shit-2021-cldice
        Shit et al. 2021, clDice.
        """
        measured = [_measure_field(field) for field in fields]

        dice_values = [m.dice for m in measured if m.dice is not None]
        iou_values = [m.iou for m in measured if m.iou is not None]
        cl_dice_values = [m.cl_dice for m in measured if m.cl_dice is not None]
        assd_values = [m.assd_um for m in measured if m.assd_um is not None]
        hd95_values = [m.hd95_um for m in measured if m.hd95_um is not None]
        beta0_signed = [float(m.beta0_signed_error) for m in measured]
        beta0_abs = [abs(float(m.beta0_signed_error)) for m in measured]

        metrics: dict[str, float] = {}
        statuses: dict[str, str] = {}

        def _record(key: str, values: Sequence[float], count_key: str) -> None:
            value = _mean(values)
            if value is None:
                statuses[key] = "no_contributing_fields"
            else:
                metrics[key] = value
            metrics[count_key] = float(len(values))

        _record("val_cilium_mask_dice", dice_values, "val_cilium_mask_dice_contributing_fields")
        _record("val_cilium_mask_iou", iou_values, "val_cilium_mask_iou_contributing_fields")
        _record(
            "val_cilium_mask_cl_dice",
            cl_dice_values,
            "val_cilium_mask_cl_dice_contributing_fields",
        )
        _record("val_cilium_mask_assd_um", assd_values, "val_cilium_mask_assd_contributing_fields")
        _record("val_cilium_mask_hd95_um", hd95_values, "val_cilium_mask_hd95_contributing_fields")

        if measured:
            metrics["val_cilium_beta0_abs_error"] = float(np.mean(beta0_abs))
            metrics["val_cilium_beta0_signed_error"] = float(np.mean(beta0_signed))
        else:
            statuses["val_cilium_beta0_abs_error"] = "no_contributing_fields"
            statuses["val_cilium_beta0_signed_error"] = "no_contributing_fields"
        metrics["val_cilium_beta0_contributing_fields"] = float(len(measured))

        return CiliumMaskResult(metrics=metrics, statuses=statuses, fields=tuple(measured))
