"""Benchmark cilium measurement panel over matched instance masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ciliascope.benchmarking.metrics.matching import InstanceMasks, instance_canvas_shape
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.benchmarking.metrics.cilium_measurement_error import (
    FieldMeasurementErrors,
    PANEL_MEASUREMENT_COLUMNS,
    measure_field_pairs_at_thresholds,
    panel_metrics,
    panel_profile_provenance,
)

from .base import PanelEvaluation, threshold_suffix


@dataclass(frozen=True)
class CiliumMeasurementField:
    """One field for cilium measurement-error evaluation at ``pixel_size_um`` µm/px.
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
class CiliumMeasurementResult(PanelEvaluation):
    """Aggregate cilium measurement-error metrics plus ``fields_by_threshold`` records."""

    fields_by_threshold: dict[float, tuple[FieldMeasurementErrors, ...]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "fields_by_threshold",
            {
                float(threshold): tuple(records)
                for threshold, records in self.fields_by_threshold.items()
            },
        )


@dataclass(frozen=True, kw_only=True)
class CiliumMeasurementPanel:
    """Benchmark panel comparing ``columns`` on Hungarian-matched cilia using
    ``profile`` at each threshold in ``match_thresholds``.
    """

    profile: MeasurementProfile
    match_thresholds: tuple[float, ...] = (0.5, 0.3)
    columns: tuple[str, ...] = PANEL_MEASUREMENT_COLUMNS
    stable_id: str = "cilium_measurement"
    requires_measurement_profile: bool = True

    def evaluate(
        self, fields: Sequence[CiliumMeasurementField]
    ) -> CiliumMeasurementResult:
        """Measure matched cilia across ``fields`` at each threshold and return
        ``panel_metrics``, field records, and profile provenance.
        """
        fields_by_threshold: dict[float, list[FieldMeasurementErrors]] = {
            float(threshold): [] for threshold in self.match_thresholds
        }
        for field_view in fields:
            measured = measure_field_pairs_at_thresholds(
                field_view.predicted_instances,
                field_view.annotated_instances,
                profile=self.profile,
                pixel_size_um=float(field_view.pixel_size_um),
                sample_id=field_view.sample_id,
                iou_thresholds=self.match_thresholds,
                columns=self.columns,
            )
            for threshold, record in measured.items():
                fields_by_threshold[float(threshold)].append(record)

        metrics: dict[str, float] = {}
        for threshold, threshold_fields in fields_by_threshold.items():
            metrics.update(
                panel_metrics(
                    threshold_fields,
                    suffix=threshold_suffix(threshold),
                    columns=self.columns,
                )
            )
        return CiliumMeasurementResult(
            metrics=metrics,
            provenance={
                "measurement_profile": panel_profile_provenance(
                    self.profile,
                    columns=self.columns,
                )
            },
            fields_by_threshold={
                threshold: tuple(records)
                for threshold, records in fields_by_threshold.items()
            },
        )
