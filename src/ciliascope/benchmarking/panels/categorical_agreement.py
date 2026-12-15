"""Benchmark categorical edge-contact agreement over matched nuclei."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
)
from ciliascope.hashing import hash_sample_array

from .base import PanelEvaluation
from .nucleus_measurement import (
    EDGE_SUMMARY_COLUMNS,
    MATCHED_EDGE_PAIR_COLUMNS,
    MEASUREMENT_IOU_THRESHOLDS,
    NucleusMeasurementField,
    build_measurement_agreement_rows,
    current_nucleus_measurement_identity,
    measure_nucleus_label_image,
    summarize_measurement_agreement,
)


@dataclass(frozen=True)
class CategoricalAgreementResult(PanelEvaluation):
    """Nucleus edge-contact agreement panel result carrying per-pair ``edge_rows`` and
    ``summary_rows``.
    """

    edge_rows: tuple[dict[str, object], ...] = ()
    summary_rows: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "edge_rows", tuple(dict(row) for row in self.edge_rows))
        object.__setattr__(self, "summary_rows", tuple(dict(row) for row in self.summary_rows))


@dataclass(frozen=True, kw_only=True)
class CategoricalAgreementPanel:
    """Benchmark panel for nucleus edge-contact agreement at fixed ``match_thresholds ==
    (0.3, 0.5)`` (raises ``ValueError`` otherwise).
    """

    stable_id: str = "categorical_agreement"
    requires_measurement_profile: bool = False
    match_thresholds: tuple[float, ...] = MEASUREMENT_IOU_THRESHOLDS

    def __post_init__(self) -> None:
        if tuple(float(value) for value in self.match_thresholds) != MEASUREMENT_IOU_THRESHOLDS:
            raise ValueError(
                "categorical_agreement match_thresholds must be exactly (0.3, 0.5)"
            )

    def evaluate(self, fields: Sequence[NucleusMeasurementField]) -> CategoricalAgreementResult:
        """Measure matched nuclei and compute per-annotator and pooled edge-contact
        agreement fractions.

        Reports ``None`` when no comparable pairs exist. Raises ``ValueError`` if
        ``fields`` is empty.
        """
        if not fields:
            raise ValueError("fields must be non-empty")

        fov_rows: list[dict[str, object]] = []
        pair_rows: list[dict[str, object]] = []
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
            )
            reference_measurements = measure_nucleus_label_image(
                sample_id=field.sample_id,
                annotator=field.annotator,
                instance_role="reference",
                labels=field.annotated_instances,
                pixel_size_um=field.pixel_size_um,
                array_sha256=hash_sample_array(field.annotated_instances),
                dapi_source=field.dapi_source,
            )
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

        _per_annotator, _pooled, edge_summary = summarize_measurement_agreement(
            fov_rows=fov_rows,
            pair_rows=pair_rows,
            edge_rows=edge_rows,
            annotators=ordered_annotators,
        )
        return CategoricalAgreementResult(
            metrics={},
            provenance={
                "measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
                "measurement_contract_version": NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
                "measurement_code_identity": current_nucleus_measurement_identity(),
                "edge_pair_columns": MATCHED_EDGE_PAIR_COLUMNS,
                "edge_summary_columns": EDGE_SUMMARY_COLUMNS,
            },
            edge_rows=tuple(edge_rows),
            summary_rows=tuple(edge_summary),
        )
