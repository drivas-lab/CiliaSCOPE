"""Post-processing applied to every supervised inference result before callers see it:
sidecar parsing, cilium length bounds, and one-piece nucleus enforcement.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.data.label_dtype import ensure_uint16_label_range
from ciliascope.inference.base_side_result import (
    PredictedBaseSide,
    read_predicted_base_side,
)
from ciliascope.inference.conditioned_cascade_result import (
    ConditionedCascadeResult,
    read_conditioned_cascade_result,
)
from ciliascope.inference.postprocess.cilium_detection_bounds import (
    apply_cilium_length_bounds,
    bound_cilium_labels_with_id_map,
    rewrite_cascade_sidecar_under_bounds,
)
from ciliascope.io.yaml_files import write_yaml
from ciliascope.inference.postprocess.nucleus_postprocess import (
    nucleus_labels_one_piece_each,
)
from ciliascope.io.formats.ome_tiff import write_ome_tiff
from ciliascope.runtime.results import SupervisedInferenceResult
from ciliascope.runtime.runner_contract import get_inference_runner


def finalize_supervised_result(
    result: SupervisedInferenceResult,
    *,
    pixel_size_um: float,
    cilium_length_bounds: CiliumLengthBounds,
) -> SupervisedInferenceResult:
    """Parse ``cascade`` and ``base_side`` sidecars, apply ``cilium_length_bounds`` for
    cilium runners, and enforce one-piece labels for nucleus runners at
    ``pixel_size_um`` (µm/px).

    Rewrites on-disk label OME-TIFFs and sidecars whenever a step modifies them so
    disk and returned values stay identical.
    """

    result = replace(
        result,
        cascade=_cascade_result_from_sidecar(result.result_sidecar_path),
        base_side=_base_side_from_sidecar(result.result_sidecar_path),
    )
    result = _with_cilium_detection_bounds(
        result, pixel_size_um=pixel_size_um, bounds=cilium_length_bounds
    )
    return _with_one_piece_per_nucleus_label(result, pixel_size_um=pixel_size_um)


def _cascade_result_from_sidecar(
    sidecar_path: Path | None,
) -> ConditionedCascadeResult | None:
    """Read a conditioned-cascade sidecar from ``sidecar_path`` if present and of that
    kind, else ``None``.
    """

    if sidecar_path is None:
        return None
    return read_conditioned_cascade_result(sidecar_path)


def _base_side_from_sidecar(sidecar_path: Path | None) -> PredictedBaseSide | None:
    """Resolve a child's result sidecar into predicted base points, if it holds them."""

    if sidecar_path is None:
        return None
    return read_predicted_base_side(sidecar_path)


def _runner_segments_cilia(runner_id: str) -> bool:
    """Return whether registered ``runner_id`` declares ``target_role == "cilium"``
    (``False`` if unregistered or unset).
    """

    try:
        spec = get_inference_runner(runner_id)
    except KeyError:
        return False
    return spec.target_role == "cilium"


def _runner_segments_nuclei(runner_id: str) -> bool:
    """Whether the runner declares that what it segments is nuclei."""

    try:
        spec = get_inference_runner(runner_id)
    except KeyError:
        return False
    return spec.target_role == "nucleus"


def _with_one_piece_per_nucleus_label(
    result: SupervisedInferenceResult, *, pixel_size_um: float
) -> SupervisedInferenceResult:
    """Enforce one 8-connected piece per nucleus label on ``target_role == "nucleus"``
    results, rewriting ``output_labels_path`` when modified.
    """

    if result.prediction is None:
        return result
    if not _runner_segments_nuclei(result.runner_id):
        return result
    labels = np.asarray(result.prediction)
    if labels.ndim != 2:
        return result
    pieces = nucleus_labels_one_piece_each(labels)
    if pieces.labels is labels:
        return result
    if result.output_labels_path is not None:
        path = Path(result.output_labels_path)
        if path.is_file():
            write_ome_tiff(path, pieces.labels, pixel_size_um=pixel_size_um)
    return replace(
        result,
        prediction=pieces.labels,
        nucleus_stray_pieces_dropped=pieces.stray_pieces_dropped,
    )


def _with_cilium_detection_bounds(
    result: SupervisedInferenceResult,
    *,
    pixel_size_um: float,
    bounds: CiliumLengthBounds,
) -> SupervisedInferenceResult:
    """Apply ``bounds`` to ``target_role == "cilium"`` results at ``pixel_size_um``
    (µm/px), remapping cascade or base-side outputs and rewriting changed files on
    disk. Preserves an existing cascade ``cilium_length_bounds`` report when bounds
    match and a fresh pass drops nothing. It casts surviving labels back to
    ``uint16``.
    """

    if result.prediction is None:
        return result
    if not _runner_segments_cilia(result.runner_id):
        return result

    cascade = result.cascade
    if cascade is not None:
        prior = cascade.provenance.cilium_length_bounds
        bounded = apply_cilium_length_bounds(
            cascade,
            np.asarray(result.prediction),
            pixel_size_um=pixel_size_um,
            bounds=bounds,
        )
        labels, report = bounded.cilium_labels, bounded.report
        if (
            prior is not None
            and not report.dropped_anything
            and prior.minimum_length_um == report.minimum_length_um
            and prior.maximum_length_um == report.maximum_length_um
        ):
            return replace(result, prediction=labels, cilium_length_bounds=prior)
        rewrite_cascade_sidecar_under_bounds(bounded)
        updated = replace(result, cascade=bounded.cascade)
    else:
        labels, report, id_map = bound_cilium_labels_with_id_map(
            np.asarray(result.prediction),
            pixel_size_um=pixel_size_um,
            bounds=bounds,
        )
        updated = result
        if result.base_side is not None and report.dropped_anything:
            # A base point is keyed by its cilium's label, so it follows the
            # renumbering, and a dropped cilium takes its point with it. The
            # run's sidecar is rewritten so the run directory stays consistent.
            base_side = result.base_side.with_cilium_ids_remapped(id_map)
            if base_side.sidecar_path is not None and base_side.sidecar_path.is_file():
                write_yaml(base_side.sidecar_path, base_side.to_payload())
            updated = replace(result, base_side=base_side)

    # The filter returns the smallest dtype that holds the surviving ids;
    # harness label files are ``uint16`` throughout, so the returned array
    # and the rewritten file are both cast back and stay identical.
    labels = ensure_uint16_label_range(labels, source="cilium detection bounds")
    if report.dropped_anything:
        if result.output_labels_path is not None:
            path = Path(result.output_labels_path)
            if path.is_file():
                write_ome_tiff(path, labels, pixel_size_um=pixel_size_um)
    return replace(updated, prediction=labels, cilium_length_bounds=report)


__all__ = ["finalize_supervised_result"]
