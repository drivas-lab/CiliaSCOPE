"""Whole-image validation scoring for multi-head auxiliary networks.

nnU-Net's in-loop validation is patch-wise and segmentation-only, so the base head
needs a separate whole-image pass to produce its panel: base-endpoint-side accuracy
with its eligible denominator, beside the whole-image segmentation and instance
metrics. :func:`score_multihead_whole_image` runs the multi-head network over each
held-out image, assembles the segmentation and base planes at full resolution, and
feeds :class:`~ciliascope.training.nnunet.whole_image_validation_scoring.ConditionedValidationScorer`,
which implements every reduction. The network is passed in, so any module that
returns the ``seg`` and ``base_heatmap`` outputs can be scored.

The forward is the one whole-image inference uses
(:func:`~ciliascope.training.nnunet.whole_image_forward.predict_tiled_multihead`,
whose ``Notes`` give the tiling, weighting, mirroring and precision). The caller
passes the tile size and axes the checkpoint resolves to
(:mod:`ciliascope.training.nnunet.inference_mirroring`), so a scored panel
describes the predictor a user runs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ciliascope.training.nnunet.aux_base_side_records import base_side_records_for_item
from ciliascope.training.nnunet.whole_image_forward import (
    DEFAULT_TILE_STEP_SIZE,
    predict_tiled_multihead,
)
from ciliascope.training.nnunet.whole_image_validation_scoring import (
    ConditionedValidationScorer,
    MeasurementPanelSettings,
)

_CILIUM_CLASS_INDEX = 1


def forward_whole_image_heads(
    model,
    image_chw: np.ndarray,
    *,
    tile_size: tuple[int, int],
    mirror_axes: Sequence[int],
    step_size: float = DEFAULT_TILE_STEP_SIZE,
    use_gaussian: bool = True,
) -> dict[str, np.ndarray]:
    """Run unified single-pass tiled + Gaussian + mirroring-TTA forward for all heads.

    A thin wrapper of
    :func:`~ciliascope.training.nnunet.whole_image_forward.predict_tiled_multihead`,
    the tiler that held-out scoring, teacher-logit precomputation and the
    nnU-Net cilium runner's ensemble forward all run.

    Parameters
    ----------
    model
        The multi-head network.
    image_chw : np.ndarray
        Preprocessed ``(C, Y, X)`` image on the model grid.
    tile_size : tuple[int, int]
        Tile size, the plan's patch.
    mirror_axes : Sequence[int]
        Spatial axes to mirror over (0 = rows, 1 = columns); empty for none.
    step_size : float
        Tile step as a fraction of the tile.
    use_gaussian : bool
        Weight tiles by nnU-Net's Gaussian; uniform weights when false.

    Returns
    -------
    dict[str, np.ndarray]
        float32 planes on the input grid: ``seg_logits``, ``seg_probs``,
        ``base_logits`` and ``base_pred``, as
        :func:`~ciliascope.training.nnunet.whole_image_forward.predict_tiled_multihead`
        returns them.
    """
    return predict_tiled_multihead(
        model,
        image_chw,
        tile_size=tile_size,
        step_size=step_size,
        use_gaussian=use_gaussian,
        mirror_axes=mirror_axes,
    )


def score_multihead_whole_image(
    model,
    items: Iterable[tuple[np.ndarray, dict]],
    *,
    iou_threshold: float = 0.5,
    measurement_panel: MeasurementPanelSettings | None = None,
    tile_size: tuple[int, int],
    mirror_axes: Sequence[int],
    base_side_records: list[dict[str, object]] | None = None,
    model_spacing_um: Sequence[float] | None = None,
) -> dict[str, float]:
    """Score a multi-head network over held-out whole images and reduce once.

    Parameters
    ----------
    model
        The multi-head network.
    items : Iterable[tuple[np.ndarray, dict]]
        ``(image_chw, targets)`` pairs: a preprocessed ``(C, Y, X)`` image and
        the numpy ground-truth planes the multi-head target derivation
        produces, including ``cilium_instances`` and the endpoint-side base
        targets (``base_endpoint_candidates``, ``base_endpoint_target``,
        ``base_endpoint_valid``).
    iou_threshold : float
        Overlap threshold of the confidence-ordered matching behind
        ``val_cilium_ap50``.
    measurement_panel : MeasurementPanelSettings | None
        When given, matched cilia are also measured, and every item's targets
        must carry ``sample_id`` and ``pixel_size_um``.
    tile_size : tuple[int, int]
        The checkpoint's tile size.
    mirror_axes : Sequence[int]
        The checkpoint's mirroring axes; both as
        :func:`~ciliascope.training.nnunet.inference_mirroring.trainer_forward_settings`
        gives them.
    base_side_records : list[dict[str, object]] | None
        When given, one row per considered cilium of every item is appended
        to it, from the same base plane the panel scores
        (:func:`~ciliascope.training.nnunet.aux_base_side_records.base_side_records_for_item`);
        every item's targets must then carry its ``case_id``.
    model_spacing_um : Sequence[float] | None
        The item grid's spacing, used only for the rows' micrometre distances.

    Returns
    -------
    dict[str, float]
        The pooled
        :meth:`~ciliascope.training.nnunet.whole_image_validation_scoring.ConditionedValidationScorer.summary`
        over all items: the auxiliary panel plus the segmentation and instance
        metrics.

    Raises
    ------
    ValueError
        If an item carries no ``base_endpoint_candidates``; if a measurement
        panel is given and an item lacks ``sample_id`` or ``pixel_size_um``;
        if records are requested and an item lacks ``case_id``; and whatever
        the scorer and :func:`base_side_records_for_item` raise.
    """
    scorer = ConditionedValidationScorer(
        iou_threshold=iou_threshold,
        measurement_panel=measurement_panel,
    )
    scorer.reset()
    for image_chw, targets in items:
        planes = forward_whole_image_heads(
            model, image_chw, tile_size=tile_size, mirror_axes=mirror_axes
        )
        if "base_endpoint_candidates" not in targets:
            raise ValueError(
                "whole-image aux scoring expects endpoint-side base targets; "
                "the item carries no base_endpoint_candidates"
            )
        sample_id = None
        pixel_size_um = None
        if measurement_panel is not None:
            if "sample_id" not in targets or "pixel_size_um" not in targets:
                raise ValueError(
                    "this scoring run measures cilia but an item carries no sample id "
                    "and pixel size"
                )
            sample_id = str(targets["sample_id"])
            pixel_size_um = float(targets["pixel_size_um"])
        scorer.score_item(
            planes["seg_probs"],
            planes["base_pred"],
            np.asarray(targets["cilium_instances"]),
            base_endpoint_candidates=np.asarray(targets["base_endpoint_candidates"]),
            base_endpoint_target=np.asarray(targets["base_endpoint_target"]),
            base_endpoint_valid=np.asarray(targets["base_endpoint_valid"]),
            sample_id=sample_id,
            pixel_size_um=pixel_size_um,
        )
        if base_side_records is not None:
            if "case_id" not in targets:
                raise ValueError(
                    "per-cilium base-side records were requested but an item carries "
                    "no case_id to name its rows"
                )
            base_side_records.extend(
                base_side_records_for_item(
                    str(targets["case_id"]),
                    planes["base_pred"],
                    targets,
                    model_spacing_um=model_spacing_um,
                )
            )
    return scorer.summary()
