"""Apply a successful nucleus or cilium run to the current annotation state.

The merge itself (which pixels keep the person's work, which take the new
prediction, one piece per label, the prediction as placed, and keeping the
objects the image was opened with) is
:func:`ciliascope.inference.postprocess.run_merge.merge_run_result`. This
module gives it the section's pre-run snapshot, turns a refusal into the
status sentence, and for a cilium run names the parent-link and basal-body
records whose cilium changed and re-keys the run's predicted base points to
the labels their cilia took on the mask. The caller writes the outcome to the napari
layers and the annotation state.

A cilium run records the prediction as placed as the prior prediction and
as the imported pixels, so on an untouched image the layer equals the
recorded prediction and the next run does not report painted edits. A
nucleus run records its filtered prediction as placed as the baseline the
next run compares the layer against, for the same reason: a predicted
nucleus the merge gave a fresh label (its own label being carried by a
kept nucleus) would otherwise read as painted. A refused merge applies
nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ciliascope.data.labels import label_ids
from ciliascope.inference.postprocess.run_merge import (
    MergePolicy,
    RunMerge,
    merge_run_result,
    prediction_points_as_placed,
)
from ciliascope.instance_edit.normalize import SplitRecord
from ciliascope_napari.shared.copy.failure_text import user_facing_failure


# ---- inputs ------------------------------------------------------------


@dataclass(frozen=True)
class NucleusRunCurrentState:
    """Section's pre-run snapshot for the nucleus apply policy."""

    nucleus_mask_data: np.ndarray | None
    nucleus_imported_from_prediction_mask: np.ndarray | None
    prior_baseline: np.ndarray | None
    expected_shape: tuple[int, int]
    # The nucleus mask as it stood when the image was opened; its objects
    # are kept by a "Find" run.
    mask_when_opened: np.ndarray | None = None


@dataclass(frozen=True)
class CiliumRunCurrentState:
    """Section's pre-run snapshot for the cilium apply policy."""

    cilium_mask_data: np.ndarray | None
    cilium_imported_from_prediction_mask: np.ndarray | None
    prior_prediction: np.ndarray | None
    expected_shape: tuple[int, int]
    prior_parent_link_ids: tuple[int, ...] = ()
    prior_basal_body_ids: tuple[int, ...] = ()
    # The cilium mask as it stood when the image was opened; its objects
    # are kept by a "Find" run.
    mask_when_opened: np.ndarray | None = None


@dataclass(frozen=True)
class NucleusRunResult:
    """Pure shape of a successful nucleus runner result."""

    raw_prediction: np.ndarray
    filtered_prediction: np.ndarray
    source_model_id: str


@dataclass(frozen=True)
class CiliumRunResult:
    """Pure shape of a successful cilium runner result."""

    new_prediction: np.ndarray
    source_model_id: str
    # Each predicted cilium's base point, keyed by its label in
    # ``new_prediction``; empty for a run that predicts none.
    base_points: Mapping[int, tuple[float, float]] = field(default_factory=dict)


# ---- outcomes -----------------------------------------------------------


@dataclass(frozen=True)
class NucleusRunApplyOutcome:
    """The section reads this and applies it to its layer and state."""

    status: Literal["applied", "rejected"]
    failure_message: str | None = None
    new_mask_data: np.ndarray | None = None
    new_imported_from_prediction_mask: np.ndarray | None = None
    new_prediction_source_model_id: str | None = None
    # The filtered prediction as it was put on the layer: equal to the layer
    # wherever the layer took the prediction, and the filtered prediction's
    # value where the person's nuclei were kept. The array to record as the
    # filtered baseline.
    prediction_as_placed: np.ndarray | None = None
    needs_layer_creation: bool = False
    split_records: tuple[SplitRecord, ...] = ()
    removed_count: int = 0
    result_text: str = ""
    # The mask as opened, cut to the objects the run kept; the record to
    # hold for the next run (``None`` when there are none).
    mask_when_opened: np.ndarray | None = None
    prediction_taken_whole: bool = False


@dataclass(frozen=True)
class CiliumRunApplyOutcome:
    """The cilium analogue, with downstream-clear side-effect set."""

    status: Literal["applied", "rejected"]
    failure_message: str | None = None
    new_mask_data: np.ndarray | None = None
    new_imported_from_prediction_mask: np.ndarray | None = None
    new_prediction_source_model_id: str | None = None
    # The prediction as it was put on the layer: equal to the layer wherever
    # the layer took the prediction (a label in pieces given a label per
    # piece), and the model's value where the person's pixels were kept. The
    # array to record as the prior prediction and, on a first run, as the
    # imported pixels.
    prediction_as_placed: np.ndarray | None = None
    needs_layer_creation: bool = False
    split_records: tuple[SplitRecord, ...] = ()
    result_text: str = ""
    # The mask as opened, cut to the objects the run kept; the record to
    # hold for the next run (``None`` when there are none).
    mask_when_opened: np.ndarray | None = None
    parent_links_to_clear: tuple[int, ...] = ()
    basal_body_annotations_to_clear: tuple[int, ...] = ()
    # Whether the new mask is the prediction whole: no painted, imported
    # or opened cilium was kept beside it.
    prediction_taken_whole: bool = False
    # The run's predicted base points, keyed by the labels they ended up
    # with on the mask; empty when the run predicted none.
    placed_base_points: Mapping[int, tuple[float, float]] = field(default_factory=dict)


# ---- shared merge ------------------------------------------------------


def _merge_or_failure(noun: str, **kwargs) -> RunMerge | str:
    """The core merge's result, or the sentence its refusal or failure gives."""

    try:
        return merge_run_result(noun=noun, **kwargs)
    except ValueError as err:
        return user_facing_failure(f"{noun.capitalize()} run", err)


# ---- nucleus apply -----------------------------------------------------


def apply_nucleus_run_result(
    *,
    current: NucleusRunCurrentState,
    result: NucleusRunResult,
    merge_policy: MergePolicy,
) -> NucleusRunApplyOutcome:
    """Decide the post-run nucleus mask state from a successful runner.

    Returns a :class:`NucleusRunApplyOutcome`; the section writes the
    outcome into its napari layer and ``AnnotationState`` slots when
    ``status == "applied"`` and surfaces ``failure_message`` to
    the status label when ``status == "rejected"``.
    """

    raw = np.asarray(result.raw_prediction)
    filtered = np.asarray(result.filtered_prediction)
    merged = _merge_or_failure(
        "nucleus",
        merge_array=filtered,
        layer_mask_data=current.nucleus_mask_data,
        imported_mask=current.nucleus_imported_from_prediction_mask,
        prior_prediction=current.prior_baseline,
        expected_shape=current.expected_shape,
        merge_policy=merge_policy,
        check_ndim_2=True,
        merge_imported_when_no_layer=True,
        check_existing_layer_shape=False,
        seed_imported_from_new_when_no_layer=False,
        mask_when_opened=current.mask_when_opened,
    )
    if isinstance(merged, str):
        return NucleusRunApplyOutcome(status="rejected", failure_message=merged)

    # The primary shape check runs on ``raw`` for nucleus, but the merge
    # operates on ``filtered``; both come from the same runner so they
    # share a shape, and ``raw`` is kept only to compute removed_count.
    removed_count = max(len(label_ids(raw)) - len(label_ids(filtered)), 0)
    return NucleusRunApplyOutcome(
        status="applied",
        new_mask_data=merged.new_mask,
        new_imported_from_prediction_mask=(
            merged.new_imported_from_prediction_mask
        ),
        new_prediction_source_model_id=result.source_model_id,
        prediction_as_placed=merged.prediction_as_placed,
        needs_layer_creation=merged.needs_layer_creation,
        split_records=merged.split_records,
        removed_count=removed_count,
        result_text=merged.result_text,
        mask_when_opened=merged.mask_when_opened,
        prediction_taken_whole=merged.taken_from_prediction is None,
    )


# ---- cilium apply ------------------------------------------------------


def apply_cilium_run_result(
    *,
    current: CiliumRunCurrentState,
    result: CiliumRunResult,
    merge_policy: MergePolicy,
) -> CiliumRunApplyOutcome:
    """Decide the post-run cilium mask state from a successful runner.

    Mirrors :func:`apply_nucleus_run_result` plus the downstream-
    invalidation contract: when the outcome applies, the section
    clears parent-link and basal-body records only for cilium ids whose
    mask pixels changed, disappeared, or were split during merge
    normalization. The cilium-side existing-layer shape mismatch is a
    distinct rejection from the expected-shape mismatch checked before
    merge.
    """

    merged = _merge_or_failure(
        "cilium",
        merge_array=result.new_prediction,
        layer_mask_data=current.cilium_mask_data,
        imported_mask=current.cilium_imported_from_prediction_mask,
        prior_prediction=current.prior_prediction,
        expected_shape=current.expected_shape,
        merge_policy=merge_policy,
        check_ndim_2=False,
        merge_imported_when_no_layer=False,
        check_existing_layer_shape=True,
        seed_imported_from_new_when_no_layer=True,
        mask_when_opened=current.mask_when_opened,
    )
    if isinstance(merged, str):
        return CiliumRunApplyOutcome(status="rejected", failure_message=merged)

    stale_ids = _stale_cilium_record_ids(
        before=current.cilium_mask_data,
        after=merged.new_mask,
        candidate_ids=(
            set(current.prior_parent_link_ids)
            | set(current.prior_basal_body_ids)
        ),
        split_records=merged.split_records,
    )
    parent_clear = tuple(
        cilium_id
        for cilium_id in current.prior_parent_link_ids
        if int(cilium_id) in stale_ids
    )
    basal_clear = tuple(
        cilium_id
        for cilium_id in current.prior_basal_body_ids
        if int(cilium_id) in stale_ids
    )

    placed_base_points = (
        prediction_points_as_placed(
            result.base_points,
            prediction=result.new_prediction,
            merge=merged,
        )
        if result.base_points
        else {}
    )
    return CiliumRunApplyOutcome(
        status="applied",
        new_mask_data=merged.new_mask,
        new_imported_from_prediction_mask=(
            merged.new_imported_from_prediction_mask
        ),
        new_prediction_source_model_id=result.source_model_id,
        prediction_as_placed=merged.prediction_as_placed,
        needs_layer_creation=merged.needs_layer_creation,
        split_records=merged.split_records,
        result_text=merged.result_text,
        mask_when_opened=merged.mask_when_opened,
        parent_links_to_clear=parent_clear,
        basal_body_annotations_to_clear=basal_clear,
        prediction_taken_whole=merged.taken_from_prediction is None,
        placed_base_points=placed_base_points,
    )


# ---- helpers -----------------------------------------------------------


def _stale_cilium_record_ids(
    *,
    before: np.ndarray | None,
    after: np.ndarray,
    candidate_ids: set[int],
    split_records: tuple[SplitRecord, ...],
) -> set[int]:
    """Return record ids whose label pixels no longer identify the same mask."""

    if before is None:
        return {int(cilium_id) for cilium_id in candidate_ids}
    before_arr = np.asarray(before)
    after_arr = np.asarray(after)
    if before_arr.shape != after_arr.shape:
        return {int(cilium_id) for cilium_id in candidate_ids}
    stale = {int(record.source_id) for record in split_records}
    for raw_id in candidate_ids:
        cilium_id = int(raw_id)
        if cilium_id in stale:
            continue
        before_mask = before_arr == cilium_id
        after_mask = after_arr == cilium_id
        if not bool(np.any(before_mask)):
            stale.add(cilium_id)
            continue
        if not bool(np.any(after_mask)):
            stale.add(cilium_id)
            continue
        if not np.array_equal(before_mask, after_mask):
            stale.add(cilium_id)
    return stale


__all__ = (
    "CiliumRunApplyOutcome",
    "CiliumRunCurrentState",
    "CiliumRunResult",
    "MergePolicy",
    "NucleusRunApplyOutcome",
    "NucleusRunCurrentState",
    "NucleusRunResult",
    "apply_cilium_run_result",
    "apply_nucleus_run_result",
)
