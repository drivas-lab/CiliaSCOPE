"""Merge a fresh model prediction onto an editable mask under ``"auto"`` (preserve
edits, imports, and opened objects) or ``"replace_all"``.

Enforces one 8-connected piece per label, refuses label-dtype overflow, and records
``prediction_as_placed`` and retained ``mask_when_opened`` for subsequent runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage

from ciliascope.errors import InputRefusal
from ciliascope.inference.postprocess.smart_merge import (
    erased_since_opening,
    labels_present_since_opening,
    merge_prediction_keeping_work,
    pixels_taken_from_prediction,
)
from ciliascope.instance_edit.normalize import SplitRecord, split_multicomponent_ids

MergePolicy = Literal["auto", "replace_all"]

_PLURALS = {"nucleus": "nuclei", "cilium": "cilia"}


@dataclass(frozen=True)
class RunMerge:
    """Outcome of ``merge_run_result``: one-piece ``new_mask``, updated
    ``new_imported_from_prediction_mask``, ``prediction_as_placed``,
    ``needs_layer_creation``, ``split_records``, ``result_text``, retained
    ``mask_when_opened``, and ``taken_from_prediction`` (``None`` when taken whole).
    """

    new_mask: np.ndarray
    new_imported_from_prediction_mask: np.ndarray | None
    prediction_as_placed: np.ndarray
    needs_layer_creation: bool
    split_records: tuple[SplitRecord, ...]
    result_text: str
    mask_when_opened: np.ndarray | None = None
    taken_from_prediction: np.ndarray | None = None


def prediction_points_as_placed(
    points: Mapping[int, tuple[float, float]],
    *,
    prediction: np.ndarray,
    merge: RunMerge,
) -> dict[int, tuple[float, float]]:
    """Re-key ``(row, col)`` points from ``prediction`` labels to ``merge.new_mask``
    labels via ``points_following_labels``. Raises ``ValueError`` on shape mismatch.
    """

    return points_following_labels(
        points,
        before=prediction,
        after=merge.new_mask,
        taken=merge.taken_from_prediction,
    )


def points_following_labels(
    points: Mapping[int, tuple[float, float]],
    *,
    before: np.ndarray,
    after: np.ndarray,
    taken: np.ndarray | None = None,
) -> dict[int, tuple[float, float]]:
    """Re-key ``(row, col)`` points from ``before`` labels to ``after`` labels for
    objects retained whole (and inside ``taken`` when given).

    Maps each retained object via the label in ``after`` at its pixel nearest the
    point in ascending key order (later key wins on collision). Raises ``ValueError``
    on shape mismatch.
    """

    prediction = np.asarray(before)
    new_mask = np.asarray(after)
    if prediction.shape != new_mask.shape:
        raise ValueError(
            f"prediction shape {prediction.shape} does not match the merged mask "
            f"{new_mask.shape}"
        )
    if taken is not None:
        taken = np.asarray(taken, dtype=bool)
    boxes = ndimage.find_objects(prediction.astype(np.int64, copy=False))
    placed: dict[int, tuple[float, float]] = {}
    for model_id, (row, col) in sorted(points.items()):
        model_id = int(model_id)
        if model_id < 1 or model_id > len(boxes) or boxes[model_id - 1] is None:
            continue
        box = boxes[model_id - 1]
        cilium = prediction[box] == model_id
        held = new_mask[box] != 0
        if taken is not None:
            held &= taken[box]
        if not np.all(held[cilium]):
            continue
        rows, cols = np.nonzero(cilium)
        rows = rows + box[0].start
        cols = cols + box[1].start
        nearest = int(np.argmin((rows - float(row)) ** 2 + (cols - float(col)) ** 2))
        placed_id = int(new_mask[rows[nearest], cols[nearest]])
        placed[placed_id] = (float(row), float(col))
    return placed


def layer_differs_from_prediction(
    *,
    current_final: np.ndarray,
    prior_prediction: np.ndarray | None,
) -> bool:
    """Whether the mask holds pixels the prior prediction did not put there.

    With no prior prediction, any foreground pixel is a person's.
    """

    current = np.asarray(current_final)
    if prior_prediction is None:
        return bool(np.any(current != 0))
    prior = np.asarray(prior_prediction)
    if current.shape != prior.shape:
        return True
    return not np.array_equal(current.astype(prior.dtype, copy=False), prior)


def label_dtype_overflow(data: np.ndarray, layer_dtype: np.dtype) -> int | None:
    """Return the maximum label in ``data`` if it exceeds ``layer_dtype``'s integer max,
    else ``None``.
    """

    arr = np.asarray(data)
    if not np.issubdtype(layer_dtype, np.integer) or arr.size == 0:
        return None
    max_id = int(arr.max())
    layer_max = int(np.iinfo(layer_dtype).max)
    return max_id if max_id > layer_max else None


def _pixels_text(shape: tuple[int, ...]) -> str:
    """An array's size as a person reads it: ``2032 x 2432 pixels`` (rows x columns)."""

    return " x ".join(str(int(extent)) for extent in shape) + " pixels"


def too_many_labels_refusal(noun: str, layer_dtype: np.dtype) -> InputRefusal:
    """The refusal for pieces given new labels that the mask's type cannot hold."""

    plural = _PLURALS.get(noun, f"{noun}s")
    return InputRefusal(
        f"there are more separate {plural} than the {noun} mask can label "
        f"(at most {int(np.iinfo(layer_dtype).max)}); merge or erase some "
        f"{plural} and try again"
    )


def kept_work_phrase(
    *,
    has_edits: bool,
    has_imported: bool,
    has_opened: bool = False,
    noun: str = "object",
) -> str:
    """Format which kept-work categories (painted edits, imported prediction pixels,
    opened objects) a merge preserved. Defaults to ``"painted edits"``.
    """

    plural = _PLURALS.get(noun, f"{noun}s")
    parts: list[str] = []
    if has_edits:
        parts.append("painted edits")
    if has_imported:
        parts.append("imported prediction pixels")
    if has_opened:
        parts.append(f"the {plural} the image was opened with")
    if not parts:
        parts.append("painted edits")
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def preservation_result_text(
    *,
    has_edits: bool,
    has_imported: bool,
    has_opened: bool = False,
    noun: str = "object",
) -> str:
    """The result clause for a merge that kept a person's work."""

    phrase = kept_work_phrase(
        has_edits=has_edits,
        has_imported=has_imported,
        has_opened=has_opened,
        noun=noun,
    )
    return f"Kept {phrase} where possible"


def check_run_result(
    noun: str,
    prediction: np.ndarray,
    expected_shape: tuple[int, int],
    *,
    check_ndim_2: bool = True,
) -> None:
    """Raise ``InputRefusal`` if ``prediction`` is not 2-D (when ``check_ndim_2``), does
    not match ``expected_shape``, or is not ``uint16``.
    """

    array = np.asarray(prediction)
    image_size = _pixels_text(expected_shape)
    if check_ndim_2 and array.ndim != 2:
        raise InputRefusal(
            f"The model returned a {noun} mask that is not one plane of pixels for an "
            f"image of {image_size}; nothing was changed."
        )
    if array.shape != expected_shape:
        raise InputRefusal(
            f"The model returned a {noun} mask of {_pixels_text(array.shape)} for an "
            f"image of {image_size}; nothing was changed."
        )
    if array.dtype != np.uint16:
        # A label mask holds 16-bit whole-number labels; a mask of another
        # type (floats, a wider integer) is not converted, since that would
        # change or wrap the labels the model returned.
        raise InputRefusal(
            f"The model returned a {noun} mask of {array.dtype} values rather than the "
            "16-bit whole-number labels a mask holds; nothing was changed."
        )


def merge_run_result(
    *,
    noun: str,
    merge_array: np.ndarray,
    layer_mask_data: np.ndarray | None,
    imported_mask: np.ndarray | None,
    prior_prediction: np.ndarray | None,
    expected_shape: tuple[int, int],
    merge_policy: MergePolicy,
    check_ndim_2: bool,
    merge_imported_when_no_layer: bool,
    check_existing_layer_shape: bool,
    seed_imported_from_new_when_no_layer: bool,
    mask_when_opened: np.ndarray | None = None,
) -> RunMerge:
    """Merge ``merge_array`` into ``layer_mask_data`` under ``merge_policy`` (``"auto"``
    or ``"replace_all"``), returning ``RunMerge``.

    Validates prediction shape/dtype (``uint16``), optional existing/opened mask
    shapes, and label-dtype capacity (raising ``InputRefusal`` on violations),
    preserves touched, imported, and opened objects under ``"auto"``, splits
    multi-component labels into 8-connected pieces, and computes
    ``prediction_as_placed`` and updated imported/opened masks.
    """

    array = np.asarray(merge_array)
    check_run_result(noun, array, expected_shape, check_ndim_2=check_ndim_2)

    layer_dtype = (
        layer_mask_data.dtype if layer_mask_data is not None else np.dtype(np.uint16)
    )
    needs_layer_creation = layer_mask_data is None
    splits: tuple[SplitRecord, ...] = ()
    # Pixels whose value on the mask came from the new prediction; ``None``
    # when the prediction was taken whole.
    taken_from_prediction: np.ndarray | None = None
    # The mask as opened, cut to the objects this run kept as present since
    # opening; ``None`` when the run kept none of them.
    opened_after: np.ndarray | None = None

    has_imported = (
        imported_mask is not None and np.any(np.asarray(imported_mask) != 0)
    )

    if needs_layer_creation and not (merge_imported_when_no_layer and has_imported):
        # No mask, and either no imported pixels to keep or this run does
        # not merge imported pixels onto a fresh mask: the new prediction
        # becomes the mask whole.
        new_mask = array.astype(layer_dtype, copy=False)
        if merge_imported_when_no_layer and merge_policy == "replace_all":
            result_text = "Fresh mask written"
        else:
            result_text = "Mask created"
    else:
        if needs_layer_creation:
            # No mask yet but imported pixels exist: merge against an empty
            # mask so the imported pixels are kept against the prediction.
            current_final = np.zeros(array.shape, dtype=array.dtype)
        else:
            current_final = np.asarray(layer_mask_data)
            if check_existing_layer_shape and current_final.shape != array.shape:
                raise InputRefusal(
                    f"The {noun} mask already on the image is "
                    f"{_pixels_text(current_final.shape)} and the model's prediction "
                    f"{_pixels_text(array.shape)}; nothing was changed."
                )
            layer_dtype = current_final.dtype
        has_edits = layer_differs_from_prediction(
            current_final=current_final,
            prior_prediction=prior_prediction,
        )
        if prior_prediction is None:
            old_prediction = np.zeros_like(array)
        else:
            old_prediction = np.asarray(prior_prediction)
        opened: np.ndarray | None = None
        opened_labels = np.zeros(0, dtype=current_final.dtype)
        if mask_when_opened is not None and not needs_layer_creation:
            opened = np.asarray(mask_when_opened)
            if opened.shape != current_final.shape:
                plural = _PLURALS.get(noun, f"{noun}s")
                raise InputRefusal(
                    f"The record of the {plural} on the image when it was opened is "
                    f"{_pixels_text(opened.shape)} and the {noun} mask "
                    f"{_pixels_text(current_final.shape)}; nothing was changed."
                )
            opened_labels = labels_present_since_opening(current_final, opened)
            # An object the image was opened with that the person has since
            # erased is a painted edit, also where no prediction was recorded.
            has_edits = has_edits or bool(
                np.any(erased_since_opening(current_final, opened))
            )
        has_opened = opened_labels.size > 0

        if merge_policy == "replace_all" or not (
            has_edits or has_imported or has_opened
        ):
            new_mask = array.astype(layer_dtype, copy=False)
            if needs_layer_creation:
                result_text = "Mask created"
            elif merge_policy == "replace_all":
                result_text = "Fresh mask written"
            elif prior_prediction is None:
                result_text = "Mask created"
            else:
                result_text = "Mask replaced"
        else:
            merge = merge_prediction_keeping_work(
                old_prediction=old_prediction,
                current_final=current_final.astype(array.dtype, copy=False),
                new_prediction=array,
                imported_from_prediction=imported_mask,
                mask_when_opened=(
                    None if opened is None else opened.astype(array.dtype, copy=False)
                ),
            )
            merged = merge.mask.astype(layer_dtype, copy=False)
            # A predicted object given a fresh label counts as taken, so the
            # prediction as placed carries that label and a later run does
            # not read it as a painted edit.
            taken_from_prediction = pixels_taken_from_prediction(merge, array)
            # The merged mask is made one piece per label. Its new labels
            # start above every label in it, so a piece never takes the
            # label of a painted object.
            new_mask, raw_splits = split_multicomponent_ids(merged)
            if label_dtype_overflow(new_mask, layer_dtype) is not None:
                raise too_many_labels_refusal(noun, layer_dtype)
            new_mask = new_mask.astype(layer_dtype, copy=False)
            splits = tuple(raw_splits)
            result_text = preservation_result_text(
                has_edits=has_edits,
                has_imported=has_imported,
                has_opened=has_opened,
                noun=noun,
            )
            if has_opened:
                # The objects kept as present since opening keep their labels
                # and pixels, and a predicted object sharing a label with one
                # is given a fresh label, so the mask as opened, cut to those
                # objects, still describes them on the next run.
                opened_after = np.where(
                    np.isin(opened, opened_labels), opened, 0
                ).astype(opened.dtype, copy=False)

    if taken_from_prediction is None:
        # The prediction taken whole is made one piece per label, as the
        # merge above does for its result.
        split_mask, raw_splits = split_multicomponent_ids(np.asarray(new_mask))
        if raw_splits:
            if label_dtype_overflow(split_mask, layer_dtype) is not None:
                raise too_many_labels_refusal(noun, layer_dtype)
            new_mask = split_mask.astype(layer_dtype, copy=False)
            splits = tuple(raw_splits)
        prediction_as_placed = np.asarray(new_mask).copy()
    else:
        # Where the mask took the prediction it holds the prediction as
        # placed, pieces relabelled; elsewhere the person's pixels were kept
        # and the model's value is what was predicted there.
        prediction_as_placed = np.where(taken_from_prediction, np.asarray(new_mask), array)

    if merge_policy == "replace_all":
        new_imported = None
    elif imported_mask is not None:
        new_imported = np.where(
            np.asarray(new_mask) != 0,
            np.asarray(imported_mask),
            0,
        ).astype(np.asarray(imported_mask).dtype, copy=False)
    elif seed_imported_from_new_when_no_layer and needs_layer_creation:
        new_imported = np.asarray(new_mask).copy()
    else:
        new_imported = None

    return RunMerge(
        new_mask=new_mask,
        new_imported_from_prediction_mask=new_imported,
        prediction_as_placed=prediction_as_placed,
        needs_layer_creation=needs_layer_creation,
        split_records=splits,
        result_text=result_text,
        mask_when_opened=opened_after,
        taken_from_prediction=taken_from_prediction,
    )


__all__ = (
    "MergePolicy",
    "RunMerge",
    "check_run_result",
    "kept_work_phrase",
    "label_dtype_overflow",
    "layer_differs_from_prediction",
    "merge_run_result",
    "points_following_labels",
    "prediction_points_as_placed",
    "preservation_result_text",
    "too_many_labels_refusal",
)
