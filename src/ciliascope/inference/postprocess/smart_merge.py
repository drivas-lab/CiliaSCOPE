"""Object-wise merge of a new prediction with annotator edits, imported prediction
pixels, and objects present when the image was opened.

Keeps touched/opened objects whole and erased pixels empty, excludes overlapping
predicted objects whole, and renumbers label clashes above all existing labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.errors import InputRefusal


@dataclass(frozen=True)
class PredictionMerge:
    """Merged label ``mask`` (in the current mask's dtype) and boolean ``kept`` pixel
    mask.
    """

    mask: np.ndarray
    kept: np.ndarray


def smart_merge_prediction(
    *,
    old_prediction: np.ndarray,
    current_final: np.ndarray,
    new_prediction: np.ndarray,
    imported_from_prediction: np.ndarray | None = None,
    mask_when_opened: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``merge_prediction_keeping_work(...).mask`` preserving annotator edits,
    imports, and opened objects.
    """

    return merge_prediction_keeping_work(
        old_prediction=old_prediction,
        current_final=current_final,
        new_prediction=new_prediction,
        imported_from_prediction=imported_from_prediction,
        mask_when_opened=mask_when_opened,
    ).mask


def merge_prediction_keeping_work(
    *,
    old_prediction: np.ndarray,
    current_final: np.ndarray,
    new_prediction: np.ndarray,
    imported_from_prediction: np.ndarray | None = None,
    mask_when_opened: np.ndarray | None = None,
) -> PredictionMerge:
    """Merge ``new_prediction`` into ``current_final`` object-by-object, returning
    ``PredictionMerge`` in ``current_final``'s dtype.

    Treats pixels differing from ``old_prediction``, nonzero
    ``imported_from_prediction``, and pixels erased from ``mask_when_opened`` as
    touched. Keeps touched and opened objects whole, drops any overlapping predicted
    object whole, and renumbers clashing predicted labels. Raises ``ValueError`` on
    shape mismatch or if merged labels cannot be represented in
    ``current_final.dtype``.
    """

    old_prediction = np.asarray(old_prediction)
    current_final = np.asarray(current_final)
    new_prediction = np.asarray(new_prediction)

    if (
        old_prediction.shape != current_final.shape
        or current_final.shape != new_prediction.shape
    ):
        raise ValueError(
            "smart_merge_prediction requires all three masks to share "
            "the same shape; got "
            f"{old_prediction.shape}, {current_final.shape}, "
            f"{new_prediction.shape}"
        )
    if imported_from_prediction is not None:
        imported_from_prediction = np.asarray(imported_from_prediction)
        if imported_from_prediction.shape != current_final.shape:
            raise ValueError(
                "smart_merge_prediction requires imported_from_prediction "
                "to share the same shape as the masks; got "
                f"{imported_from_prediction.shape} and {current_final.shape}"
            )
    if mask_when_opened is not None:
        mask_when_opened = np.asarray(mask_when_opened)
        if mask_when_opened.shape != current_final.shape:
            raise ValueError(
                "smart_merge_prediction requires mask_when_opened to share "
                "the same shape as the masks; got "
                f"{mask_when_opened.shape} and {current_final.shape}"
            )

    touched = old_prediction != current_final
    if imported_from_prediction is not None:
        touched = touched | (imported_from_prediction != 0)
    if mask_when_opened is not None:
        touched = touched | erased_since_opening(current_final, mask_when_opened)
    # An object counts as edited when any of its pixels was painted, relabelled
    # or erased, so its labels are read from both masks at the touched pixels.
    kept_labels = np.union1d(
        current_final[touched & (current_final != 0)],
        old_prediction[touched & (old_prediction != 0)],
    )
    if mask_when_opened is not None:
        kept_labels = np.union1d(
            kept_labels,
            labels_present_since_opening(current_final, mask_when_opened),
        )
    kept_labels = kept_labels.astype(current_final.dtype, copy=False)
    kept = touched | np.isin(current_final, kept_labels)
    overlapping = np.unique(new_prediction[kept & (new_prediction != 0)])
    taken = np.where(np.isin(new_prediction, overlapping), 0, new_prediction)
    merged = np.where(kept, current_final, _renumber_clashes(taken, kept_labels))
    if merged.dtype == current_final.dtype:
        return PredictionMerge(mask=merged, kept=kept)
    if np.issubdtype(merged.dtype, np.integer) and np.issubdtype(
        current_final.dtype,
        np.integer,
    ):
        target_info = np.iinfo(current_final.dtype)
        merged_min = int(merged.min()) if merged.size else 0
        merged_max = int(merged.max()) if merged.size else 0
        if merged_min < target_info.min or merged_max > target_info.max:
            raise ValueError(
                "smart_merge_prediction result contains labels that cannot be "
                f"represented by {current_final.dtype}"
            )
        return PredictionMerge(
            mask=merged.astype(current_final.dtype, copy=False), kept=kept
        )
    if not np.can_cast(merged.dtype, current_final.dtype, casting="safe"):
        raise ValueError(
            "smart_merge_prediction result dtype cannot be represented by "
            f"{current_final.dtype}"
        )
    return PredictionMerge(mask=merged.astype(current_final.dtype, copy=False), kept=kept)


def pixels_taken_from_prediction(merge: PredictionMerge, prediction: np.ndarray) -> np.ndarray:
    """Return boolean pixels where ``merge.mask`` came from ``prediction`` (equal to
    ``prediction``, or nonzero outside ``merge.kept``).
    """

    merged = np.asarray(merge.mask)
    return (merged == np.asarray(prediction)) | (~merge.kept & (merged != 0))


def prediction_as_placed(
    final_mask: np.ndarray,
    merge: PredictionMerge,
    prediction: np.ndarray,
) -> np.ndarray:
    """Build the prior-prediction array to record after merging and splitting:
    ``final_mask`` on taken pixels, ``prediction`` elsewhere.
    """

    taken = pixels_taken_from_prediction(merge, prediction)
    return np.where(taken, np.asarray(final_mask), np.asarray(prediction))


def labels_present_since_opening(
    current_final: np.ndarray,
    mask_when_opened: np.ndarray | None,
) -> np.ndarray:
    """Return sorted labels on ``current_final`` that still share at least one nonzero
    pixel with ``mask_when_opened``, or empty array if ``mask_when_opened`` is
    ``None``. Raises ``ValueError`` on shape mismatch.
    """

    current = np.asarray(current_final)
    if mask_when_opened is None:
        return np.zeros(0, dtype=current.dtype)
    opened = np.asarray(mask_when_opened)
    if opened.shape != current.shape:
        raise ValueError(
            "the mask as opened and the current mask must share a shape; got "
            f"{opened.shape} and {current.shape}"
        )
    same = (current == opened) & (current != 0)
    return np.unique(current[same])


def erased_since_opening(
    current_final: np.ndarray,
    mask_when_opened: np.ndarray,
) -> np.ndarray:
    """Pixels that belonged to an object when the mask was opened and are empty now."""

    return (np.asarray(mask_when_opened) != 0) & (np.asarray(current_final) == 0)


def _renumber_clashes(prediction: np.ndarray, kept_labels: np.ndarray) -> np.ndarray:
    """Renumber any nonzero label in ``prediction`` colliding with ``kept_labels``
    starting above ``max(prediction, kept_labels)``.
    """

    clashing = np.intersect1d(np.unique(prediction[prediction != 0]), kept_labels)
    if clashing.size == 0:
        return prediction
    renumbered = prediction.astype(np.int64, copy=True)
    first = int(max(int(prediction.max()), int(kept_labels.max()))) + 1
    for offset, label in enumerate(clashing):
        renumbered[prediction == label] = first + offset
    return renumbered


def prediction_import_for_rerun(
    imported_from_prediction: np.ndarray | None,
    current_final: np.ndarray | None,
) -> np.ndarray | None:
    """Return ``imported_from_prediction`` as an array after verifying its shape matches
    ``current_final`` (raising ``InputRefusal`` on mismatch), or ``None`` if either
    is ``None``.
    """

    if imported_from_prediction is None or current_final is None:
        return None
    imported = np.asarray(imported_from_prediction)
    if imported.shape != np.asarray(current_final).shape:
        raise InputRefusal(
            "the record of which pixels came from an earlier prediction does not "
            "match the size of the mask, so the new prediction was not applied"
        )
    return imported
