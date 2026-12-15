"""Per-object mask and record reconciliation for merge and split edits.

The integer label projection a mask layer shows is a lossy view; the
per-object boolean masks and their identity records are the canonical
truth. When instances merge or split, those object masks and records must
be rewritten to match: a merge unions the participants' masks under the
survivor id and rewrites the survivor record's stored mask digest; a
split replaces the original record with one per connected component. The
stored digest feeds export provenance, so it must come from the canonical
``hash_sample_array``.

The object-state dicts are passed in explicitly, so the reconciliation
runs without a user interface.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels
from ciliascope.hashing import hash_sample_array
from ciliascope.instance_edit.normalize import count_connected_components


def effective_instance_mask(
    *,
    instance_id: int,
    label_mask: np.ndarray,
    object_masks: Mapping[int, BBoxMask],
) -> np.ndarray:
    """Return the canonical boolean mask for an instance.

    The stored per-object mask is canonical when present; otherwise the
    instance footprint is read from the integer projection.
    """
    stored = object_masks.get(int(instance_id))
    if stored is not None:
        return np.asarray(stored.to_full_canvas(), dtype=bool)
    return np.asarray(label_mask == int(instance_id), dtype=bool)


def merge_object_records(
    *,
    object_masks: dict[int, BBoxMask] | None,
    object_records: dict[int, object] | None,
    id_field: str | None,
    instance_ids: tuple[int, ...],
    survivor_id: int,
    label_mask: np.ndarray,
) -> None:
    """Fold merged instances into the survivor's object mask and record.

    Unions the selected instances' canonical masks under ``survivor_id``,
    rewrites the survivor record's id and ``mask_sha256`` to the union's
    digest, and drops the absorbed ids. No-op when the target has no
    object state or none of the selected ids are object-backed.
    """
    if object_masks is None or object_records is None or id_field is None:
        return
    selected = tuple(int(value) for value in instance_ids)
    if not any(value in object_masks or value in object_records for value in selected):
        return

    merged = np.zeros(label_mask.shape, dtype=bool)
    for instance_id in selected:
        merged |= effective_instance_mask(
            instance_id=instance_id,
            label_mask=label_mask,
            object_masks=object_masks,
        )
    if not merged.any():
        return

    survivor = int(survivor_id)
    object_masks[survivor] = BBoxMask.from_full_canvas(
        merged,
        canvas_shape=label_mask.shape,
    )
    merged_hash = hash_sample_array(merged)
    survivor_record = object_records.get(survivor)
    if survivor_record is None:
        survivor_record = next(
            (
                object_records[instance_id]
                for instance_id in selected
                if instance_id in object_records
            ),
            None,
        )
    if survivor_record is not None:
        object_records[survivor] = replace(
            survivor_record,
            **{id_field: survivor, "mask_sha256": merged_hash},
        )

    for instance_id in selected:
        if instance_id == survivor:
            continue
        object_masks.pop(instance_id, None)
        object_records.pop(instance_id, None)


def split_object_records(
    *,
    object_masks: dict[int, BBoxMask] | None,
    object_records: dict[int, object] | None,
    id_field: str | None,
    instance_id: int,
    fresh_ids: tuple[int, ...],
    new_label_mask: np.ndarray,
) -> None:
    """Replace one object record with one per split component.

    Drops the original id's object mask and record, then stores a fresh
    object mask and a copied record (with the fresh id and the component's
    digest) for each non-empty component label. No-op when the target has
    no object state or the original id is not object-backed.
    """
    if object_masks is None or object_records is None or id_field is None:
        return
    original_id = int(instance_id)
    if original_id not in object_masks and original_id not in object_records:
        return

    original_record = object_records.get(original_id)
    object_masks.pop(original_id, None)
    object_records.pop(original_id, None)

    for fresh_id_value in fresh_ids:
        fresh_id = int(fresh_id_value)
        component = np.asarray(new_label_mask == fresh_id, dtype=bool)
        if not component.any():
            continue
        object_masks[fresh_id] = BBoxMask.from_full_canvas(
            component,
            canvas_shape=new_label_mask.shape,
        )
        if original_record is not None:
            object_records[fresh_id] = replace(
                original_record,
                **{
                    id_field: fresh_id,
                    "mask_sha256": hash_sample_array(component),
                },
            )


def selected_ids_can_merge_from_object_masks(
    *,
    ids: tuple[int, ...],
    label_mask: np.ndarray,
    object_masks: Mapping[int, BBoxMask] | None,
) -> bool:
    """Return whether the selected ids' canonical masks form one component.

    A merge that the integer projection refuses (because lowest-id-wins
    hides an overlapped instance) is still valid when the canonical object
    masks of the selected ids union into a single 8-connected component.
    """
    int_ids = tuple(int(value) for value in ids)
    if len(int_ids) < 2:
        return False
    if any(value <= 0 for value in int_ids):
        return False
    if len(set(int_ids)) != len(int_ids):
        return False
    if object_masks is None:
        return False
    live_ids = set(foreground_labels(label_mask))
    live_ids.update(int(value) for value in object_masks)
    if not all(value in live_ids for value in int_ids):
        return False

    union = np.zeros(label_mask.shape, dtype=bool)
    for instance_id in int_ids:
        union |= effective_instance_mask(
            instance_id=instance_id,
            label_mask=label_mask,
            object_masks=object_masks,
        )
    if not union.any():
        return False

    return count_connected_components(union, connectivity=8) == 1


def relabel_disconnected_merge(
    label_mask: np.ndarray, ids: tuple[int, ...]
) -> np.ndarray:
    """Merge the selected ids in the label array under their lowest id.

    Used when the components are disconnected in the integer projection
    but the object masks confirm the merge is valid. Returns a new array;
    the input is not mutated.
    """
    new = label_mask.copy()
    target = min(int(value) for value in ids)
    for instance_id in ids:
        if int(instance_id) == target:
            continue
        new[new == int(instance_id)] = target
    return new
