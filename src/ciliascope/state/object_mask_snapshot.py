"""Per-object mask and record snapshots for undo.

Restoring a mask edit requires both the integer label projection and the
object regions that preserve same-type overlaps. These helpers handle the
object regions and immutable records. The caller restores the projection.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask


def copy_bbox_mask(mask: BBoxMask) -> BBoxMask:
    """Return a ``BBoxMask`` with an independent boolean copy of ``mask.dense`` and
    copied ``origin_yx`` and ``canvas_shape`` tuples.
    """

    return BBoxMask(
        origin_yx=tuple(mask.origin_yx),
        dense=np.asarray(mask.dense, dtype=np.bool_).copy(),
        canvas_shape=tuple(mask.canvas_shape),
    )


def _target_fields(target: str) -> tuple[str, str] | None:
    if target == "nucleus":
        return "nucleus_object_masks", "nucleus_objects"
    if target == "cilium":
        return "cilium_object_masks", "cilium_objects"
    return None


def snapshot_object_state(
    state: Any,
    target: str,
) -> tuple[dict[int, BBoxMask], dict[int, object]]:
    """Return deep-copied masks and shallow-copied immutable record dicts for
    ``"cilium"`` or ``"nucleus"`` on ``state``, or ``({}, {})`` for unknown targets.
    """

    fields = _target_fields(target)
    if fields is None:
        return {}, {}
    masks = getattr(state, fields[0], {})
    records = getattr(state, fields[1], {})
    return (
        {int(object_id): copy_bbox_mask(mask) for object_id, mask in masks.items()},
        {int(object_id): record for object_id, record in records.items()},
    )


def restore_object_state(
    state: Any,
    target: str,
    masks: Mapping[int, BBoxMask],
    records: Mapping[int, object],
) -> None:
    """Replace the ``"cilium"`` or ``"nucleus"`` mask and record dicts on ``state`` with
    fresh deep copies of ``masks`` and a new ``records`` dict. Unknown targets are a
    no-op.
    """

    fields = _target_fields(target)
    if fields is None:
        return
    restored_masks = {
        int(object_id): copy_bbox_mask(mask) for object_id, mask in masks.items()
    }
    restored_records = {
        int(object_id): record for object_id, record in records.items()
    }
    setattr(state, fields[0], restored_masks)
    setattr(state, fields[1], restored_records)
