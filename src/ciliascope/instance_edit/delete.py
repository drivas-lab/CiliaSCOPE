"""Delete one or more instance ids from a label array."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def delete_instances(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
) -> np.ndarray:
    """Return a copy of ``mask`` with selected instance ids set to background."""

    ids = [int(v) for v in instance_ids]
    if not ids:
        raise ValueError("delete_instances needs at least one instance id")
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"delete_instances needs distinct instance ids, got {ids!r}"
        )
    if any(i == 0 for i in ids):
        raise ValueError(
            "delete_instances cannot operate on the background label 0"
        )
    present = set(int(v) for v in np.unique(mask))
    missing = [i for i in ids if i not in present]
    if missing:
        raise ValueError(
            f"instance ids {missing!r} not present in the mask; "
            f"present ids: {sorted(present - {0})}"
        )

    result = np.asarray(mask).copy()
    for instance_id in ids:
        result[result == instance_id] = 0
    return result
