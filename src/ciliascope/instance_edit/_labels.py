"""Label-array dtype helpers for instance editing."""

from __future__ import annotations

import numpy as np


def copy_with_fresh_label_capacity(
    mask: np.ndarray,
    *,
    fresh_label_count: int,
    reserved_max: int = 0,
) -> np.ndarray:
    """Return a mask copy that can hold labels appended after ``mask.max()``.

    ``reserved_max`` is the highest id the caller will avoid that is not present
    in ``mask`` (for example an overlap-hidden instance from the per-object
    dict). Fresh labels start above ``max(mask.max(), reserved_max)``, so the
    promoted dtype must hold that higher ceiling, not ``mask.max()`` alone.
    """

    result = np.asarray(mask).copy()
    fresh_label_count = int(fresh_label_count)
    if fresh_label_count <= 0 or result.size == 0:
        return result

    final_label = max(int(np.max(result)), int(reserved_max)) + fresh_label_count
    if not np.issubdtype(result.dtype, np.integer):
        return result

    if final_label <= np.iinfo(result.dtype).max:
        return result
    if final_label <= np.iinfo(np.int32).max:
        return result.astype(np.int32, copy=False)
    if final_label <= np.iinfo(np.int64).max:
        return result.astype(np.int64, copy=False)
    raise ValueError(
        f"fresh labels through {final_label} exceed supported int64 label range"
    )
