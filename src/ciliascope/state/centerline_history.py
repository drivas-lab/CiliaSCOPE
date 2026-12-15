"""Stored centerlines recovered when undo returns their original cilium mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.sample_package import CiliumPolyline
from ciliascope.data.labels import foreground_labels
from ciliascope.hashing import hash_sample_array


@dataclass
class CenterlineHistory:
    """Holds the ``(mask_digest, polylines)`` pair captured before a cilium mask edit,
    or ``None`` when empty.
    """

    centerlines_before_change: tuple[str, tuple[CiliumPolyline, ...]] | None = None

    def clear(self) -> None:
        """Forget the centerlines when another image is opened."""
        self.centerlines_before_change = None


def remember_centerlines_dropped(
    memory: CenterlineHistory, cilium_mask_before: np.ndarray, polylines: tuple[CiliumPolyline, ...]
) -> None:
    """Replace the saved entry in ``memory`` with the sample-array digest of
    ``cilium_mask_before`` and its discarded centerlines.
    """

    memory.centerlines_before_change = (hash_sample_array(cilium_mask_before), polylines)


def centerlines_after_undo(
    cilium_mask: np.ndarray | None,
    in_state: tuple[CiliumPolyline, ...],
    memory: CenterlineHistory,
) -> tuple[CiliumPolyline, ...]:
    """Return ``in_state`` if non-empty and its label IDs match the foreground labels of
    ``cilium_mask``, else ``memory``'s saved set only on an exact label-ID and
    mask-digest match, or ``()`` otherwise.
    """

    if cilium_mask is None:
        return ()
    labels = set(foreground_labels(cilium_mask))
    if in_state and {int(polyline.label_id) for polyline in in_state} == labels:
        return in_state
    remembered = memory.centerlines_before_change
    if (
        remembered is not None
        and {int(polyline.label_id) for polyline in remembered[1]} == labels
        and hash_sample_array(cilium_mask) == remembered[0]
    ):
        return remembered[1]
    return ()
