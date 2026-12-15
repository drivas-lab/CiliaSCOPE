"""Per-object masks and records for overlapping cilia and nuclei.

Individual boolean regions preserve pixels that an integer projection
cannot assign to multiple objects. Each target’s masks and immutable
records must be updated together when loading, editing or undoing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ciliascope.data.object_projection import lift_projection_to_object_masks

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from ciliascope.contracts.sample_package import ObjectRecord
    from ciliascope.data.bbox_mask import BBoxMask


@dataclass
class ObjectStore:
    """Per-object ``BBoxMask`` and immutable ``ObjectRecord`` dicts for cilia and nuclei
    keyed by stable instance ID. Exposed directly on ``AnnotationState`` for
    replacement or in-place mutation. Target-scoped methods accept ``"cilium"`` or
    ``"nucleus"`` and raise ``ValueError`` otherwise.
    """

    cilium_masks: dict[int, BBoxMask] = field(default_factory=dict)
    nucleus_masks: dict[int, BBoxMask] = field(default_factory=dict)
    cilium_objects: dict[int, ObjectRecord] = field(default_factory=dict)
    nucleus_objects: dict[int, ObjectRecord] = field(default_factory=dict)

    def masks_for_target(self, target: str) -> dict[int, BBoxMask]:
        """Return the live mapping from cilium or nucleus ID to its mask."""

        if target == "cilium":
            return self.cilium_masks
        if target == "nucleus":
            return self.nucleus_masks
        raise ValueError(f"Unknown target: {target!r}")

    def records_for_target(self, target: str) -> dict[int, ObjectRecord]:
        """Return the live mapping from cilium or nucleus ID to its record."""

        if target == "cilium":
            return self.cilium_objects
        if target == "nucleus":
            return self.nucleus_objects
        raise ValueError(f"Unknown target: {target!r}")

    def clear_target(self, target: str) -> None:
        """Clear one target's masks and records in place.

        Old masks would override new labels after prediction or refiltering.
        """

        self.masks_for_target(target).clear()
        self.records_for_target(target).clear()

    def clear(self) -> None:
        """Clear masks and records for both targets in place."""

        self.cilium_masks.clear()
        self.nucleus_masks.clear()
        self.cilium_objects.clear()
        self.nucleus_objects.clear()

    def reconcile_from_projection(
        self,
        target: str,
        projection: np.ndarray,
        *,
        record_factory: Callable[..., ObjectRecord],
        review_status_for: Callable[[int], str | None],
        hasher: Callable[[np.ndarray], str],
    ) -> set[int]:
        """Lift projection-only labels with a review status and return their IDs.
        Preserve stored masks, including hidden overlaps, and fill missing records.
        Disconnected labels raise ProjectionLiftError.
        """

        masks = self.masks_for_target(target)
        records = self.records_for_target(target)
        lifted = {
            object_id: bbox
            for object_id, bbox in lift_projection_to_object_masks(projection, masks).items()
            if review_status_for(object_id) is not None
        }
        for object_id, bbox in lifted.items():
            masks[object_id] = bbox
        for object_id, bbox in sorted(masks.items()):
            if object_id in records:
                continue
            review_status = review_status_for(object_id)
            if review_status is None:
                raise ValueError(
                    f"{target} object {object_id} has a stored mask but no record "
                    "and no review status to mint one with"
                )
            records[object_id] = record_factory(
                object_id=object_id,
                mask_sha256=hasher(bbox.to_full_canvas()),
                review_status=review_status,
            )
        return set(lifted)
