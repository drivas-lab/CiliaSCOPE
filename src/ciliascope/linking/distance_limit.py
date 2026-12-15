"""Machine parent links whose nucleus lies beyond the distance limit in force.

The proximity rule links a cilium only to a nucleus within the distance
limit; a cilium with none in reach gets a "no nucleus in range" record.
A machine suggestion read from storage can still name a nucleus farther
than the limit now in force: a folder run made it under the default
limit, or the limit was lowered after it was made. Every run of the rule
replaces such a suggestion (it derives every machine record again), and
until a run does, the link tool shows it as needing review rather than
as auto-linked and does not count it as linked. This module finds them.

Distance is the rule's own: from the cilium's footprint to the nearest
pixel of the nucleus, its label in the nucleus mask or its accepted
object mask when nuclei are stored as objects
(:func:`ciliascope.linking.parent_assignment.assign_parents_by_proximity_with_diagnostics`).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from ciliascope.contracts.sample_package import (
    REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES,
    ParentLink,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.linking.parent_assignment import (
    ProximityAssignmentDiagnostic,
    assign_parents_by_proximity_to_nucleus_objects_with_diagnostics,
    assign_parents_by_proximity_with_diagnostics,
)


def machine_links_beyond_distance_limit(
    links: Mapping[int, ParentLink],
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    *,
    max_distance_px: float | None,
    nucleus_object_masks: Mapping[int, BBoxMask] | None = None,
    votes: Mapping[int, ProximityAssignmentDiagnostic] | None = None,
) -> frozenset[int]:
    """Return cilium ids whose replaceable machine link (in
    ``REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES``) names a parent farther than
    ``max_distance_px``.

    Returns an empty set when ``max_distance_px`` is ``None``, skips missing objects
    and links already confirmed by ``votes``, and measures against
    ``nucleus_object_masks`` when provided.
    """

    if max_distance_px is None:
        return frozenset()
    to_measure: list[tuple[int, int]] = []
    for raw_cilium_id, link in links.items():
        cilium_id = int(raw_cilium_id)
        parent = link.parent_nucleus_id
        if (
            parent is None
            or link.assignment_source not in REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
        ):
            continue
        vote = None if votes is None else votes.get(cilium_id)
        if vote is not None and vote.parent_nucleus_id == int(parent):
            continue
        to_measure.append((cilium_id, int(parent)))
    if not to_measure:
        return frozenset()
    cilia = _ObjectBoxes(np.asarray(cilium_mask))
    nuclei = None if nucleus_object_masks is not None else _ObjectBoxes(np.asarray(nucleus_mask))
    beyond = {
        cilium_id
        for cilium_id, nucleus_id in to_measure
        if _nucleus_beyond_limit(
            cilia,
            nuclei,
            cilium_id,
            nucleus_id,
            max_distance_px=float(max_distance_px),
            nucleus_object_masks=nucleus_object_masks,
        )
    }
    return frozenset(beyond)


class _ObjectBoxes:
    """A label mask with the bounding box of each label, found in one pass.

    Each object is then read inside its own box, so measuring a few links
    on a large field does not compare the whole field once per link.
    """

    def __init__(self, labels: np.ndarray) -> None:
        self.labels = labels
        self._boxes = (
            ndimage.find_objects(labels.astype(np.int64, copy=False))
            if labels.size and labels.max() > 0
            else []
        )

    def box(self, label: int) -> tuple[slice, slice] | None:
        if label <= 0 or label > len(self._boxes):
            return None
        return self._boxes[label - 1]


def _nucleus_beyond_limit(
    cilia: _ObjectBoxes,
    nuclei: _ObjectBoxes | None,
    cilium_id: int,
    nucleus_id: int,
    *,
    max_distance_px: float,
    nucleus_object_masks: Mapping[int, BBoxMask] | None,
) -> bool:
    """Whether a nucleus lies beyond the limit from a cilium; ``False`` if either is absent."""

    cilium_box = cilia.box(cilium_id)
    if cilium_box is None:
        return False
    if nucleus_object_masks is not None:
        nucleus_object = nucleus_object_masks.get(nucleus_id)
        if nucleus_object is None:
            return False
        cilium_only = np.zeros(cilia.labels.shape, dtype=np.int64)
        cilium_only[cilium_box][cilia.labels[cilium_box] == cilium_id] = cilium_id
        vote = assign_parents_by_proximity_to_nucleus_objects_with_diagnostics(
            cilium_only,
            {nucleus_id: nucleus_object},
            max_distance_px=max_distance_px,
        ).get(cilium_id)
        return vote is None or vote.parent_nucleus_id is None
    assert nuclei is not None
    nucleus_box = nuclei.box(nucleus_id)
    if nucleus_box is None:
        return False
    # Distance does not change under translation, so the vote is taken on
    # the smallest window holding both objects.
    window = tuple(
        slice(min(a.start, b.start), max(a.stop, b.stop))
        for a, b in zip(cilium_box, nucleus_box)
    )
    vote = assign_parents_by_proximity_with_diagnostics(
        np.where(cilia.labels[window] == cilium_id, cilium_id, 0),
        np.where(nuclei.labels[window] == nucleus_id, nucleus_id, 0),
        max_distance_px=max_distance_px,
    ).get(cilium_id)
    return vote is None or vote.parent_nucleus_id is None


__all__ = ("machine_links_beyond_distance_limit",)
