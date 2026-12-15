"""Proximity votes of the open image for the parent-linking surface.

Reads the cilium and nucleus masks of the open image and asks the core
for the per-cilium proximity results: the two dispatch helpers (label
masks vs. accepted nucleus objects) and the reviewed-link drift hint.
It writes no link record; the records come from
``ciliascope.linking.parent_assignment`` through the bootstrap
controller.

The controller is a plain object (never a ``QObject``) so a fake
section can stand in for the live widget in tests, and so it never
participates in the Qt teardown graph.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    is_human_reviewed_parent_link,
)
from ciliascope.linking.parent_assignment import (
    NucleusOutlineUnusable,
    ProximityAssignmentDiagnostic,
    assign_parents_by_proximity,
    assign_parents_by_proximity_to_nucleus_objects,
    assign_parents_by_proximity_to_nucleus_objects_with_diagnostics,
    assign_parents_by_proximity_with_diagnostics,
)
from ciliascope.state.annotation_state import AnnotationState

if TYPE_CHECKING:
    from ciliascope.data.bbox_mask import BBoxMask

_LOG = logging.getLogger("ciliascope_napari")


class AcceptedNucleusOutlineMissing(ValueError):
    """An accepted nucleus object whose outline was not loaded with the image.

    The proximity vote over accepted nucleus objects measures distances to
    their outlines, so without one no parent can be suggested.
    """

    def __init__(self, nucleus_id: int) -> None:
        super().__init__(f"accepted nucleus object {nucleus_id} has no loaded object mask")
        self.nucleus_id = int(nucleus_id)


def _object_vote_unavailable_sentence(err: ValueError) -> str:
    """The status sentence for a vote over accepted nucleus objects that could not be taken.

    A missing outline is found here and names its nucleus. An outline the
    core's check refuses (empty, of another size than the image, or not a
    mask) carries its own sentence naming the nucleus, which is shown as it
    stands. Any other refusal is said in general words, and its text goes to
    the log.
    """

    if isinstance(err, AcceptedNucleusOutlineMissing):
        return (
            f"Parent links cannot be suggested: nucleus {err.nucleus_id} is accepted "
            "but its outline is not loaded. Open the image again, or link its "
            "cilia by hand."
        )
    if isinstance(err, NucleusOutlineUnusable):
        return (
            f"Parent links cannot be suggested. {err.sentence} Redraw nucleus "
            f"{err.nucleus_id}, or link its cilia by hand."
        )
    _LOG.warning("parent-link proximity vote over nucleus objects refused: %s", err)
    return (
        "Parent links cannot be suggested: an accepted nucleus outline could not be "
        "used; details are in the session log. Link the cilia by hand."
    )


@dataclass(frozen=True)
class LinkProximityPorts:
    """Section-side seams the proximity controller drives.

    ``drifted_reviewed_ids`` is the same mutable set the section shares
    with ``LinkHistory``, so a mutation here is visible to the history
    snapshot and the section's review-queue rendering without a copy.
    ``max_distance_px`` reads the two proximity widgets live;
    ``set_status_text`` puts the reason on the section's status line
    when no vote can be taken.
    """

    state: AnnotationState
    drifted_reviewed_ids: set[int]
    has_layer_prerequisites: Callable[[], bool]
    cilium_ids: Callable[[], list[int]]
    max_distance_px: Callable[[], float | None]
    set_status_text: Callable[[str], None]
    # Re-entrant seam for the mask-to-vote dispatch. The drift hint for
    # stored links routes through this rather than calling the
    # controller's own ``proximity_assignments_for_current_nuclei``
    # directly, so a caller (or a focused test) that substitutes the
    # section's assignment helper is honoured. Defaults to the
    # controller's own method when the section binds it that way.
    assignments_provider: Callable[[], dict[int, int | None] | None] | None = None


class LinkProximityController:
    """Take the proximity vote of the open image's masks."""

    def __init__(self, ports: LinkProximityPorts) -> None:
        self._ports = ports
        self._vote_unavailable_reason: str | None = None

    @property
    def vote_unavailable_reason(self) -> str | None:
        """Why the last vote over accepted nucleus objects could not be taken.

        ``None`` when the last vote was taken, or was not over nucleus
        objects. Each vote resets it, so a caller that has just taken a
        vote reads its outcome; the section's status line shows it ahead of
        the review counts, which would otherwise cover it.
        """

        return self._vote_unavailable_reason

    @property
    def _state(self) -> AnnotationState:
        return self._ports.state

    def _pixel_size_plausibility_issue(self) -> str | None:
        pixel_size = getattr(self._state, "pixel_size", None)
        if pixel_size is None or not pixel_size.plausibility_unresolved:
            return None
        return (
            pixel_size.plausibility_message
            or "Resolve the pixel-size warning on the Load images tab before linking."
        )

    def _assignments_for_current_nuclei(self) -> dict[int, int | None] | None:
        provider = self._ports.assignments_provider
        if provider is not None:
            return provider()
        return self.proximity_assignments_for_current_nuclei()

    def refresh_hints_for_stored_links(self) -> None:
        """Recompute the review hint for links that were read from storage.

        Links read from a package or a working copy are shown as stored:
        where the proximity vote on the stored masks disagrees with a
        stored link, the link is neither removed nor replaced, and a
        cilium stored without a record gets none. Only one display set is
        rebuilt for the incoming image, the reviewed links whose vote
        names another parent (drift). Without both masks or a usable
        pixel size there is no vote, and the set is emptied so ids from
        the previous image do not carry over.
        """

        ports = self._ports
        assignments = (
            self._assignments_for_current_nuclei()
            if ports.has_layer_prerequisites()
            else None
        )
        if assignments is None:
            ports.drifted_reviewed_ids.clear()
            return
        self.sync_reviewed_link_drift(assignments)

    def proximity_assignments_for_current_nuclei(
        self,
    ) -> dict[int, int | None] | None:
        ports = self._ports
        self._vote_unavailable_reason = None
        issue = self._pixel_size_plausibility_issue()
        if issue is not None:
            ports.set_status_text(issue)
            return None
        if self._state.layers.mask_layer is None or self._state.layers.nucleus_mask_layer is None:
            return None
        cilium_mask = np.asarray(self._state.layers.mask_layer.data)
        max_distance_px = ports.max_distance_px()
        if self._state.nucleus_objects:
            try:
                return assign_parents_by_proximity_to_nucleus_objects(
                    cilium_mask,
                    self.accepted_nucleus_object_masks(),
                    max_distance_px=max_distance_px,
                )
            except ValueError as err:
                self._vote_unavailable_reason = _object_vote_unavailable_sentence(err)
                ports.set_status_text(self._vote_unavailable_reason)
                return None
        return assign_parents_by_proximity(
            cilium_mask,
            np.asarray(self._state.layers.nucleus_mask_layer.data),
            max_distance_px=max_distance_px,
        )

    def proximity_diagnostics_for_current_nuclei(
        self,
    ) -> dict[int, ProximityAssignmentDiagnostic] | None:
        """Per-cilium proximity diagnostics with two-nearest distances.

        Same dispatch as :meth:`proximity_assignments_for_current_nuclei`,
        but returns the richer record the bootstrap classifier needs to
        decide between auto-confirmed and flagged predictions. Returns
        ``None`` on the same shape preconditions (no mask layer, no
        nucleus mask layer, or object-mask ambiguity).
        """

        ports = self._ports
        self._vote_unavailable_reason = None
        issue = self._pixel_size_plausibility_issue()
        if issue is not None:
            ports.set_status_text(issue)
            return None
        if (
            self._state.layers.mask_layer is None
            or self._state.layers.nucleus_mask_layer is None
        ):
            return None
        cilium_mask = np.asarray(self._state.layers.mask_layer.data)
        max_distance_px = ports.max_distance_px()
        if self._state.nucleus_objects:
            try:
                return assign_parents_by_proximity_to_nucleus_objects_with_diagnostics(
                    cilium_mask,
                    self.accepted_nucleus_object_masks(),
                    max_distance_px=max_distance_px,
                )
            except ValueError as err:
                self._vote_unavailable_reason = _object_vote_unavailable_sentence(err)
                ports.set_status_text(self._vote_unavailable_reason)
                return None
        return assign_parents_by_proximity_with_diagnostics(
            cilium_mask,
            np.asarray(self._state.layers.nucleus_mask_layer.data),
            max_distance_px=max_distance_px,
        )

    def accepted_nucleus_object_masks(self) -> dict[int, BBoxMask]:
        accepted_masks: dict[int, BBoxMask] = {}
        loaded_masks = self._state.nucleus_object_masks
        for nucleus_id, nucleus_object in sorted(self._state.nucleus_objects.items()):
            if nucleus_object.review_status != ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS:
                continue
            nucleus_id = int(nucleus_id)
            if nucleus_id not in loaded_masks:
                raise AcceptedNucleusOutlineMissing(nucleus_id)
            accepted_masks[nucleus_id] = loaded_masks[nucleus_id]
        return accepted_masks

    def sync_reviewed_link_drift(
        self,
        assignments: Mapping[int, int | None],
    ) -> bool:
        """Refresh the drifted-reviewed-link set against a fresh proximity vote.

        For each reviewed parent-link with a parent_nucleus_id, flag
        the cilium id when the latest proximity vote names a different
        parent (or no parent). Cilium ids that no longer carry a
        reviewed link, or whose vote now agrees with the reviewed
        parent, drop out of the set. Returns True when the set
        changed.
        """

        ports = self._ports
        live_cilium_ids = set(ports.cilium_ids())
        drifted: set[int] = set()
        for cilium_id, link in self._state.link.links.items():
            cid = int(cilium_id)
            if cid not in live_cilium_ids:
                continue
            if not is_human_reviewed_parent_link(link):
                continue
            if link.parent_nucleus_id is None:
                continue
            vote = assignments.get(cid)
            if vote is None:
                drifted.add(cid)
                continue
            if int(vote) != int(link.parent_nucleus_id):
                drifted.add(cid)
        before = set(ports.drifted_reviewed_ids)
        ports.drifted_reviewed_ids.clear()
        ports.drifted_reviewed_ids.update(drifted)
        return before != drifted
