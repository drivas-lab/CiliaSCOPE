"""Running the proximity rule from the parent-linking surface.

The rule itself, and the records it writes, live in
``ciliascope.linking.parent_assignment``; a folder run writes its link
records through the same function, so the same masks give the same
records in both places. This controller only gathers what the rule needs
from the open image (the per-cilium proximity results, the distance cap,


the object type, the records already present), stores what the rule
returns, and sequences the history snapshot and the refresh callbacks so
a run reverses in a single undo step.

The controller is a plain object (never a ``QObject``) so a fake section
stands in for the live widget in tests.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.sample_package import (
    CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES,
    ParentLink,
)
from ciliascope.linking.cascade_links import CascadeParentage, cascade_parent_links_for_masks
from ciliascope.linking.distance_limit import machine_links_beyond_distance_limit
from ciliascope.linking.parent_assignment import (
    ProximityAssignmentDiagnostic,
    parent_links_after_proximity_rule,
    proximity_parent_link_records,
)
from ciliascope.linking.rule_reruns import parent_links_after_rule_keeping
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.annotate.link.history import LinkHistory
from ciliascope_napari.surfaces.annotate.link.proximity import LinkProximityController


@dataclass(frozen=True)
class LinkBootstrapPorts:
    """Section-side seams the bootstrap controller drives.

    ``has_layer_prerequisites`` gates the bootstrap on both mask layers
    being present; the refresh/emit callables route results back to the
    section's vectors, status text, and signals.
    """

    state: AnnotationState
    history: LinkHistory
    proximity: LinkProximityController
    has_layer_prerequisites: Callable[[], bool]
    max_distance_px: Callable[[], float | None]
    refresh_vectors: Callable[[], None]
    refresh_status: Callable[[], None]
    refresh_controls: Callable[[], None]
    emit_edit_recorded: Callable[[], None]
    emit_link_changed: Callable[[], None]
    allow_multiple_cilia_per_nucleus: Callable[[], bool]
    # Re-entrant seam for the per-cilium diagnostics the rule consumes.
    # The bootstrap routes through this rather than calling the
    # proximity controller's diagnostics method directly, so a caller
    # that substitutes the section's diagnostics helper is honoured.
    # Defaults to the proximity controller's own method.
    diagnostics_provider: Callable[
        [], dict[int, ProximityAssignmentDiagnostic] | None
    ] | None = None


class LinkBootstrapController:
    """Run the proximity rule on the open image and store its records.

    Every run of the rule from the dock is the same run ``ciliascope
    link`` makes on a stored package: each machine record (a suggested
    link, no nucleus in range, a withdrawn parent, an older suggestion
    source, a parent the cascade model withdrew) is derived again from
    the masks, distance limit and object type as they are, with every
    person's link and orphan mark and every other cascade record in
    place. The dock's records therefore match the command line's record
    for record, and no machine record outlives its reason: a withdrawn
    parent whose holder let the nucleus go gets its parent, and a
    suggestion naming a nucleus beyond the limit in force is replaced.
    A person's link is never replaced.
    """

    def __init__(self, ports: LinkBootstrapPorts) -> None:
        self._ports = ports

    @property
    def _state(self) -> AnnotationState:
        return self._ports.state

    @property
    def _history(self) -> LinkHistory:
        return self._ports.history

    @property
    def _proximity(self) -> LinkProximityController:
        return self._ports.proximity

    def reapply_proximity_under_current_cap(self) -> None:
        """Run the rule again under the distance cap as it is now.

        Which nucleus is in range, and whether a link is auto-confirmed
        or flagged, both depend on the cap, so a change of the cap is a
        run of the rule over the whole image.
        """

        self.bootstrap_predicted_parent_links()

    def _diagnostics(self) -> dict[int, ProximityAssignmentDiagnostic] | None:
        """The per-cilium proximity results of the masks as they are now.

        ``None`` when there is no vote to take: a mask layer is missing
        or the pixel size is in doubt.
        """

        ports = self._ports
        if not ports.has_layer_prerequisites():
            return None
        if self._state.layers.mask_layer is None or self._state.layers.nucleus_mask_layer is None:
            return None
        provider = ports.diagnostics_provider
        return (
            provider()
            if provider is not None
            else self._proximity.proximity_diagnostics_for_current_nuclei()
        )

    def _links_after_rule(
        self, diagnostics: dict[int, ProximityAssignmentDiagnostic]
    ) -> dict[int, ParentLink]:
        ports = self._ports
        return parent_links_after_proximity_rule(
            self._state.link.links,
            diagnostics,
            max_distance_px=ports.max_distance_px(),
            allow_multiple_cilia_per_nucleus=ports.allow_multiple_cilia_per_nucleus(),
        )

    def _accepted_nucleus_object_masks(self):
        """The accepted nucleus object masks the vote reads, or ``None`` for a label image."""

        if not self._state.nucleus_objects:
            return None
        try:
            return self._proximity.accepted_nucleus_object_masks()
        except ValueError:
            return None

    def machine_links_beyond_limit(
        self,
        diagnostics: dict[int, ProximityAssignmentDiagnostic] | None = None,
    ) -> frozenset[int]:
        """The cilia whose machine suggestion names a nucleus beyond the limit in force.

        Empty when there is no vote to take. ``diagnostics`` are the
        rule's proximity results for the masks as they are, when the
        caller already holds them.
        """

        if diagnostics is None:
            diagnostics = self._diagnostics()
            if diagnostics is None:
                return frozenset()
        layers = self._state.layers
        return machine_links_beyond_distance_limit(
            self._state.link.links,
            np.asarray(layers.mask_layer.data),
            np.asarray(layers.nucleus_mask_layer.data),
            max_distance_px=self._ports.max_distance_px(),
            nucleus_object_masks=self._accepted_nucleus_object_masks(),
            votes=diagnostics,
        )

    def withdrawn_parents_no_longer_withdrawn(
        self,
        diagnostics: dict[int, ProximityAssignmentDiagnostic] | None = None,
    ) -> frozenset[int]:
        """The cilia whose withdrawn parent the rule would not withdraw now.

        A withdrawn parent says the nucleus already has a cilium. For a
        record read from storage and not yet run through the rule (an
        image just opened), that can have stopped being true; these are
        the cilia whose record would no longer say it. Empty when there is
        no vote to take.
        """

        links = self._state.link.links
        if not any(
            link.assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES
            for link in links.values()
        ):
            return frozenset()
        if diagnostics is None:
            diagnostics = self._diagnostics()
            if diagnostics is None:
                return frozenset()
        after = self._links_after_rule(diagnostics)
        return frozenset(
            int(cilium_id)
            for cilium_id, link in links.items()
            if link.assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES
            and int(cilium_id) in after
            and not _outcome(after[int(cilium_id)])[1]
        )

    def suggestions_differing_from_rule(self) -> int:
        """How many stored records the next run of the rule would give another outcome.

        Counts the machine records (suggested links, no nucleus in range,
        withdrawn parents) whose outcome differs from the one the rule
        gives on the present masks, distance cap and object type. The
        outcome of a record is its parent nucleus, or which of the two
        no-parent cases it is: no nucleus in range, or a parent withdrawn
        under one cilium per nucleus. Records a person decided and cilia
        with no record are not counted. Zero when there is no vote to take.
        """

        pixel_size = getattr(self._state, "pixel_size", None)
        if pixel_size is not None and pixel_size.plausibility_unresolved:
            return 0
        diagnostics = self._diagnostics()
        if diagnostics is None:
            return 0
        after = self._links_after_rule(diagnostics)
        return sum(
            1
            for cilium_id, link in self._state.link.links.items()
            if link.assignment_source in REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
            and int(cilium_id) in after
            and _outcome(after[int(cilium_id)]) != _outcome(link)
        )

    def derive_records_for(self, cilium_ids: Iterable[int]) -> bool:
        """Give the rule's record to the named cilia that have none.

        For cilia whose suggestion a person's action has just removed (a
        hand link that took the nucleus a suggestion held). Each gets the
        record the rule writes for it with every other record left in
        place, normally a withdrawn parent because the person's link now
        holds the nucleus. The caller owns the undo entry and the
        refresh. Nothing is written when there is no vote to take.

        Returns whether a record was written.
        """

        wanted = {int(cilium_id) for cilium_id in cilium_ids} - set(self._state.link.links)
        if not wanted:
            return False
        diagnostics = self._diagnostics()
        if diagnostics is None:
            return False
        ports = self._ports
        records = proximity_parent_link_records(
            {
                int(cilium_id): diagnostic
                for cilium_id, diagnostic in diagnostics.items()
                if int(cilium_id) in wanted
            },
            max_distance_px=ports.max_distance_px(),
            allow_multiple_cilia_per_nucleus=ports.allow_multiple_cilia_per_nucleus(),
            kept_links=self._state.link.links,
        )
        for record in records:
            self._state.link.set_link(int(record.cilium_id), record)
        return bool(records)

    def rederive_machine_records(self) -> bool:
        """Run the rule over the machine records after a person's action, without a refresh.

        For an action that changes records but no mask: clearing a link,
        linking a cilium by hand, marking it orphan. A parent withdrawn
        because of the record that action changed gets its parent once
        the nucleus is free, and every other machine record is derived
        again as any run of the rule derives it. Only cilia that hold a
        record take part: a cilium with none (one the person has just
        cleared, or one no run has reached yet) is left without one and
        does not vote, so a person's click neither undoes a clear nor
        writes suggestions for cilia it did not touch; the next automatic
        run gives them their records. The caller owns the undo entry and
        the refresh. Nothing is written when there is no vote to take.

        Returns whether a record changed.
        """

        diagnostics = self._diagnostics()
        if diagnostics is None:
            return False
        holding = {int(cilium_id) for cilium_id in self._state.link.links}
        votes = {
            int(cilium_id): diagnostic
            for cilium_id, diagnostic in diagnostics.items()
            if int(cilium_id) in holding
        }
        return self._state.link.replace_all(self._links_after_rule(votes).values())

    def rerun_rule_keeping(self, cilium_ids: Iterable[int]) -> bool:
        """Run the rule with the named cilia left exactly as they are.

        The run every route that splits a label makes once the split's
        records are held to the reader's rule
        (:func:`ciliascope.linking.rule_reruns.parent_links_after_rule_keeping`):
        the split cilia keep what the hold left them, every other machine
        record is derived again. The caller owns the undo entry. Nothing is
        written when there is no vote to take.

        Returns whether a record changed.
        """

        diagnostics = self._diagnostics()
        if diagnostics is None:
            return False
        ports = self._ports
        after = parent_links_after_rule_keeping(
            self._state.link.links,
            diagnostics,
            kept_as_they_are=cilium_ids,
            max_distance_px=ports.max_distance_px(),
            allow_multiple_cilia_per_nucleus=ports.allow_multiple_cilia_per_nucleus(),
        )
        changed = self._state.link.replace_all(after.values())
        if changed:
            ports.refresh_vectors()
            ports.refresh_status()
            ports.emit_link_changed()
        return changed

    def carry_cascade_links(self, parentage: CascadeParentage) -> bool:
        """Store the records a cascade run's links give on the masks as they are.

        The cascade linked its cilia to its own nuclei, before Find's size
        filter; its links are carried onto the nuclei and cilia on the canvas
        by the function a folder run calls, so the open image holds the
        records a folder run would write for it. A person's link or orphan
        mark stays and holds its nucleus; any earlier machine record of a
        cilium is replaced. The run's own undo step covers the change, so no
        step is recorded here.

        Returns whether any link record changed.
        """

        ports = self._ports
        state = self._state
        cilium_layer = state.layers.mask_layer
        nucleus_layer = state.layers.nucleus_mask_layer
        if not ports.has_layer_prerequisites() or cilium_layer is None or nucleus_layer is None:
            return False
        kept = {
            int(cilium_id): link
            for cilium_id, link in state.link.links.items()
            if link.assignment_source not in REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
            and link.assignment_source != "model_cascade"
        }
        links = cascade_parent_links_for_masks(
            parentage.parent_assignments,
            parentage.centroid_distances_px,
            model_cilium_labels=parentage.model_cilium_labels,
            model_nucleus_labels=parentage.model_nucleus_labels,
            cilium_labels=np.asarray(cilium_layer.data),
            nucleus_labels=np.asarray(nucleus_layer.data),
            max_distance_px=ports.max_distance_px(),
            allow_multiple_cilia_per_nucleus=ports.allow_multiple_cilia_per_nucleus(),
            kept_links=kept,
        )
        changed = state.link.replace_all(links.values())
        if changed:
            ports.refresh_vectors()
            ports.refresh_status()
            ports.emit_link_changed()
        return changed

    def bootstrap_predicted_parent_links(
        self,
        *,
        record_history: bool = True,
    ) -> bool:
        """Run the proximity rule on the open image and store its records.

        The form every run takes: after a mask edit or a prediction, on
        a change of the distance cap, before an export, and on the
        explicit repredict action (see the class docstring for what is
        derived again and what is kept).

        ``record_history=False`` skips the workspace-history snapshot so
        callers that already own the surrounding undo entry (the
        edit-session save callback, which captured the pre-edit mask
        and link state before invoking bootstrap) do not produce a
        second undo step for the derived records.

        Returns whether any link record changed.
        """

        ports = self._ports
        diagnostics = self._diagnostics()
        if diagnostics is None:
            return False
        after = self._links_after_rule(diagnostics)
        snapshot = self._history.capture(self._state)
        changed = self._state.link.replace_all(after.values())
        drift_changed = self._proximity.sync_reviewed_link_drift(
            {
                int(cilium_id): diagnostic.parent_nucleus_id
                for cilium_id, diagnostic in diagnostics.items()
            }
        )
        if (changed or drift_changed) and record_history:
            before_token = self._history.latest_token()
            self._history.record_snapshot(snapshot, self._state)
            recorded = self._history.latest_token() != before_token
        else:
            recorded = False
        if changed or drift_changed:
            ports.refresh_vectors()
            ports.refresh_status()
        if recorded:
            ports.emit_edit_recorded()
        if changed:
            ports.emit_link_changed()
        return changed


def _outcome(link: ParentLink) -> tuple[int | None, bool]:
    """A record's parent, and whether a missing parent was withdrawn."""

    return (
        link.parent_nucleus_id,
        link.assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    )
