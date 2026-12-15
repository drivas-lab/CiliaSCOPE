"""Bulk parent-link assignment transitions for the Link surface.

Single- and multi-selection parent-link review produces five bulk
mutations: mark the selected cilia as reviewed orphans, mark every
remaining unlinked cilium as an orphan, clear the selected links,
clear all links, and accept the remaining flagged suggestions. Each
captures an undo snapshot, mutates the parent-link registry, records
the snapshot, and emits the link/selection/edit signals.

This controller owns that orchestration without owning the QWidget, so
the transitions are exercised headlessly. The widget keeps thin methods
that forward to it and supplies the live selection, layer, and
annotator state through callbacks, mirroring
:class:`LinkManualAssignmentController`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ciliascope.contracts.sample_package import (
    ParentLink,
    is_explicit_parent_absence,
    is_human_reviewed_parent_link,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.linking.suggestion_acceptance import accept_parent_link_suggestions
from ciliascope_napari.surfaces.annotate.link.history import LinkHistory


class LinkBulkAssignmentController:
    """Own bulk parent-link transitions without owning the QWidget."""

    def __init__(
        self,
        *,
        state: AnnotationState,
        history: LinkHistory,
        drifted_reviewed_ids_getter: Callable[[], set[int]],
        scope_getter: Callable[[], str],
        base_coordinate_kwargs: Callable[[int], dict[str, float]],
        selected_review_row_cilium_ids: Callable[[], list[int]],
        selected_review_cilium_id: Callable[[], int | None],
        cilium_ids: Callable[[], list[int]],
        nucleus_ids: Callable[[], set[int]],
        unlinked_cilium_ids: Callable[[], list[int]],
        acceptable_suggestion_cilium_ids: Callable[[], list[int]],
        annotator_error_message: Callable[[str], str | None],
        viewer_has_layer: Callable[[Any], bool],
        mark_pending_orphan: Callable[[], None],
        clear_link_selection: Callable[[], None],
        clear_pending: Callable[[], None],
        pending_cilium_id_getter: Callable[[], int | None],
        activate_mask_layer: Callable[[], None],
        refresh_vectors: Callable[[], None],
        refresh_status: Callable[[], None],
        refresh_controls: Callable[[], None],
        set_status_text: Callable[[str], None],
        emit_link_changed: Callable[[], None],
        emit_selection_changed: Callable[[], None],
        emit_edit_recorded: Callable[[], None],
        rederive_machine_records: Callable[[], bool],
    ) -> None:
        self._state = state
        self._history = history
        # Read through a getter, not a captured reference: the widget can
        # rebind the set to a new object between calls, and the
        # transitions must always act on the live set.
        self._drifted_reviewed_ids_getter = drifted_reviewed_ids_getter
        self._scope_getter = scope_getter
        self._base_coordinate_kwargs = base_coordinate_kwargs
        self._selected_review_row_cilium_ids = selected_review_row_cilium_ids
        self._selected_review_cilium_id = selected_review_cilium_id
        self._cilium_ids = cilium_ids
        self._nucleus_ids = nucleus_ids
        self._unlinked_cilium_ids = unlinked_cilium_ids
        self._acceptable_suggestion_cilium_ids = acceptable_suggestion_cilium_ids
        self._annotator_error_message = annotator_error_message
        self._viewer_has_layer = viewer_has_layer
        self._mark_pending_orphan = mark_pending_orphan
        self._clear_link_selection = clear_link_selection
        self._clear_pending = clear_pending
        self._pending_cilium_id_getter = pending_cilium_id_getter
        self._activate_mask_layer = activate_mask_layer
        self._refresh_vectors = refresh_vectors
        self._refresh_status = refresh_status
        self._refresh_controls = refresh_controls
        self._set_status_text = set_status_text
        self._emit_link_changed = emit_link_changed
        self._emit_selection_changed = emit_selection_changed
        self._emit_edit_recorded = emit_edit_recorded
        # Orphaning or clearing cilia can free the nuclei they held, so a
        # parent withdrawn because of them is derived again in the same
        # undo step.
        self._rederive_machine_records = rederive_machine_records

    def mark_selected_orphans(self) -> None:
        selected_ids = self._selected_review_row_cilium_ids()
        if len(selected_ids) <= 1:
            self._mark_pending_orphan()
            return
        if not self._viewer_has_layer(self._state.layers.mask_layer):
            return
        live_ids = set(self._cilium_ids())
        orphan_ids = [cid for cid in selected_ids if cid in live_ids]
        if not orphan_ids:
            return
        annotator_error = self._annotator_error_message("marking selected orphans")
        if annotator_error is not None:
            self._set_status_text(annotator_error)
            self._refresh_controls()
            return
        drifted_reviewed_ids = self._drifted_reviewed_ids_getter()
        snapshot = self._history.capture(self._state, nucleus_bound=False)
        changed = False
        for cilium_id in orphan_ids:
            link = ParentLink(
                cilium_id=int(cilium_id),
                parent_nucleus_id=None,
                scope=self._scope_getter(),
                base_inference_hash=None,
                assignment_source="orphan",
                **self._base_coordinate_kwargs(cilium_id),
            )
            if self._state.link.link_for(int(cilium_id)) == link:
                continue
            self._state.link.set_link(int(cilium_id), link)
            drifted_reviewed_ids.discard(int(cilium_id))
            changed = True
        if changed:
            self._rederive_machine_records()
            self._history.record_snapshot(snapshot, self._state)
            self._emit_edit_recorded()
        self._clear_pending()
        self._clear_link_selection()
        self._refresh_vectors()
        self._activate_mask_layer()
        self._refresh_status()
        self._emit_link_changed()
        self._emit_selection_changed()

    def clear_all_links(self) -> None:
        if not self._state.link.links:
            return
        snapshot = self._history.capture(self._state)
        self._state.link.clear()
        before_token = self._history.latest_token()
        self._history.record_snapshot(snapshot, self._state)
        if self._history.latest_token() != before_token:
            self._emit_edit_recorded()
        self._clear_pending()
        self._refresh_vectors()
        self._refresh_status()
        self._emit_link_changed()

    def clear_selected_link(self) -> None:
        selected_ids = self._selected_review_row_cilium_ids()
        if not selected_ids:
            cilium_id = self._selected_review_cilium_id()
            selected_ids = [int(cilium_id)] if cilium_id is not None else []
        if not selected_ids:
            return
        ids_with_parent_links = [
            cid for cid in selected_ids if int(cid) in self._state.link.links
        ]
        if not ids_with_parent_links:
            return
        snapshot = self._history.capture(self._state, nucleus_bound=False)
        for cilium_id in ids_with_parent_links:
            self._state.link.remove_link(int(cilium_id))
            assert int(cilium_id) not in self._state.link
        self._rederive_machine_records()
        before_token = self._history.latest_token()
        self._history.record_snapshot(snapshot, self._state)
        if self._history.latest_token() != before_token:
            self._emit_edit_recorded()
        if self._pending_cilium_id_getter() in {int(cid) for cid in selected_ids}:
            self._clear_pending()
            self._clear_link_selection()
        self._refresh_vectors()
        self._refresh_status()
        self._emit_link_changed()

    def discard_suggestions(self) -> None:
        """Remove every machine parent-link suggestion, keeping human decisions.

        Drops every record a machine wrote, whether it names a parent
        or not (a proximity link, no nucleus in range, a withdrawn
        parent, a model's assignment). Human decisions are never
        touched: a link that is human-reviewed (an annotator click) or
        an explicit parent absence (an orphan claim) is preserved.
        Records nothing and emits nothing when there is no machine
        suggestion to remove.
        """
        machine_ids = [
            int(cilium_id)
            for cilium_id, link in self._state.link.links.items()
            if not is_human_reviewed_parent_link(link)
            and not is_explicit_parent_absence(link)
        ]
        if not machine_ids:
            return
        snapshot = self._history.capture(self._state, nucleus_bound=False)
        for cilium_id in machine_ids:
            self._state.link.remove_link(int(cilium_id))
            assert int(cilium_id) not in self._state.link
        before_token = self._history.latest_token()
        self._history.record_snapshot(snapshot, self._state)
        if self._history.latest_token() != before_token:
            self._emit_edit_recorded()
        if (
            self._pending_cilium_id_getter() is not None
            and int(self._pending_cilium_id_getter()) in set(machine_ids)
        ):
            self._clear_pending()
            self._clear_link_selection()
        self._refresh_vectors()
        self._refresh_status()
        self._emit_link_changed()

    def accept_remaining_suggestions(self) -> None:
        """Convert flagged parent-link and orphan suggestions to reviewed decisions."""
        acceptable_cilium_ids = set(self._acceptable_suggestion_cilium_ids())
        if not acceptable_cilium_ids:
            self._set_status_text("No suggestions.")
            self._refresh_controls()
            return
        annotator_error = self._annotator_error_message("bulk suggestion acceptance")
        if annotator_error is not None:
            self._set_status_text(annotator_error)
            self._refresh_controls()
            return
        snapshot = self._history.capture(self._state)
        result = accept_parent_link_suggestions(
            parent_links=self._state.link.links,
            candidate_cilium_ids=acceptable_cilium_ids,
            cilium_ids=self._cilium_ids(),
            nucleus_ids=self._nucleus_ids(),
            scope=self._scope_getter(),
            base_coordinate_for_cilium=self._base_coordinate_kwargs,
        )
        accepted = result.accepted
        skipped = result.skipped
        if accepted:
            self._state.link.apply_package_reopen(result.parent_links.values())
            self._history.record_snapshot(snapshot, self._state)
            self._emit_edit_recorded()
            self._refresh_vectors()
            self._refresh_status()
            self._emit_link_changed()
        elif skipped:
            self._refresh_vectors()
            self._refresh_status()
        parts = []
        if accepted:
            parts.append(f"accepted {accepted} suggestion{'s' if accepted != 1 else ''}")
        if skipped:
            parts.append(f"skipped {skipped}")
        self._set_status_text("; ".join(parts) if parts else "no suggestions to accept")
        self._refresh_controls()

    def mark_remaining_as_orphans(self) -> None:
        # Orphan records do not reference a nucleus id, so the nucleus
        # mask layer is not required. The annotator is positively
        # claiming every remaining cilium has no in-frame parent.
        if self._state.layers.mask_layer is None:
            return
        annotator_error = self._annotator_error_message("bulk orphan marking")
        if annotator_error is not None:
            self._set_status_text(annotator_error)
            self._refresh_controls()
            return
        changed = False
        snapshot = self._history.capture(self._state, nucleus_bound=False)
        for cilium_id in self._unlinked_cilium_ids():
            self._state.link.set_link(
                int(cilium_id),
                ParentLink(
                    cilium_id=int(cilium_id),
                    parent_nucleus_id=None,
                    scope=self._scope_getter(),
                    base_inference_hash=None,
                    assignment_source="orphan",
                    **self._base_coordinate_kwargs(cilium_id),
                ),
            )
            changed = True
        if changed:
            self._history.record_snapshot(snapshot, self._state)
            self._refresh_vectors()
            self._refresh_status()
            self._emit_edit_recorded()
            self._emit_link_changed()
