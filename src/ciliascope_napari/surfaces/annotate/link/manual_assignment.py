"""Manual parent-link assignment transitions for the Link surface."""

from __future__ import annotations

from collections.abc import Callable

from ciliascope.contracts.sample_package import ParentLink
from ciliascope.linking.parent_assignment import resolve_manual_parent_link_cardinality
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.annotate.link.history import LinkHistory


class LinkManualAssignmentController:
    """Own cilium/nucleus anchor transitions without owning the QWidget."""

    def __init__(
        self,
        *,
        state: AnnotationState,
        history: LinkHistory,
        drifted_reviewed_ids: set[int],
        enabled_getter: Callable[[], bool],
        label_at_cilium: Callable[[int, int], int | None],
        label_at_nucleus: Callable[[int, int], int | None],
        base_coordinate_kwargs: Callable[[int], dict[str, float]],
        annotator_error_message: Callable[[str], str | None],
        orphan_target_cilium_id: Callable[[], int | None],
        mask_layer_available: Callable[[], bool],
        select_cilium_for_review: Callable[[int, tuple[int, int]], None],
        select_nucleus_for_review: Callable[[int, tuple[int, int]], None],
        clear_link_selection: Callable[[], None],
        activate_mask_layer: Callable[[], None],
        activate_nucleus_layer: Callable[[], None],
        refresh_status: Callable[[], None],
        refresh_controls: Callable[[], None],
        refresh_vectors: Callable[[], None],
        set_status_text: Callable[[str], None],
        emit_link_changed: Callable[[], None],
        emit_selection_changed: Callable[[], None],
        emit_edit_recorded: Callable[[], None],
        scope_getter: Callable[[], str],
        allow_multiple_cilia_per_nucleus: Callable[[], bool],
        derive_link_records_for: Callable[[list[int]], bool],
        rederive_machine_records: Callable[[], bool],
    ) -> None:
        self._state = state
        self._history = history
        self._drifted_reviewed_ids = drifted_reviewed_ids
        self._enabled_getter = enabled_getter
        self._label_at_cilium = label_at_cilium
        self._label_at_nucleus = label_at_nucleus
        self._base_coordinate_kwargs = base_coordinate_kwargs
        self._annotator_error_message = annotator_error_message
        self._orphan_target_cilium_id = orphan_target_cilium_id
        self._mask_layer_available = mask_layer_available
        self._select_cilium_for_review = select_cilium_for_review
        self._select_nucleus_for_review = select_nucleus_for_review
        self._clear_link_selection = clear_link_selection
        self._activate_mask_layer = activate_mask_layer
        self._activate_nucleus_layer = activate_nucleus_layer
        self._refresh_status = refresh_status
        self._refresh_controls = refresh_controls
        self._refresh_vectors = refresh_vectors
        self._set_status_text = set_status_text
        self._emit_link_changed = emit_link_changed
        self._emit_selection_changed = emit_selection_changed
        self._emit_edit_recorded = emit_edit_recorded
        self._scope_getter = scope_getter
        self._allow_multiple_cilia_per_nucleus = allow_multiple_cilia_per_nucleus
        self._derive_link_records_for = derive_link_records_for
        # Clearing, relinking or orphaning a cilium can free the nucleus it
        # held, so a parent withdrawn because of it is derived again in the
        # same undo step.
        self._rederive_machine_records = rederive_machine_records
        self._pending_cilium_id: int | None = None
        self._pending_nucleus_id: int | None = None

    @property
    def pending_cilium_id(self) -> int | None:
        return self._pending_cilium_id

    @pending_cilium_id.setter
    def pending_cilium_id(self, value: int | None) -> None:
        self._pending_cilium_id = None if value is None else int(value)

    @property
    def pending_nucleus_id(self) -> int | None:
        return self._pending_nucleus_id

    @pending_nucleus_id.setter
    def pending_nucleus_id(self, value: int | None) -> None:
        self._pending_nucleus_id = None if value is None else int(value)

    def handle_cilium_click(self, row: int, col: int) -> None:
        if not self._enabled_getter() or self._state.layers.mask_layer is None:
            return
        label = self._label_at_cilium(row, col)
        if label == 0:
            self.pending_cilium_id = None
            self.pending_nucleus_id = None
            self._clear_link_selection()
            self._activate_mask_layer()
            self._refresh_status()
            self._emit_selection_changed()
            return
        if label is None:
            return
        cilium_id = int(label)
        if self.pending_nucleus_id is not None:
            self.commit_parent_link(
                cilium_id=cilium_id,
                nucleus_id=self.pending_nucleus_id,
            )
            return
        self.pending_cilium_id = cilium_id
        self.pending_nucleus_id = None
        self._select_cilium_for_review(cilium_id, (int(row), int(col)))
        self._activate_nucleus_layer()
        self._refresh_status()
        self._emit_selection_changed()

    def handle_nucleus_click(self, row: int, col: int) -> None:
        if (
            not self._enabled_getter()
            or self._state.layers.mask_layer is None
            or self._state.layers.nucleus_mask_layer is None
        ):
            return
        label = self._label_at_nucleus(row, col)
        if label is None:
            self._refresh_controls()
            self._emit_selection_changed()
            return
        if label == 0:
            if self.pending_cilium_id is None:
                self.pending_nucleus_id = None
                self._clear_link_selection()
                self._activate_nucleus_layer()
                self._refresh_status()
                self._emit_selection_changed()
                return
            cilium_id = self.pending_cilium_id
            removed_parent_link = cilium_id in self._state.link.links
            if removed_parent_link:
                snapshot = self._history.capture(self._state)
            self._state.link.remove_link(cilium_id)
            if removed_parent_link:
                self._rederive_machine_records()
                before_token = self._history.latest_token()
                self._history.record_snapshot(snapshot, self._state)
                if self._history.latest_token() != before_token:
                    self._emit_edit_recorded()
            self.pending_cilium_id = None
            self.pending_nucleus_id = None
            self._clear_link_selection()
            self._refresh_vectors()
            self._activate_mask_layer()
            self._refresh_status()
            self._emit_link_changed()
            self._emit_selection_changed()
            return
        nucleus_id = int(label)
        if self.pending_cilium_id is None:
            self.pending_nucleus_id = nucleus_id
            self._select_nucleus_for_review(nucleus_id, (int(row), int(col)))
            self._activate_mask_layer()
            self._refresh_status()
            self._emit_selection_changed()
            return
        self.commit_parent_link(
            cilium_id=self.pending_cilium_id,
            nucleus_id=nucleus_id,
        )

    def commit_parent_link(self, *, cilium_id: int, nucleus_id: int) -> None:
        annotator_error = self._annotator_error_message("linking")
        if annotator_error is not None:
            self._set_status_text(annotator_error)
            self._refresh_controls()
            return
        cardinality = resolve_manual_parent_link_cardinality(
            self._state.link.links,
            assigning_cilium_id=int(cilium_id),
            target_nucleus_id=int(nucleus_id),
            allow_multiple=self._allow_multiple_cilia_per_nucleus(),
        )
        if cardinality.blocking_reviewed_holder is not None:
            holder = cardinality.blocking_reviewed_holder
            # A human-reviewed holder keeps the nucleus; name it, and every
            # way to settle the clicked cilium, so a cilium whose only nearby
            # nucleus is taken is never left without a way out of the queue.
            self._set_status_text(
                f"Nucleus {int(nucleus_id)} already parents cilium {holder}, and "
                f"each nucleus parents one primary cilium; choose another nucleus "
                f"for cilium {int(cilium_id)}, mark cilium {int(cilium_id)} orphan, "
                f"or reassign cilium {holder} first."
            )
            self._refresh_controls()
            return
        # The annotator's click overrides any advisory machine prediction
        # holding the nucleus: each predicted holder loses its link and
        # gets the record the proximity rule writes for it now that the
        # annotator holds the nucleus, normally a withdrawn parent, which
        # the export gate treats as unresolved biology until the annotator
        # decides.
        displaced_predictions = list(cardinality.displaced_predictions)
        link = ParentLink(
            cilium_id=int(cilium_id),
            parent_nucleus_id=int(nucleus_id),
            scope=self._scope_getter(),
            base_inference_hash=None,
            assignment_source="annotator",
            **self._base_coordinate_kwargs(cilium_id),
        )
        changed = (
            self._state.link.link_for(int(cilium_id)) != link
            or bool(displaced_predictions)
        )
        if changed:
            snapshot = self._history.capture(self._state)
            self._state.link.set_link(int(cilium_id), link)
            assert self._state.link.link_for(int(cilium_id)) == link
            self._drifted_reviewed_ids.discard(int(cilium_id))
            for displaced in displaced_predictions:
                self._state.link.remove_link(displaced)
                self._drifted_reviewed_ids.discard(int(displaced))
            self._derive_link_records_for(displaced_predictions)
            self._rederive_machine_records()
            self._history.record_snapshot(snapshot, self._state)
            self._emit_edit_recorded()
        self.pending_cilium_id = None
        self.pending_nucleus_id = None
        self._clear_link_selection()
        self._refresh_vectors()
        self._activate_mask_layer()
        self._refresh_status()
        self._emit_link_changed()
        self._emit_selection_changed()

    def mark_pending_orphan(self) -> None:
        if not self._mask_layer_available():
            return
        cilium_id = self._orphan_target_cilium_id()
        if cilium_id is None:
            return
        annotator_error = self._annotator_error_message("marking orphan")
        if annotator_error is not None:
            self._set_status_text(annotator_error)
            self._refresh_controls()
            return
        link = ParentLink(
            cilium_id=int(cilium_id),
            parent_nucleus_id=None,
            scope=self._scope_getter(),
            base_inference_hash=None,
            assignment_source="orphan",
            **self._base_coordinate_kwargs(cilium_id),
        )
        changed = self._state.link.link_for(int(cilium_id)) != link
        if changed:
            snapshot = self._history.capture(self._state, nucleus_bound=False)
            self._state.link.set_link(int(cilium_id), link)
            stored_link = self._state.link.link_for(int(cilium_id))
            assert stored_link is not None
            assert stored_link.parent_nucleus_id is None
            assert stored_link.assignment_source == "orphan"
            self._drifted_reviewed_ids.discard(int(cilium_id))
            self._rederive_machine_records()
            self._history.record_snapshot(snapshot, self._state)
            self._emit_edit_recorded()
        self.pending_cilium_id = None
        self.pending_nucleus_id = None
        self._clear_link_selection()
        self._refresh_vectors()
        self._activate_mask_layer()
        self._refresh_status()
        self._emit_link_changed()
        self._emit_selection_changed()
