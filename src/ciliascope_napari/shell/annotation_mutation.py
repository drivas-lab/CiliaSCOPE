"""Annotation mutation and mask-layer event coordination."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from ciliascope_napari.shared.layers.mask_events import MaskLayerEventSubscription


class AnnotationMutationCoordinator:
    def __init__(
        self,
        *,
        state: Any,
        target_router: Any,
        brush_recorder: Any,
        selection_overlay: Any,
        instance_edit_section: Any,
        linking_section: Any,
        basal_body_section: Any,
        get_export_section: Callable[[], Any],
        mask_coordinator: Any,
        smart_add_coordinator: Any,
        edit_session_coordinator: Callable[[], Any | None],
        working_copy_section: Callable[[], Any | None],
        set_fov_dirty: Callable[[bool], None],
        schedule_working_autosave: Callable[..., None],
        notify_cohort_edit: Callable[[], None] | None = None,
        unrestored_work_would_be_buried: Callable[[], bool] | None = None,
        notify_cohort_relabel: Callable[[], None] | None = None,
    ) -> None:
        self._state = state
        self._cilium_mask_events = MaskLayerEventSubscription({})
        self._nucleus_mask_events = MaskLayerEventSubscription({})
        self._target_router = target_router
        self._brush_recorder = brush_recorder
        self._selection_overlay = selection_overlay
        self._instance_edit_section = instance_edit_section
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._get_export_section = get_export_section
        self._mask_coordinator = mask_coordinator
        self._smart_add_coordinator = smart_add_coordinator
        self._edit_session_coordinator = edit_session_coordinator
        self._working_copy_section = working_copy_section
        self._set_fov_dirty = set_fov_dirty
        self._schedule_working_autosave = schedule_working_autosave
        # Fired from explicitly user-authored export mutations so the canonical
        # cohort package cannot lag behind links, basal bodies, calibration,
        # channel declarations, review, identity, or mask changes. The generic
        # refresh hook is also used during package rehydration, so it must not
        # itself classify every refresh as a biological edit.
        self._notify_cohort_edit = notify_cohort_edit or (lambda: None)
        # Fired when a person names a channel's stain or the channel the
        # cilium model reads: the image's channels are called something
        # else, its masks are as they were. Without its own receiver it is
        # told as any other user-authored change.
        self._notify_cohort_relabel = notify_cohort_relabel or self._notify_cohort_edit
        # Whether an autosave written now would replace a working copy that
        # holds masks or a declaration the canvas does not show, with a
        # canvas that adds nothing drawn. See ``on_annotation_mutated``.
        self._unrestored_work_would_be_buried = unrestored_work_would_be_buried or (
            lambda: False
        )
        self._suppress_mask_event_handlers = 0

    @property
    def suppress_mask_event_handlers(self) -> int:
        return self._suppress_mask_event_handlers

    @suppress_mask_event_handlers.setter
    def suppress_mask_event_handlers(self, value: int) -> None:
        self._suppress_mask_event_handlers = int(value)

    @contextmanager
    def suppress_mask_events(self) -> Iterator[None]:
        """Suppress the mask-content and paint handlers for the duration
        of a programmatic layer-data write that is a redraw rather than a
        user edit (e.g. re-deriving a projection), so it is not processed
        as an annotation mutation."""

        self._suppress_mask_event_handlers += 1
        try:
            yield
        finally:
            self._suppress_mask_event_handlers -= 1

    def connect_mask_content_events(self) -> None:
        self._cilium_mask_events.disconnect()
        self._cilium_mask_events = MaskLayerEventSubscription(
            {
                "data": lambda event=None: self.on_mask_content_changed(event),
                "paint": lambda event=None: self.on_primary_mask_painted(event),
            }
        )
        self._cilium_mask_events.connect(self._state.layers.mask_layer)
        self._nucleus_mask_events.disconnect()
        self._nucleus_mask_events = MaskLayerEventSubscription(
            {
                "data": lambda event=None: self.on_nucleus_mask_content_changed(event),
                "paint": lambda event=None: self.on_nucleus_mask_painted(event),
            }
        )
        self._nucleus_mask_events.connect(self._state.layers.nucleus_mask_layer)
        # Re-arm the brush undo baseline for whichever layers are the
        # recording targets. The snapshot-diff recording path needs a pre-edit
        # snapshot of the layer, and its data event fires after the edit; every
        # layer swap routes through here, so arming here keeps the first edit
        # after a swap undoable instead of silently dropping it. The mask a
        # change is compared against to find which objects it touched is
        # taken here as well, from the layers of the image that is open: a
        # comparison against the mask of the image shown before, or against
        # nothing, clears the links of objects the change did not touch.
        self._brush_recorder.capture_brush_snapshot("cilium")
        self._brush_recorder.capture_brush_snapshot("nucleus")
        self._target_router.install_click_to_select_callbacks()
        self._target_router.suppress_labels_key_bindings()

    def disconnect_mask_events(self) -> None:
        """Release both layer subscriptions; idempotent across calls."""

        self._cilium_mask_events.disconnect()
        self._nucleus_mask_events.disconnect()

    def disconnect_nucleus_mask_events(self) -> None:
        """Release only the nucleus-layer subscription.

        Used by lifecycle paths that retire the nucleus layer
        independently of the cilium layer (e.g., a nucleus-only
        re-run that swaps the layer reference).
        """

        self._nucleus_mask_events.disconnect()

    def set_layer_data_without_mask_event_refresh(self, layer: Any, data: Any) -> None:
        self._suppress_mask_event_handlers += 1
        try:
            layer.data = data
        finally:
            self._suppress_mask_event_handlers -= 1
        self._brush_recorder.capture_brush_snapshot("cilium")
        self._brush_recorder.capture_brush_snapshot("nucleus")
        self._selection_overlay.bind()
        self._target_router.install_click_to_select_callbacks()

    def refresh_after_smart_add_mutation(self) -> None:
        # A click-add import and its rejection write the mask with the mask
        # event handlers suppressed.
        self._mask_coordinator.hold_records_to_masks()
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()
        self._get_export_section().refresh_enabled()
        self._mask_coordinator.refresh_tool_palette_enablement()
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()
        self._mask_coordinator.refresh_workflow_summary()

    def _notify_cohort_edit_after_records(self) -> None:
        """Tell the folder of a mask change, once the records follow the new mask.

        The folder is told after the mask handlers run, because the first
        write of an image without a package stores the state at that moment,
        including the relationships and centerlines those handlers reconcile.
        """

        self._notify_cohort_edit()

    def on_mask_content_changed(self, event: Any = None) -> None:
        if self._suppress_mask_event_handlers:
            return
        self._schedule_working_autosave()
        self._mask_coordinator.on_mask_content_changed(event)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        self._notify_cohort_edit_after_records()

    def on_nucleus_mask_content_changed(self, event: Any = None) -> None:
        if self._suppress_mask_event_handlers:
            return
        self._schedule_working_autosave()
        self._mask_coordinator.on_nucleus_mask_content_changed(event)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        self._notify_cohort_edit_after_records()

    def on_primary_mask_painted(self, event: Any = None) -> None:
        if self._suppress_mask_event_handlers:
            edit_session = self._edit_session_coordinator()
            if edit_session is not None:
                edit_session.on_paint_event_during_session(event)
            return
        self._set_fov_dirty(True)
        self._schedule_working_autosave()
        self._mask_coordinator.on_primary_mask_painted(event)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        self._notify_cohort_edit_after_records()

    def on_nucleus_mask_painted(self, event: Any = None) -> None:
        if self._suppress_mask_event_handlers:
            edit_session = self._edit_session_coordinator()
            if edit_session is not None:
                edit_session.on_paint_event_during_session(event)
            return
        self._set_fov_dirty(True)
        self._schedule_working_autosave()
        self._mask_coordinator.on_nucleus_mask_painted(event)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        self._notify_cohort_edit_after_records()

    def on_annotation_mutated(self, *, channel_choices: bool = False) -> bool:
        """Bring the records and the surfaces up to date and ask for an autosave.

        Returns False when the change was held back from the working copy
        (see the comment below), True otherwise. ``channel_choices`` says
        the change only renamed the image's channels, which the save's
        footer line then says.
        """

        # Undo, Done and deleting, merging or splitting objects change the
        # masks without reaching the mask event handlers, and report the
        # change here. The centerlines, links and basal
        # bodies are brought into line with the masks before the working
        # copy and the folder are asked to store the change.
        self._mask_coordinator.hold_records_to_masks()
        # An image can be open without the masks its working copy holds:
        # opening restores nothing. A change that is not a drawing (a name,
        # a pixel size, a channel) would then write an autosave of a canvas
        # without those masks, and the restore action, which brings back
        # the newest autosave, would no longer reach them. Such a change is
        # not written to the working copy and does not count as unsaved
        # work. Once the person draws, erases or restores, the canvas holds
        # their work and autosaves are written as usual. The folder is
        # not written either: its package would be stamped as newer than
        # the working copy while holding the masks it already had.
        held_back = self._unrestored_work_would_be_buried()
        if not held_back:
            self._set_fov_dirty(True)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        self._mask_coordinator.mark_export_affecting_mutation()
        self._mask_coordinator.notify_annotation_mutated()
        if not held_back:
            if channel_choices:
                self._schedule_working_autosave(channel_choices=True)
            else:
                self._schedule_working_autosave()
        section = self._working_copy_section()
        if section is not None:
            section.refresh_state()
        return not held_back

    def on_user_annotation_mutated(self) -> None:
        """Refresh mutation state and persist an explicitly user-authored change."""

        if self.on_annotation_mutated():
            self._notify_cohort_edit()

    def on_user_channel_labels_mutated(self) -> None:
        """Refresh mutation state and keep a change of the image's channel stains or roles.

        A change of what the channels are called, not of the masks, so the
        folder is told of it as one (``notify_cohort_relabel``).
        """

        if self.on_annotation_mutated(channel_choices=True):
            self._notify_cohort_relabel()

    def on_nucleus_object_saved(
        self,
        nucleus_id: int,
        geometry_changed: bool,
    ) -> None:
        self._set_fov_dirty(True)
        self._smart_add_coordinator.align_imported_prediction_masks_with_current()
        if geometry_changed:
            self._mask_coordinator.invalidate_nucleus_mask_edit({int(nucleus_id)})
            # A reshaped nucleus can take another one's last pixels in the
            # label mask.
            self._mask_coordinator.hold_records_to_masks()
        else:
            self._mask_coordinator.mark_export_affecting_mutation()
            self._mask_coordinator.notify_annotation_mutated()
        self._schedule_working_autosave()
        self._notify_cohort_edit()
        section = self._working_copy_section()
        if section is not None:
            section.refresh_state()
