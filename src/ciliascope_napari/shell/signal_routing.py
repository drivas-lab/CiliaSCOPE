"""One-shot signal wiring for the composed napari dock widget.

This coordinator runs the dock's section-to-coordinator signal wiring as a
single pass during widget construction, after every section and runtime
coordinator already exists. It owns no runtime state: :meth:`wire` establishes
the Qt signal/slot graph for the load, schema/export, relationship, annotation
tool, identity, and run/training surfaces, then returns.

The composed widget is injected whole because the wiring fans across the
entire assembled surface (every workflow section plus the annotate-workflow,
lifecycle, mutation, and edit-session coordinators) and many connected slots
are methods the widget itself owns. Several connected lambdas also read
late-bound widget state at emission time, such as whether the
annotate-workflow controller is present, so they close over the widget
reference rather than capturing a value here.

The edit-session bar wiring is not here: it belongs to the edit-session
surface initialisation sequence, which is ordered against that coordinator's
creation and widget placement rather than this section-signal pass.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QTimer


class SignalRoutingController:
    """Connect the assembled sections and coordinators to their slots."""

    def __init__(self, widget: Any) -> None:
        self._widget = widget

    def wire(self) -> None:
        self._wire_session_preference_signals()
        self._wire_sample_loader_signals()
        self._wire_schema_and_export_signals()
        self._wire_relationship_signals()
        self._wire_annotation_tool_signals()
        self._wire_identity_signals()
        self._wire_run_and_training_signals()

    def _wire_session_preference_signals(self) -> None:
        w = self._widget
        routing = w._workspace_preference_routing
        w.session.signals.workspace_root_changed.connect(
            routing.on_workspace_root_preference_changed
        )
        # Connected after the routing above, which gives the session its new
        # workspace folder first.
        w.session.signals.workspace_root_changed.connect(w._follow_result_folders)
        w.session.signals.measurement_output_dir_changed.connect(w._follow_result_folders)
        w.session.signals.workspace_root_changed.connect(
            lambda *_changed: w._purge_expired_deleted_runs()
        )
        w.session.signals.package_export_root_changed.connect(
            routing.on_package_export_root_preference_changed
        )
        w.session.signals.cilium_mask_fill_mode_changed.connect(
            w._on_cilium_mask_fill_mode_preference_changed
        )
        # The Export annotations controls give a missing annotator name as
        # the reason they are disabled; a name set since takes that reason
        # down.
        w.session.signals.annotator_identity_changed.connect(
            lambda *_: w.save_tab_body is not None
            and w.save_tab_body.return_export_section.refresh_async()
        )
        # Building the annotated-data folder records who built it, so Corpus
        # gives a missing name as the reason Build is disabled; a name set
        # since enables it without a table reload.
        w.session.signals.annotator_identity_changed.connect(
            lambda *_: w.corpus_tab_section.refresh_build_controls()
        )

    def _wire_sample_loader_signals(self) -> None:
        w = self._widget
        # A marker declared, edited or removed in Settings is offered at once
        # in the Load images tab's marker dropdowns, without reopening the image.
        w.settings_section.markers_section.library_changed.connect(
            w.sample_loader_section.refresh_marker_choices
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w._annotate_workflow_coord._handle_sample_loaded_interrupt()
        )
        w.sample_loader_section.sample_loaded.connect(w._lifecycle.on_sample_loaded)
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w.working_copy_section.refresh_state()
        )
        # The Masks tab says when the image just opened has masks only in
        # its working copy; that is known once its working copy is found.
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w.annotate_section.refresh_empty_state()
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w._sync_header_sample_switcher()
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w._sync_spec_overrides_editor()
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w.measure_section.on_sample_context_changed()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w._annotate_workflow_coord._exit_annotate_workflow_to_neutral(
                "sample_load"
            )
        )
        w.sample_loader_section.package_loaded.connect(
            w._lifecycle.on_package_loaded
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w.working_copy_section.refresh_state()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w._sync_header_sample_switcher()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w._sync_spec_overrides_editor()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w.measure_section.on_sample_context_changed()
        )
        w.sample_loader_section.sample_failed.connect(w._lifecycle.on_sample_failed)
        w.sample_loader_section.sample_failed.connect(
            lambda *_: w._sync_header_sample_switcher()
        )
        w.sample_loader_section.fov_switch_requested.connect(w._lifecycle.switch_fov)
        w.sample_loader_section._fov_switch_has_external_handler = True
        w.sample_loader_section.pixel_size_suggestion_applied.connect(
            w._lifecycle.apply_user_supplied_pixel_size
        )
        # The suggestion / auto-derive path applies the value with the
        # spinbox signals blocked, so it never reaches the valueChanged
        # fan-out; refresh the Run/Predict section here too so the blocker
        # clears on that path as well.
        w.sample_loader_section.pixel_size_suggestion_applied.connect(
            lambda _value: w.run_section.refresh_controls()
        )
        w.sample_loader_section.pixel_size_decisions_changed.connect(
            w._on_pixel_size_decisions_changed
        )
        w.sample_loader_section.stored_pixel_size_refused.connect(
            w._on_stored_pixel_size_refused
        )
        w.sample_loader_section.set_annotator_in_settings_requested.connect(
            w._open_settings_annotator_identity
        )
        # A swatch change rewrites preferences and pushes the new colormap
        # onto the affected image layer; link and basal badge contrast comes
        # from the same channel colour, except while an edit session has
        # intentionally frozen annotation overlays.
        w.sample_loader_section.channel_color_changed.connect(
            lambda _role: (
                w._annotate_workflow_coord._refresh_link_overlay_after_channel_color_change()
            )
        )
        w.sample_loader_section.channel_color_changed.connect(
            lambda _role: (
                w._annotate_workflow_coord._refresh_basal_overlay_after_channel_color_change()
            )
        )
        w.sample_loader_section.channel_color_changed.connect(
            lambda _role: (
                w._annotate_workflow_coord._refresh_basal_points_after_channel_color_change()
            )
        )

    def _wire_schema_and_export_signals(self) -> None:
        w = self._widget
        w.mask_schema_section.schema_selected.connect(w._lifecycle.on_schema_selected)
        w.mask_schema_section.schema_selected.connect(
            lambda *_: w._refresh_save_empty_state_visibility()
        )
        w.mask_schema_section.schema_selected.connect(
            lambda *_: w._annotate_workflow_coord._apply_annotate_mask_visibility_filter()
        )
        w.export_section.export_succeeded.connect(w._lifecycle.on_export_succeeded)
        w.export_section.export_succeeded.connect(
            lambda *_: w._refresh_save_empty_state_visibility()
        )

    def _wire_relationship_signals(self) -> None:
        w = self._widget
        w.linking_section.link_changed.connect(
            w._annotation_mutation_coord.on_annotation_mutated
        )
        w.linking_section.user_link_changed.connect(
            w._cohort_persistence.mark_current_field_edited
        )
        w.linking_section.automatic_link_changed.connect(
            w._cohort_persistence.materialize_current_field
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w._annotate_workflow_coord._apply_annotate_mask_visibility_filter()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w._annotate_workflow_coord._apply_annotate_mask_visibility_filter()
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: w._annotate_workflow_coord._refresh_annotate_entry_panel()
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: w._annotate_workflow_coord._refresh_annotate_entry_panel()
        )
        w.sample_loader_section.sample_loaded.connect(
            lambda *_: (
                w.nucleus_object_editor.clear(),
                w.nucleus_object_overlay.refresh(),
                w.cilium_overlap_overlay.refresh(),
            )
        )
        w.sample_loader_section.package_loaded.connect(
            lambda *_: (
                w.nucleus_object_editor.clear(),
                w.nucleus_object_overlay.refresh(),
                w.cilium_overlap_overlay.refresh(),
                w.nucleus_object_editor.refresh_panel(),
            )
        )
        w.linking_section.selection_changed.connect(
            w._annotate_workflow_coord._refresh_link_selection_state
        )
        w.basal_body_section.annotation_changed.connect(
            w._annotation_mutation_coord.on_user_annotation_mutated
        )
        w.basal_body_section.selection_changed.connect(
            w._annotate_workflow_coord._refresh_link_selection_state
        )
        w.basal_body_section.placement_controller.mode_changed.connect(
            w._annotate_workflow_coord._on_basal_placement_mode_changed
        )

    def _wire_annotation_tool_signals(self) -> None:
        w = self._widget
        # The notice that a cilium is in pieces, with its Split fragments
        # action, is for the canvas with no edit open: pressed during an
        # edit of another object it would end that edit and lose what was
        # drawn. The notice is otherwise refreshed only when a mask
        # changes, so it is also refreshed when the Masks tab enters or
        # leaves an edit. The mode is announced before the edit session
        # has started, hence the refresh once control returns.
        w.annotate_workflow_controller.mode_changed.connect(
            lambda *_: QTimer.singleShot(
                0, w.annotate_section.refresh_disconnected_pieces_notice
            )
        )
        w.instance_edit_section.edit_applied.connect(w._lifecycle.on_instance_edit_applied)
        w.closed_contour_section.contour_applied.connect(
            w._annotate_workflow_coord._on_closed_contour_applied
        )
        w.sample_loader_section.annotator_edit.textChanged.connect(
            w.linking_section.refresh_controls
        )
        w.sample_loader_section.annotator_edit.textChanged.connect(
            w.basal_body_section.refresh_controls
        )
        # A pixel size that is put in use changes what the image's package
        # records; a typed number the form refuses changes nothing and is
        # not an edit of the image.
        w.sample_loader_section.pixel_size_um_spin.valueChanged.connect(
            lambda value: (
                None
                if w.sample_loader_section.typed_pixel_size_is_refused(value)
                else w._annotation_mutation_coord.on_user_annotation_mutated()
            )
        )
        # A pixel-size recalibration changes how the authored micron
        # brush width maps to layer pixels; the edit-session coordinator
        # re-sources the converted brush and the pane readout, and the
        # cilium-trace section re-sources its stroke and width readout.
        w.sample_loader_section.pixel_size_um_spin.valueChanged.connect(
            lambda _value: w._edit_session_coord.on_pixel_size_changed()
        )
        w.sample_loader_section.pixel_size_um_spin.valueChanged.connect(
            lambda _value: w.cilium_trace_section.on_pixel_size_changed()
        )
        # The Run/Predict section gates on a present pixel size; a manual
        # spinbox edit must refresh it so the "set pixel size on the Load
        # tab" blocker clears and the run buttons enable without waiting
        # for an unrelated event (sample reload, schema/marker change).
        w.sample_loader_section.pixel_size_um_spin.valueChanged.connect(
            lambda _value: w.run_section.refresh_controls()
        )

    def _wire_identity_signals(self) -> None:
        w = self._widget
        w.sample_loader_section.sample_id_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        w.sample_loader_section.slide_id_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        w.sample_loader_section.annotator_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        w.sample_loader_section.microscope_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        w.sample_loader_section.protocol_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        w.sample_loader_section.cell_line_edit.textChanged.connect(
            w._lifecycle.on_identity_mutated
        )
        # A stain or a Role named on a channel row renames the image's
        # channels and leaves its masks as they were.
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w._annotation_mutation_coord.on_user_channel_labels_mutated
        )
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w.run_section.on_channel_marker_assignments_changed
        )
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w.basal_body_section.refresh_controls
        )
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w._refresh_basal_tab_availability
        )
        # The Channels block is the single channel->marker binding surface, so
        # a binding change there is what re-syncs the spec-overrides editor and
        # the inactive-sections footer.
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w._sync_spec_overrides_editor
        )
        w.sample_loader_section.channel_marker_assignments_changed.connect(
            w._on_folder_plane_choices_changed
        )
        w.sample_loader_section.packed_channel_binding_persisted.connect(
            w._on_folder_plane_choices_changed
        )
        # Role = Cilium on a channel row names the channel the cilium model
        # reads; Find cilia, Measure, the mask palette and the Masks footer
        # read it.
        w.sample_loader_section.spec_overrides_changed.connect(
            w._on_spec_overrides_changed
        )
        # A complete packed-overlay mapping is already durable in preferences.
        # Close the working-copy generation synchronously so an immediate row
        # click cannot race the autosave debounce and show a false unsaved-edit
        # prompt. Incomplete declarations and per-file overrides keep the
        # ordinary dirty-navigation protection.
        w.sample_loader_section.packed_channel_binding_persisted.connect(
            lambda: w._working_copy_coord.save_current_snapshot(autosave=True)
        )

    def _wire_run_and_training_signals(self) -> None:
        w = self._widget
        w.run_section.load_requested.connect(
            lambda: w.workflow_tabs.setCurrentIndex(w.workflow_tab_indices["Load"])
        )
        w.run_section.annotate_requested.connect(
            lambda: w.workflow_tabs.setCurrentIndex(w.workflow_tab_indices["Annotate"])
        )
        w.linking_section.predict_requested.connect(
            lambda: w.workflow_tabs.setCurrentIndex(w.workflow_tab_indices["Run"])
        )
        w.basal_body_section.predict_requested.connect(
            lambda: w.workflow_tabs.setCurrentIndex(w.workflow_tab_indices["Run"])
        )
        w.export_section.annotate_requested.connect(
            lambda: w.workflow_tabs.setCurrentIndex(w.workflow_tab_indices["Annotate"])
        )
        # An applied prediction that writes over a mask on the canvas is one
        # brush undo step: Undo gives back the mask and every record with it.
        w.run_section.prediction_replacing_layer.connect(
            w._brush_recorder.begin_layer_replacement
        )
        w.run_section.prediction_replaced_layer.connect(
            w._brush_recorder.finish_layer_replacement
        )
        # Base points a run placed while creating the cilium layer have no
        # layer-replacement step to fold into; the Basal tab records one, and
        # the parent links proposed right after the run fold into it, so the
        # run is one Undo.
        def _record_model_base_points(before) -> None:
            w._brush_recorder.fold_next_link_run(
                w.basal_body_section.record_model_base_points(before)
            )

        w.run_section.model_base_points_placed.connect(_record_model_base_points)
        w.run_section.cascade_parentage_ready.connect(w.linking_section.carry_cascade_links)
        w.run_section.run_applied.connect(w._lifecycle.on_run_applied)
        # A run can place predicted base points on an image with no
        # centrosome channel, which opens the Basal bodies section there.
        w.run_section.run_applied.connect(lambda *_: w._refresh_basal_tab_availability())
        w.run_section.run_applied.connect(lambda *_: w._sync_inactive_sections_footer())
        w.run_section.run_applied.connect(lambda *_: w._refresh_save_empty_state_visibility())
        w.run_section.run_applied.connect(
            w._annotate_workflow_coord._apply_annotate_mask_visibility_filter
        )
        # A prediction populates the cilium mask but, unlike a paint burst,
        # never starts the coalescing summary flush that re-evaluates the
        # stage gates. Re-run the precondition check when a run is applied so
        # Measure unlocks the moment a prediction lands, with no finalisation
        # or tab round-trip.
        w.run_section.run_applied.connect(lambda *_: w.refresh_section_preconditions())
        w.run_section.status_event.connect(w._on_status_event)
        train_tab = w.train_tab_section
        train_tab.status_event.connect(w._on_status_event)

        def _release_training_close_guard(source: str, message: str) -> None:
            # The close guard is set when a close attempt is refused
            # because training is still running; the Train tab's
            # progress clear marks that training as finished, so the
            # guard message comes down with it. Scoped to the Train
            # tab's signal so another surface ending its own run
            # cannot release a guard that is still waiting on training.
            if source == "inference_progress" and not message:
                w._status_footer_routing.clear_status_source("lifecycle_guard")

        train_tab.status_event.connect(_release_training_close_guard)
        train_tab.model_installed.connect(w._on_trained_model_installed)
        train_tab.open_package_requested.connect(w._open_package_for_training)
        w.session.signals.sample_package_dirs_changed.connect(train_tab.mark_packages_changed)
        # Surface both auto-recoveries once the status footer is live, joined
        # into one runtime-error notice so a launch that repaired both the
        # preferences file and a workspace-root file shows both rather than one
        # clobbering the other. Each renamed .broken-<utc> copy sits alongside
        # the fresh state so the annotator can recover prior values if the
        # corruption was external (disk fault, an interrupted save).
        runtime_error_notices: list[str] = []
        if w._preferences_reset_notice:
            runtime_error_notices.append(w._preferences_reset_notice)
        if w._workspace_recovery_note:
            runtime_error_notices.append(w._workspace_recovery_note)
        if runtime_error_notices:
            w.set_status_source("runtime_error", " ".join(runtime_error_notices))
        if w._workspace_startup_notice:
            w.set_transient_status(
                w._workspace_startup_notice,
                clear_after_ms=10000,
            )
        # Runs deleted from this workspace longer ago than the trash keeps
        # them are removed for good now that it is opened.
        w._purge_expired_deleted_runs()
