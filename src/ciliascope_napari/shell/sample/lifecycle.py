"""Sample lifecycle coordination for the CiliaSCOPE napari widget.

Owns the signal handlers and state transitions triggered by sample load,
package load, schema selection, run completion, export, and field-of-view
switching, so the dock widget itself only composes surfaces.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QMessageBox

from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.finalization.sample_finalization import FinalizeResult
from ciliascope.name_lists import some_names
from ciliascope_napari.shared.layers.layer_writes import set_selected_label
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoadApplicationPort,
    SampleLoaderExportPort,
)


RESTORE_WORKING_COPY_REASON = "restore the saved draft"
"""The reason a restore of the image's working copy gives for replacing what is on the canvas."""


def what_follows_the_edit(reason: str) -> tuple[str, str]:
    """The verb on the buttons and the clause of the question for what an open edit holds up.

    ``reason`` is what the person asked for ("switch FOV", "close the
    application", "close the widget", :data:`RESTORE_WORKING_COPY_REASON`).
    Quitting, closing and restoring the working copy name themselves;
    anything else replaces the sample on the canvas. The verb is one of
    ``quit``, ``close``, ``restore`` and ``switch``; the sample-change
    status line words what did not happen from it.
    """

    if reason == "close the application":
        return "quit", "before quitting"
    if reason.startswith("close"):
        return "close", "before closing"
    if reason == RESTORE_WORKING_COPY_REASON:
        return "restore", "before restoring the saved draft"
    return "switch", "before switching images"


def confirm_edit_session_navigation(
    *,
    parent: Any,
    is_edit_session_active: Callable[[], bool],
    save_edit_session: Callable[[], bool | None],
    discard_edit_session: Callable[[], None],
    reason: str = "switch FOV",
) -> bool:
    """Ask how to handle an active edit session before what ``reason`` names goes ahead."""

    if not is_edit_session_active():
        return True

    verb, when = what_follows_the_edit(reason)
    message_box = QMessageBox(parent)
    message_box.setWindowTitle("Open edit")
    message_box.setText(f"Save the open edit {when}?")
    # "and", not "&": Qt reads an ampersand in a button caption as the mark
    # of its keyboard shortcut and shows it as an underline, not as "&".
    save_button = message_box.addButton(f"Save and {verb}", QMessageBox.AcceptRole)
    discard_button = message_box.addButton(
        f"Discard and {verb}",
        QMessageBox.DestructiveRole,
    )
    cancel_button = message_box.addButton("Cancel", QMessageBox.RejectRole)
    message_box.setDefaultButton(cancel_button)
    exec_method = getattr(message_box, "exec", None) or getattr(message_box, "exec_")
    exec_method()
    clicked = message_box.clickedButton()
    if clicked is save_button:
        saved = save_edit_session()
        return saved is not False and not is_edit_session_active()
    if clicked is discard_button:
        discard_edit_session()
        return not is_edit_session_active()
    return False


class SampleLifecycleCoordinator:
    """Coordinates sample lifecycle events across widget sections.

    This is a plain Python class (no QWidget, no QObject).  The widget
    constructs it after ``_build_ui()`` and the other coordinators,
    passing all dependencies as keyword-only arguments. It owns one
    single-shot timer, parented to the Find section widget it is given.
    """

    def __init__(
        self,
        *,
        # Core state and session
        state: Any,
        session: Any,
        # Sections
        sample_loader_export_port: SampleLoaderExportPort,
        sample_load_application_port: SampleLoadApplicationPort,
        mask_schema_section: Any,
        instance_edit_section: Any,
        closed_contour_section: Any,
        cilium_trace_section: Any,
        get_export_section: Callable[[], Any],
        linking_section: Any,
        basal_body_section: Any,
        run_section: Any,
        metadata_section: Any,
        smart_add_section: Any,
        target_radio: Any,
        tool_palette: Any,
        train_tab: Any | None,
        # Coordinators
        mask_coordinator: Any,
        workspace_history: Any,
        selection_overlay: Any,
        # Widget-level callables
        set_status: Callable[[str], None],
        on_annotation_mutated: Callable[[], bool | None],
        notify_cohort_edit: Callable[[], None] | None = None,
        connect_mask_content_events: Callable[[], None],
        refresh_save_empty_state: Callable[[], None],
        refresh_annotate_target_hint: Callable[[], None],
        refresh_workflow_summary: Callable[[], None],
        refresh_basal_tab_availability: Callable[[], None],
        schedule_parent_link_prediction: Callable[[], None],
        refresh_palette_action_state: Callable[[], None],
        refresh_tool_palette_enablement: Callable[[], None],
        clear_edit_session_history: Callable[[], None],
        cancel_smart_add_run: Callable[[], None],
        uninstall_smart_add_callbacks: Callable[[], None],
        clear_smart_add_preview: Callable[[], None],
        disconnect_mask_events: Callable[[], None],
        stop_timers: Callable[[], None],
        clear_smart_add_histories: Callable[[], None],
        set_smart_add_overlap_context: Callable[[Any], None],
        set_filtered_nucleus_context: Callable[[Any], None],
        set_fov_dirty: Callable[[bool], None],
        prepare_sample_change: Callable[..., object],
        clear_brush_snapshots: Callable[[], None],
        clear_brush_histories: Callable[[], None],
        persistence_source_changed: Callable[[], None] | None = None,
        persistence_package_source_changed: Callable[[Path], None] | None = None,
        # Told the annotator a loaded package records (and that name's
        # recorded origin), once its masks are on the canvas: they are that
        # person's until someone changes them (see ``MaskAuthorship``).
        keep_mask_author: Callable[[Any], None] | None = None,
        # Cohort field switching (non-destructive persist/restore). Optional so
        # existing construction and tests keep working; when both the provider
        # returns a session and the policy is present, a field switch persists
        # the outgoing field and restores the incoming one from the store.
        cohort_session_provider: Callable[[], Any] | None = None,
        switch_persistence: Any | None = None,
        current_fov_index: Callable[[], int] | None = None,
    ) -> None:
        self._state = state
        self._session = session

        # Sections
        self._sample_loader_export = sample_loader_export_port
        self._sample_load_application = sample_load_application_port
        self._mask_schema_section = mask_schema_section
        self._instance_edit_section = instance_edit_section
        self._closed_contour_section = closed_contour_section
        self._cilium_trace_section = cilium_trace_section
        self._get_export_section = get_export_section
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._run_section = run_section
        self._metadata_section = metadata_section
        self._smart_add_section = smart_add_section
        self._target_radio = target_radio
        self._tool_palette = tool_palette
        self._train_tab = train_tab

        # Coordinators
        self._mask_coordinator = mask_coordinator
        self._workspace_history = workspace_history
        self._selection_overlay = selection_overlay

        # Widget-level callables
        self._set_status = set_status
        self._report_annotation_mutated = on_annotation_mutated
        self._notify_cohort_edit = notify_cohort_edit or (lambda: None)
        self._connect_mask_content_events = connect_mask_content_events
        self._refresh_save_empty_state = refresh_save_empty_state
        self._refresh_annotate_target_hint = refresh_annotate_target_hint
        self._refresh_workflow_summary = refresh_workflow_summary
        self._refresh_basal_tab_availability = refresh_basal_tab_availability
        self._schedule_parent_link_prediction = schedule_parent_link_prediction
        self._refresh_palette_action_state = refresh_palette_action_state
        self._refresh_tool_palette_enablement = refresh_tool_palette_enablement
        self._clear_edit_session_history = clear_edit_session_history
        self._cancel_smart_add_run = cancel_smart_add_run
        self._uninstall_smart_add_callbacks = uninstall_smart_add_callbacks
        self._clear_smart_add_preview = clear_smart_add_preview
        self._disconnect_mask_events = disconnect_mask_events
        self._stop_timers = stop_timers
        self._clear_smart_add_histories = clear_smart_add_histories
        self._set_smart_add_overlap_context = set_smart_add_overlap_context
        self._set_filtered_nucleus_context = set_filtered_nucleus_context
        self._set_fov_dirty = set_fov_dirty
        self._prepare_sample_change = prepare_sample_change
        self._clear_brush_snapshots = clear_brush_snapshots
        self._clear_brush_histories = clear_brush_histories
        self._persistence_source_changed = persistence_source_changed or (lambda: None)
        self._persistence_package_source_changed = (
            persistence_package_source_changed
            or (lambda _package_root: self._persistence_source_changed())
        )
        self._keep_mask_author = keep_mask_author or (lambda _package: None)
        self._cohort_session_provider = cohort_session_provider or (lambda: None)
        self._switch_persistence = switch_persistence
        self._current_fov_index = current_fov_index
        self._suppress_identity_mutation = False
        self._suppress_cohort_mutation_depth = 0
        # Fires once the raw load of an opened image has finished, to put the
        # image's stored package on the canvas. A child of the Find section,
        # so it is destroyed with the dock; ``stop_pending_restore`` disarms
        # it when the dock closes before the next turn of the event loop.
        self._stored_field_timer = QTimer(run_section)
        self._stored_field_timer.setSingleShot(True)
        self._stored_field_timer.setInterval(0)
        self._stored_field_timer.timeout.connect(self.show_stored_field_of_opened_image)
        self._opened_raw_identity: tuple[object, ...] | None = None

    @property
    def cohort_mutation_suppressed(self) -> bool:
        """Whether lifecycle rehydration is emitting non-user UI changes."""

        return self._suppress_cohort_mutation_depth > 0

    def _on_annotation_mutated(self) -> bool:
        """Report a change as an edit, unless a load is making it; True when it may be stored.

        While an image, a package or another image of a folder is being
        loaded, the loader fills the identity fields itself (the microscope
        name it reads from the file naming convention, for one). That is not
        an edit. Reported as one, it starts the autosave timer, and less than
        a second later the autosave of the still empty image replaces the
        newest autosave of a working copy the image already has, before the
        user can restore it.

        False when the change is not to be written to the folder: a load is
        making it, or ``AnnotationMutationCoordinator.on_annotation_mutated``
        held it back from the working copy. A held-back change written to
        the folder would stamp the folder's package as newer than a working
        copy that holds later masks, and the note naming those masks would go.
        """

        if self.cohort_mutation_suppressed:
            return False
        return self._report_annotation_mutated() is not False

    @contextmanager
    def suppress_cohort_mutations(self) -> Iterator[None]:
        """Keep load-time widget population from being recorded as an edit."""

        self._suppress_cohort_mutation_depth += 1
        try:
            yield
        finally:
            self._suppress_cohort_mutation_depth -= 1

    # ------------------------------------------------------------------
    # Sample load handlers
    # ------------------------------------------------------------------

    def on_sample_loaded(self, _source_paths, _calibration) -> None:
        """Reset state and refresh all sections on raw sample load."""

        with self.suppress_cohort_mutations():
            self._on_sample_loaded(_source_paths, _calibration)
        if not self._suppress_identity_mutation:
            # Opening a folder or files loads the image from its TIFFs. A move
            # between images of an open folder restores a stored package
            # itself and reaches this raw load only when there is none.
            self._opened_raw_identity = self._raw_identity()
            self._stored_field_timer.start()

    def stop_pending_restore(self) -> None:
        """Disarm the restore of an opened image's stored package."""

        self._stored_field_timer.stop()
        self._opened_raw_identity = None

    def _raw_identity(self) -> tuple[object, ...]:
        """The image on the canvas, as the sample id and source files it was read from."""

        identity = self._state.identity
        return (identity.sample_id, tuple(identity.source_paths or ()))

    def show_stored_field_of_opened_image(self) -> None:
        """Put the stored package of the image just opened on the canvas.

        Opening a folder reads its first image from the TIFFs, with no masks.
        When the folder's record already holds a package for that image (it
        was found, drawn or measured before), the canvas has to show that
        package, as it does for every image reached by moving through the
        folder. Left raw, the image looks empty although it has masks, links
        and measurements.

        Nothing is restored when the image has no stored package, when the
        canvas holds another image than the folder's current one (a file
        opened on its own since), or when the canvas already holds a mask.
        A package that cannot be read leaves the image as loaded from its
        TIFFs.
        """

        expected = self._opened_raw_identity
        self._opened_raw_identity = None
        if self._suppress_identity_mutation or self.cohort_mutation_suppressed:
            # A load or a move to another image is under way (its worker
            # turns the event loop, which is how this slot can run inside
            # it). The opened image is being replaced, and the move shows
            # the image it arrives at from its stored package itself.
            return
        if expected is None or expected != self._raw_identity():
            return
        layers = self._state.layers
        if layers.mask_layer is not None or layers.nucleus_mask_layer is not None:
            return
        session = self._active_cohort_session()
        if session is None or self._current_fov_index is None:
            return
        index = self._current_fov_index()
        if not 0 <= index < session.field_count:
            return
        if self._run_section.is_nucleus_running() or self._run_section.is_cilium_running():
            return
        field_paths = {Path(path) for path in session.survey.fov_groups[index].paths}
        canvas_paths = {Path(path) for path in self._state.identity.source_paths or ()}
        if field_paths != canvas_paths:
            return
        if not self._switch_persistence.has_stored_package(session.sample_id_at(index)):
            return
        # A package that turns out unreadable makes the arrival load the
        # TIFFs once more, so the canvas is whole even if the restore had
        # begun taking it down.
        self._arrive_at_field(session, index)

    def _on_sample_loaded(self, _source_paths, _calibration) -> None:
        """Apply raw-load state while cohort edit notifications are suppressed."""

        self._persistence_source_changed()
        # These declarations belong to one field. A package/working-copy restore
        # rehydrates them below its own load path, while a newly visited raw
        # field must begin from the cohort authoring default rather than inherit
        # the preceding field's declarations.
        self._state.confirmed_no_cilia = False
        self._state.confirmed_no_nuclei = False
        self._state.object_cardinality = None
        # The marker definitions the open field holds are not among them: the
        # loader set them, for this image, to those its folder's records carry.
        self._state.source_lab = None
        # The sample loader cleared state.schema and state.layers.mask_layer;
        # every downstream section must re-read that fact so stale
        # subscriptions and enabled-state are dropped.
        self._mask_coordinator.reset_prediction_cache()
        self.clear_sample_edit_history()
        self.clear_sample_selection_state()
        # The pixel size in use was settled by the load itself, with the
        # sources it was compared with; a value a person typed and kept over
        # the image's own, read back from the folder's record of the image,
        # keeps what it was compared with through this refresh, as a value
        # read back from a package does.
        self._sample_load_application.refresh_after_sample_loaded(
            preserve_annotator=self.raw_load_should_preserve_annotator(),
            preserve_pixel_size_evidence=True,
        )
        self._sample_load_application.populate_channel_markers()
        self._refresh_basal_tab_availability()
        self._instance_edit_section.on_sample_loaded()
        self._closed_contour_section.on_sample_loaded()
        self._clear_cilium_trace_input()
        self._refresh_save_empty_state()
        self._get_export_section().on_sample_loaded()
        self._linking_section.on_sample_loaded()
        self._basal_body_section.on_sample_loaded()
        self._run_section.on_sample_loaded()
        self._mask_coordinator.reset_package_freshness()
        self._set_fov_dirty(False)
        self._connect_mask_content_events()
        self._refresh_annotate_target_hint()
        self._refresh_workflow_summary()

    def raw_load_should_preserve_annotator(self) -> bool:
        """Check whether to keep annotator on raw load."""
        return self._sample_load_application.has_user_supplied_annotator()

    def on_package_loaded(self, package) -> None:
        """Restore sample from exported package."""

        with self.suppress_cohort_mutations():
            self._on_package_loaded(package)

    def _on_package_loaded(self, package) -> None:
        """Apply package state while cohort edit notifications are suppressed."""

        with (
            self._get_export_section().coalesce_refreshes(),
            self._linking_section.coalesce_refreshes(),
            self._basal_body_section.coalesce_refreshes(),
        ):
            self._apply_package_loaded_state(package)

    def _apply_package_loaded_state(self, package) -> None:
        """Hydrate one package before the coalesced export-gate refresh."""

        self._persistence_package_source_changed(Path(package.root_dir))
        self._mask_coordinator.reset_prediction_cache()
        self.clear_sample_edit_history()
        self.clear_sample_selection_state()
        self._sample_load_application.refresh_after_sample_loaded(
            preserve_identity=True,
            preserve_pixel_size_evidence=True,
        )
        self._sample_load_application.apply_package_identity(
            metadata_slots={
                field_name: MetadataSlot(
                    getattr(package, field_name, None),
                    getattr(package, f"{field_name}_source", None),
                    getattr(package, f"{field_name}_source_recipe_id", None),
                )
                for field_name in (
                    "sample_id",
                    "slide_id",
                    "annotator",
                    "experiment_id",
                    "microscope",
                    "protocol",
                    "cell_line",
                    "condition",
                    "replicate",
                    "position",
                    "objective",
                    "acquisition_date",
                    "glucose_mM",
                    "insulin_nM",
                )
            }
        )
        self._sample_load_application.populate_channel_markers()
        self._refresh_basal_tab_availability()
        self._instance_edit_section.on_package_loaded()
        self._closed_contour_section.on_package_loaded()
        self._clear_cilium_trace_input()
        self._get_export_section().on_sample_loaded()
        self._refresh_save_empty_state()
        self._get_export_section().on_schema_selected()
        self._linking_section.rehydrate_from_state()
        self._basal_body_section.rehydrate_from_state()
        self._run_section.on_package_loaded()
        self._mask_coordinator.reset_package_freshness()
        if self.loaded_package_matches_active_export_path(package):
            self.mark_package_fresh_from_package(package)
        self._set_fov_dirty(False)
        self._connect_mask_content_events()
        self._refresh_annotate_target_hint()
        self._refresh_workflow_summary()
        # The links just read belong to the masks just read. Record those
        # masks as the ones the links were derived for, so the proximity
        # rule runs again only after a mask changes: opening a stored
        # package is not an edit, and the rule would replace stored
        # suggestions and delete stored "no nucleus in range" records.
        # A cilium the package holds no link record for stays unassigned
        # until the user asks for suggestions in Masks › Parent links.
        self._mask_coordinator.seed_proximity_signature_for_restored_state()
        # The masks just read are the package annotator's until someone
        # changes them, as for a restored working copy.
        self._keep_mask_author(package)

    def on_sample_failed(self, message: str) -> None:
        """Display why the image was not opened.

        The message is either a bare reason ("No images found in this folder
        or its subfolders.") or one already phrased as a failure ("Load
        failed: these files are not images CiliaSCOPE can open."), so the
        prefix says only that nothing opened.
        """
        self._set_status(f"Not opened: {message}")
        self._refresh_workflow_summary()

    # ------------------------------------------------------------------
    # Schema / run / edit handlers
    # ------------------------------------------------------------------

    def on_schema_selected(self, _schema) -> None:
        """Refresh sections when mask schema changes."""
        self._instance_edit_section.on_schema_selected()
        self._closed_contour_section.on_schema_selected()
        self._clear_cilium_trace_input()
        self._get_export_section().on_schema_selected()
        self._refresh_save_empty_state()
        self._linking_section.on_schema_selected()
        self._basal_body_section.refresh_controls()
        self._run_section.on_schema_selected()
        self._connect_mask_content_events()
        self._refresh_annotate_target_hint()
        self._on_annotation_mutated()

    def _clear_cilium_trace_input(self) -> None:
        if self._cilium_trace_section is not None:
            self._cilium_trace_section.clear_transient_input()

    def on_run_applied(self) -> None:
        """Refresh sections after inference run."""
        # Nucleus inference may have created the nucleus Labels layer and
        # overwritten its contents; linking and export need to re-read
        # the mask. Basal-body suggestions only mutate
        # state.basal_body; the relevant section's
        # refresh_controls picks that up for its own completeness label.
        self._linking_section.refresh_controls()
        self._basal_body_section.on_run_applied()
        self._instance_edit_section.on_run_applied()
        self._closed_contour_section.on_run_applied()
        self._get_export_section().on_schema_selected()
        self._refresh_save_empty_state()
        self._connect_mask_content_events()
        self._schedule_parent_link_prediction()
        self._on_annotation_mutated()

    def on_instance_edit_applied(self) -> None:
        """Refresh export/linking after edit."""
        self._linking_section.invalidate_centroid_cache()
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()
        self._get_export_section().refresh_enabled()
        # A change held back from the working copy (False) is not written
        # to the folder either; see AnnotationMutationCoordinator.
        if self._on_annotation_mutated():
            self._notify_cohort_edit()

    # ------------------------------------------------------------------
    # Export / freshness
    # ------------------------------------------------------------------

    def on_export_succeeded(self, result: FinalizeResult) -> None:
        """Apply a completed worker result without repeating transaction I/O."""

        package = result.package
        started = perf_counter()
        registration_refusal = None
        try:
            self._session.register_sample_package(package.root_dir)
        except ValueError as error:
            registration_refusal = str(error)
        self._metadata_section.refresh_generate_button_state()
        if self._train_tab is not None:
            self._train_tab.mark_packages_changed()
        self._last_finalize_phase_durations_s = MappingProxyType(
            {
                **result.phase_durations_s,
                "metadata_inventory_refresh": perf_counter() - started,
            }
        )
        # The line says what was done, and that the sample did not reach the
        # Corpus when it did not; the package's own warnings are in the
        # footer's tooltip, at most three of them.
        if registration_refusal is not None:
            line = (
                f"Saved {package.sample_id} for training, but not added to Corpus: "
                f"{registration_refusal.rstrip('.')}."
            )
        else:
            line = f"Saved {package.sample_id} for training."
        if result.warnings:
            warnings = some_names(
                (warning.rstrip(".") for warning in result.warnings), separator="; "
            )
            self._set_status(line, full_text=f"{line} {warnings}.")
        else:
            self._set_status(line)
        self._mask_coordinator.mark_export_succeeded(
            package.sample_id,
            package_dir=package.root_dir,
            package_fingerprint=result.package_fingerprint,
        )
        self._set_fov_dirty(False)
        self._refresh_workflow_summary()

    def last_finalize_phase_durations(self):
        """Return worker and UI completion timings for the latest Finalize."""

        return getattr(self, "_last_finalize_phase_durations_s", None)

    def mark_package_fresh_from_package(self, package) -> None:
        """Record export freshness."""
        from ciliascope.io.package.reader import current_package_fingerprint

        root_dir = getattr(package, "root_dir", None)
        package_fingerprint = None if root_dir is None else current_package_fingerprint(root_dir)
        self._mask_coordinator.mark_export_succeeded(
            package.sample_id,
            package_dir=root_dir,
            package_fingerprint=package_fingerprint,
        )

    def loaded_package_matches_active_export_path(self, package) -> bool:
        """Verify loaded package matches the active export path."""
        sample_id = getattr(package, "sample_id", None)
        root_dir = getattr(package, "root_dir", None)
        if not sample_id or root_dir is None:
            return False
        slide_id = getattr(package, "slide_id", None) or ""
        try:
            active_path = (
                self._get_export_section()
                .controller.target_package_dir(str(slide_id), str(sample_id))
                .resolve()
            )
            loaded_path = Path(root_dir).resolve()
        except Exception:
            return False
        return loaded_path == active_path

    # ------------------------------------------------------------------
    # Pixel size
    # ------------------------------------------------------------------

    def apply_user_supplied_pixel_size(self, _value: float) -> None:
        """Re-run downstream on pixel size change."""
        # The loader applied the suggestion directly to its spinbox and
        # to shared state before emitting; this handler only re-runs the
        # downstream refresh paths (export gate, workflow summary).
        # A change held back from the working copy (False) is not written
        # to the folder either; see AnnotationMutationCoordinator.
        if self._on_annotation_mutated():
            self._notify_cohort_edit()

    # ------------------------------------------------------------------
    # Identity mutation
    # ------------------------------------------------------------------

    def on_identity_mutated(self, _text: str) -> None:
        """Handle identity field edit for freshness."""
        if self._suppress_identity_mutation:
            return
        if self._sample_load_application.identity_fields_are_populating():
            return
        if not self._has_loaded_sample_state():
            return
        # A change held back from the working copy (False) is not written
        # to the folder either; see AnnotationMutationCoordinator.
        if self._on_annotation_mutated():
            self._notify_cohort_edit()

    def _has_loaded_sample_state(self) -> bool:
        return bool(
            self._state.image_layers
            or self._state.image_layer is not None
            or self._state.layers.mask_layer is not None
        )

    # ------------------------------------------------------------------
    # FOV switching
    # ------------------------------------------------------------------

    def switch_fov(self, fov_index: int) -> None:
        """Switch to a different FOV with full cleanup and metadata preservation."""
        if self._run_section.is_nucleus_running() or self._run_section.is_cilium_running():
            self._set_status("Wait for Find objects to finish before opening another image.")
            self._sample_load_application.update_fov_navigation_state()
            return
        if self._train_tab is not None:
            if self._train_tab.is_running():
                self._set_status("Wait for training to finish before opening another image.")
                self._sample_load_application.update_fov_navigation_state()
                return

        outcome = self._prepare_sample_change(
            "switch FOV",
            continuation=lambda: self._switch_fov_after_guard(fov_index),
            cancellation=self._sample_load_application.update_fov_navigation_state,
        )
        if outcome == "proceed":
            self._switch_fov_after_guard(fov_index)
        elif outcome == "cancel":
            self._sample_load_application.update_fov_navigation_state()
        return

    def _active_cohort_session(self):
        """The cohort session if both it and the switch policy are wired."""

        if self._switch_persistence is None:
            return None
        return self._cohort_session_provider()

    def _switch_fov_after_guard(self, fov_index: int) -> None:

        saved_annotator = self._sample_loader_export.current_annotator()
        saved_annotator_source = self._sample_load_application.current_annotator_source()
        saved_annotator_origin = self._sample_load_application.current_annotator_origin()
        saved_user_metadata = self._sample_load_application.current_user_supplied_fov_metadata()

        session = self._active_cohort_session()
        if session is not None and self._current_fov_index is not None:
            current_index = self._current_fov_index()
            current_sample_id = (
                session.sample_id_at(current_index)
                if 0 <= current_index < session.field_count
                else None
            )
            if not self._switch_persistence.before_leave(
                current_sample_id=current_sample_id
            ):
                # Keep the viewer on the field whose live state could not be
                # persisted. Loading the next field here would discard the only
                # truthful copy while the store still held the earlier package.
                self._sample_load_application.update_fov_navigation_state()
                return

        self._arrive_at_field(
            session,
            fov_index,
            saved_identity=(
                saved_annotator,
                saved_annotator_source,
                saved_annotator_origin,
                saved_user_metadata,
            ),
        )

    def _arrive_at_field(
        self,
        session,
        fov_index: int,
        *,
        saved_identity: tuple[Any, Any, Any, Any] | None = None,
    ) -> None:
        """Show an image of the open folder: its stored package, else its TIFFs.

        The annotator and the identity values the user typed describe the
        person at the keyboard and the folder, so they are carried across the
        load and put back afterwards.
        """

        if saved_identity is None:
            saved_identity = (
                self._sample_loader_export.current_annotator(),
                self._sample_load_application.current_annotator_source(),
                self._sample_load_application.current_annotator_origin(),
                self._sample_load_application.current_user_supplied_fov_metadata(),
            )
        (
            saved_annotator,
            saved_annotator_source,
            saved_annotator_origin,
            saved_user_metadata,
        ) = saved_identity

        was_suppressing_identity_mutation = self._suppress_identity_mutation
        self._suppress_identity_mutation = True
        try:
            with self.suppress_cohort_mutations():
                restored_from_package = False
                if session is not None and 0 <= fov_index < session.field_count:
                    target_sample_id = session.sample_id_at(fov_index)
                    # A working package already contains the source image and
                    # every hydrated layer. Mark the navigator first so all
                    # package-load consumers see the arriving field, then skip
                    # the redundant raw-TIFF load and its full layer teardown.
                    self._sample_load_application.activate_fov_index(fov_index)
                    restored_from_package = self._switch_persistence.after_arrive(
                        target_sample_id=target_sample_id
                    )
                if (
                    not restored_from_package
                    and not self._sample_load_application.load_fov_at_index(fov_index)
                ):
                    self._sample_load_application.update_fov_navigation_state()
                    return
                if (
                    not restored_from_package
                    and session is not None
                    and 0 <= fov_index < session.field_count
                ):
                    self._switch_persistence.after_shown_from_source(
                        target_sample_id=session.sample_id_at(fov_index)
                    )

                self._sample_load_application.apply_user_supplied_fov_metadata(
                    saved_user_metadata
                )
                self._sample_load_application.apply_annotator_identity(
                    annotator=saved_annotator,
                    annotator_source=(
                        saved_annotator_source
                        or ("user_supplied" if saved_annotator else "")
                    ),
                    annotator_origin=(
                        saved_annotator_origin
                        or ("entered" if saved_annotator else "preference")
                    ),
                )
        finally:
            self._suppress_identity_mutation = was_suppressing_identity_mutation

        self._set_fov_dirty(False)

    # ------------------------------------------------------------------
    # State clearing
    # ------------------------------------------------------------------

    def clear_sample_bound_annotation_state(self, *, clear_links: bool = True) -> None:
        """Wipe all state on sample unload."""
        self._persistence_source_changed()
        self._cancel_smart_add_run()
        self._uninstall_smart_add_callbacks()
        self._clear_smart_add_preview()
        self._state.schema = None
        self._state.identity.clear()
        self._state.channel_layer_paths = ()
        self._state.layers.clear_after_cancel()
        self._state.clear_object_annotation_state()
        self.clear_sample_selection_state()
        if clear_links:
            self._state.link.clear()
        self._state.basal_body.clear()
        self._state.prediction.clear_all()
        self._state.cilium_polylines = ()
        self._state.confirmed_no_cilia = False
        self._state.confirmed_no_nuclei = False
        self._state.object_cardinality = None
        self._state.marker_entries = ()
        self._state.source_lab = None
        self._state.stains_read_from_file_names = False
        self._state.cohort_metadata.clear()
        self._mask_coordinator.reset_package_freshness()
        self._disconnect_mask_events()
        self._clear_brush_snapshots()
        self.clear_sample_edit_history()

    def clear_sample_edit_history(self) -> None:
        """Clear all undo histories and timers."""
        self._stop_timers()
        self._workspace_history.clear()
        self._clear_edit_session_history()
        self._instance_edit_section.clear_history()
        self._linking_section.clear_history()
        self._basal_body_section.clear_history()
        self._closed_contour_section.clear_history()
        self._closed_contour_section.clear_transient_input()
        self._clear_smart_add_histories()
        self._set_smart_add_overlap_context(None)
        self._set_filtered_nucleus_context(None)
        self._smart_add_section.clear_last_add()
        self._clear_brush_histories()

    def clear_sample_selection_state(self) -> None:
        """Clear selection and UI state."""
        self._state.selection.clear_selection(clear_target=True)
        for layer in (self._state.layers.mask_layer, self._state.layers.nucleus_mask_layer):
            if layer is None:
                continue
            set_selected_label(layer, 0)
        self._target_radio.clear()
        self._tool_palette.clear_active_tool()
        self._refresh_tool_palette_enablement()
        self._smart_add_section.clear_last_add()
        self._selection_overlay.refresh()
        self._instance_edit_section.refresh_controls()
        self._refresh_palette_action_state()
        self._refresh_annotate_target_hint()
