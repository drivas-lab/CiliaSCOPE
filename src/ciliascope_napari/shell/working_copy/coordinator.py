"""Working annotation snapshot save and restore coordination."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE, get_mask_schema
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import (
    NucleusInstanceProvenance,
    ObjectCardinality,
    arc_fit_records_still_describing,
)
from ciliascope.data.labels import foreground_labels
from ciliascope.instance_edit.normalize import SplitRecord, split_multicomponent_ids_except
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope.io.source.loaders import logical_channel_layer_paths
from ciliascope.io.source.stain_corrections import stains_read_from_file_names
from ciliascope.io.workspace.persistence_identity import ActionToken, PersistenceKey
from ciliascope.io.workspace.persistence_state import (
    ActionOutcome,
    ActionResolved,
    ChangeSource,
    MarkDirty,
    PersistenceMachine,
    RecordDurable,
    RequestAction,
    RetryWrite,
    StartWrite,
    WriteFailed,
    WriteSucceeded,
    reduce_persistence,
    write_is_covered_by_a_later_save,
)
from ciliascope.io.workspace.recovery_lock import (
    DifferentHostLeaseConfirmationRequired,
    SourceEditLock,
)
from ciliascope.io.workspace.recovery_store import (
    CiliaMLWorkingCopyRefused,
    RecoveryHeads,
    RecoverySelection,
    RecoveryStore,
    allocate_recovery_store,
    find_recovery_store_identity,
)
from ciliascope.io.workspace.recovery_receipts import restore_manual_checkpoint
from ciliascope.state.mask_authorship import RecordedAnnotator
from ciliascope.state.mask_invalidation import why_stored_centerlines_were_left_out
from ciliascope.io.package.source_fingerprints import (
    RecoverySourceIdentity,
    recovery_identity_for_package,
    source_identity_for_paths,
    source_paths_match_fingerprint,
)
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.io.workspace.working_annotations import (
    WORKING_IDENTITY_FIELDS,
    FolderPackageMasks,
    WorkingAnnotationInventory,
    WorkingAnnotationSnapshot,
    WorkingIdentitySource,
    WorkingSnapshotMaskRecord,
    detach_snapshot_for_memory,
    read_working_annotation_snapshot,
    read_working_snapshot_mask_record,
    working_key_for_source,
)
from ciliascope_napari.shared.layers.schema_editing import apply_schema_editing_defaults
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    apply_review_label_layer_style,
)
from ciliascope_napari.shared.overlays.object_overlap.controller import (
    ObjectOverlapController,
)
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope_napari.shared.viewer.sample_layers import apply_contrast_and_colormap
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)
from ciliascope_napari.shared.copy.failure_text import (
    DETAILS_IN_THE_SESSION_LOG,
    names_no_plain_cause,
    plain_failure_reason,
    refusal_or_failure,
    refused_while_in_use,
    user_facing_failure,
    worker_failure_text,
)
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.shell.sample.lifecycle import RESTORE_WORKING_COPY_REASON
from ciliascope_napari.shell.refused_save_retry import RefusedSaveRetry
from ciliascope_napari.shell.working_copy.persistence_worker import (
    DetachedSnapshotWrite,
    DurableWorkingCheckpoint,
    PersistenceWorker,
    PersistenceWriteFailure,
    PersistenceWriteResult,
)
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoadApplicationPort,
    SampleLoaderExportPort,
)


_LOG = logging.getLogger("ciliascope_napari")

# What reading a working snapshot from disk raises when the snapshot itself is
# unreadable: a missing or unreadable file (OSError), YAML that does not parse,
# a manifest missing a key or holding the wrong type, and hash, schema or zarr
# metadata mismatches (ValueError). These become a "restore failed" status; any
# other exception is a defect in the reader and propagates.
_SNAPSHOT_READ_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    KeyError,
    TypeError,
    ValueError,
    yaml.YAMLError,
)

# What opening, locking or updating the source's recovery store raises when
# the store cannot be used: filesystem failures (OSError), ownership, lease
# and generation refusals (RuntimeError subclasses), and malformed lease or
# identity records (ValueError).
_RECOVERY_STORE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    ValueError,
)


class RecoveryEditOwnershipError(RuntimeError):
    """The loaded source cannot enter an editable recovery epoch."""


def _not_put_back(reason: str, error: BaseException) -> str:
    """``reason`` a restore failed for, adding that the image could not be put back either.

    A restore that fails part way puts the canvas back as it was before;
    when that fails as well, the canvas holds part of the working copy, and
    the person is told so. ``error`` goes to the session log. A restore
    failure with no plain cause of its own is only a pointer to the log, so
    the sentence names both failures once and points there once.
    """

    _LOG.error("the image could not be put back after a restore failed", exc_info=error)
    plain = plain_failure_reason(error)
    cause = f" ({plain})" if plain else ""
    if names_no_plain_cause(reason):
        return (
            f"the restore and putting the image back both failed{cause}; "
            f"{DETAILS_IN_THE_SESSION_LOG}."
        )
    return (
        f"{reason.rstrip('.')}, and the image could not be put back as it was before "
        f"the restore{cause}; {DETAILS_IN_THE_SESSION_LOG}."
    )


class WorkingCopyCoordinator:
    def __init__(
        self,
        *,
        state: Any,
        session: Any,
        viewer: Any,
        working_autosave_timer: Any,
        sample_loader_section: Any,
        sample_loader_export_port: SampleLoaderExportPort,
        sample_load_application_port: SampleLoadApplicationPort,
        viewer_layer_controller: ViewerLayerController | None = None,
        instance_edit_section: Any,
        closed_contour_section: Any,
        get_export_section: Callable[[], Any],
        linking_section: Any,
        basal_body_section: Any,
        run_section: Any,
        nucleus_object_overlay: Any,
        cilium_overlap_overlay: Any | None = None,
        nucleus_object_editor: Any,
        lifecycle: Any,
        mask_coordinator: Any,
        selection_overlay: Any,
        status: Callable[..., None],
        confirm_status: Callable[..., None],
        withdraw_confirmation: Callable[[str], None],
        prepare_sample_change: Callable[..., bool],
        exit_annotate_workflow_to_neutral: Callable[[str], None],
        connect_mask_content_events: Callable[[], None],
        disconnect_mask_content_events: Callable[[], None],
        refresh_annotate_entry_panel: Callable[[], None],
        refresh_save_empty_state: Callable[[], None],
        active_edit_session_is_running: Callable[[], bool],
        edit_session_coordinator: Callable[[], Any | None],
        working_copy_section: Callable[[], Any | None],
        set_fov_dirty: Callable[[bool], None],
        transient_input_issue: Callable[[], str | None] | None = None,
        is_shutting_down: Callable[[], bool] | None = None,
        cilium_label_style: Callable[[object], None],
        persistence_worker: PersistenceWorker | None = None,
        confirm_different_host_takeover: (
            Callable[[DifferentHostLeaseConfirmationRequired], bool] | None
        ) = None,
        set_recovery_editable: Callable[[bool, str | None], None] | None = None,
        object_cardinality_provider: Callable[[], ObjectCardinality] | None = None,
        workspace_write_block: Callable[[], str | None] | None = None,
        show_save_refusal: Callable[[str | None], None] | None = None,
    ) -> None:
        self._state = state
        self._session = session
        self._viewer = viewer
        self._viewer_layer_controller = viewer_layer_controller
        self._working_autosave_timer = working_autosave_timer
        self._sample_loader_export = sample_loader_export_port
        self._sample_load_application = sample_load_application_port
        self._sample_loader_section = sample_loader_section
        self._instance_edit_section = instance_edit_section
        self._closed_contour_section = closed_contour_section
        self._get_export_section = get_export_section
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._run_section = run_section
        self._nucleus_object_overlay = nucleus_object_overlay
        self._cilium_overlap_overlay = cilium_overlap_overlay
        self._nucleus_object_editor = nucleus_object_editor
        self._lifecycle = lifecycle
        self._mask_coordinator = mask_coordinator
        self._selection_overlay = selection_overlay
        self._status = status
        # Says a save happened without hiding the line of the action before
        # it (a run's result reaches the footer in the same second as the
        # save its new masks start).
        self._confirm_status = confirm_status
        # Takes a save's confirmation down when the next edit makes it
        # untrue. ``_shown_confirmation`` is the whole text of the last one.
        self._withdraw_confirmation = withdraw_confirmation
        self._shown_confirmation: str | None = None
        # The footer line of the last restore, kept for the line that
        # replaces it when the restore fell back to an older copy.
        self._restored_line: str | None = None
        self._prepare_sample_change = prepare_sample_change
        self._exit_annotate_workflow_to_neutral = exit_annotate_workflow_to_neutral
        self._connect_mask_content_events = connect_mask_content_events
        self._disconnect_mask_content_events = disconnect_mask_content_events
        self._refresh_annotate_entry_panel = refresh_annotate_entry_panel
        self._refresh_save_empty_state = refresh_save_empty_state
        self._active_edit_session_is_running = active_edit_session_is_running
        self._edit_session_coordinator = edit_session_coordinator
        self._working_copy_section = working_copy_section
        self._set_fov_dirty = set_fov_dirty
        self._transient_input_issue = transient_input_issue
        # True once the host application has begun shutting down. The autosave
        # is a debounced timer that can fire during Qt/Python teardown after a
        # main-window close; honouring the shutdown flag keeps it from writing a
        # snapshot in that window, where the write could be left torn.
        self._is_shutting_down = is_shutting_down or (lambda: False)
        self._cilium_label_style = cilium_label_style
        self._last_capture_summary: str | None = None
        # The changes (source epoch, generation) that only renamed the open
        # image's channels: a stain, a Role, the basal-body skip. A save
        # holding nothing else says so instead of counting the image's
        # objects, which it did not change; see _saved_only_channel_choices.
        self._channel_choice_generations: set[tuple[int, int]] = set()
        # Whether the folder refused to store the open image; see _say_saved.
        self._folder_refused_the_image: Callable[[], bool] = lambda: False
        # What the folder's package of the open image records of its masks,
        # carried by every snapshot; see set_folder_package_probe.
        self._folder_package_now: Callable[
            [], tuple[bool, FolderPackageMasks | None]
        ] = lambda: (False, None)
        self._persistence_machine = PersistenceMachine.initial()
        self._persistence_worker = persistence_worker or PersistenceWorker()
        self._persistence_worker.succeeded.connect(self._on_persistence_succeeded)
        self._persistence_worker.failed.connect(self._on_persistence_failed)
        # Shows a sentence that stays up while the working copy save is
        # refused because another program is reading the workspace folder,
        # and takes it down when called with ``None``.
        self._show_save_refusal = show_save_refusal or (lambda _reason: None)
        self._save_refusal_shown = False
        # Starts the autosave timer again after such a refusal, so the edit is
        # written once the other program lets go without waiting for the next
        # edit.
        self._autosave_retry = RefusedSaveRetry(working_autosave_timer)
        # Whether a write was started while an edit of an object was open,
        # so that the stored copy may hold the half-made edit.
        self._wrote_while_edit_open = False
        self._confirm_different_host_takeover = confirm_different_host_takeover
        self._set_recovery_editable = set_recovery_editable or (lambda _editable, _reason: None)
        self._object_cardinality_provider = object_cardinality_provider or (
            lambda: "one_per_nucleus"
        )
        # Why nothing may be written into the workspace right now (a folder
        # written by CiliaML, which is not opened), or ``None``. Edits stay
        # in memory meanwhile and are written once the block ends.
        self._workspace_write_block = workspace_write_block or (lambda: None)
        # Set when the loaded source could not enter an editable recovery epoch
        # only because the workspace was blocked, so lifting the block can
        # retry it.
        self._ownership_waits_on_workspace = False
        self._recovery_ownership_block_reason: str | None = None
        self._source_edit_lock: SourceEditLock | None = None
        self._recovery_store: RecoveryStore | None = None
        self._recovery_source_identity: RecoverySourceIdentity | None = None
        self._durable_checkpoint: DurableWorkingCheckpoint | None = None
        self._finalize_capture: Callable[[PersistenceKey, ActionToken], object] | None = None
        self._finalize_request: object | None = None
        # What the finalize capture raised when it declined to build a
        # request (the package is already current, the person cancelled
        # replacing it, a gate refused): the caller reads it as it was
        # raised, since it is the caller's own outcome, not a write failure.
        self._finalize_capture_error: Exception | None = None
        self._finalize_key: PersistenceKey | None = None
        self._finalize_token: ActionToken | None = None
        self._action_callbacks: dict[object, Callable[[bool], None]] = {}
        self._manual_save_targets: dict[ActionToken, PersistenceKey] = {}
        self._quiesce_callbacks: list[Callable[[], None]] = []
        self._last_persistence_error: str | None = None
        self._restore_fallback_path: Path | None = None
        self._discard_write_requested = False
        self._discard_write_succeeded = False
        self._discard_prior_heads = None
        self._discard_fallback_path: Path | None = None
        self._package_source_root: Path | None = None
        self._restore_thread: Any | None = None
        self._restore_key: PersistenceKey | None = None
        self._restore_store: RecoveryStore | None = None
        self._restore_live_was_dirty = False
        # The nucleus and cilium masks the open image was opened with, noted
        # beside the live snapshot a restore may roll back to. A rollback
        # puts the live layers back through the same path that opens an
        # image, which would record the live masks as the ones opened with;
        # the noted masks are recorded again after it.
        self._masks_when_opened_for_rollback: dict[str, Any] = {}
        self._restore_covering_write_key: PersistenceKey | None = None
        self._exclusive_action_token: ActionToken | None = None
        self._recovery_source_change_deferred = False
        self._pending_changed: Callable[[], None] | None = None

    def restore_working_annotation_snapshot(
        self,
        snapshot_dir_or_manifest: str | Path,
        *,
        guard: bool = True,
        allow_guard_working_save: bool = True,
    ) -> bool:
        if guard:
            outcome = self._prepare_sample_change(
                RESTORE_WORKING_COPY_REASON,
                allow_working_save=allow_guard_working_save,
                continuation=lambda: self.restore_working_annotation_snapshot(
                    snapshot_dir_or_manifest,
                    guard=False,
                    allow_guard_working_save=allow_guard_working_save,
                ),
            )
            if outcome != "proceed":
                return False
        try:
            snapshot = read_working_annotation_snapshot(snapshot_dir_or_manifest)
            self.restore_snapshot(snapshot)
        except (*_SNAPSHOT_READ_ERRORS, RuntimeError) as err:
            self._status(user_facing_failure("Restoring the saved draft", err))
            return False
        return True

    def restore_loaded_working_annotation_snapshot(
        self,
        snapshot: WorkingAnnotationSnapshot,
    ) -> bool:
        """Atomically apply an already-materialized committed snapshot."""

        if not self._fingerprint_matches_current_source(snapshot.source_fingerprint):
            self._status("No saved draft is kept for this image.")
            return False
        try:
            self._apply_restored_snapshot(snapshot)
        except (OSError, RuntimeError, TypeError, ValueError) as err:
            self._status(user_facing_failure("Restoring the saved draft", err))
            return False
        return True

    def current_snapshot_path(self) -> Path | None:
        store = getattr(self, "_recovery_store", None)
        if store is not None:
            try:
                heads = store.read_heads()
            except (OSError, RuntimeError, ValueError):
                return None
            paths = self._snapshot_paths_for_heads(store, heads)
            if not paths:
                return None
            return next(
                (path for path in paths if (path / "working.yaml").is_file()),
                paths[0],
            )
        # A working copy lives in the recovery store of its source; without
        # one open there is none to name.
        return None

    def restorable_inventory(self) -> WorkingAnnotationInventory | None:
        """What the working copy that a restore would bring back holds, or ``None``.

        Read from the counts the recovery store keeps beside each saved
        generation, so asking opens no array and writes nothing. ``None``
        when the loaded source has no working copy.
        """

        restorable = self._restorable_generation()
        return None if restorable is None else restorable[0].inventory

    def restorable_mask_record(self) -> WorkingSnapshotMaskRecord | None:
        """The mask digests and declaration of the working copy a restore would bring back.

        The counts beside a generation carry neither, so they are read from
        the generation's manifest; no array is opened and nothing is
        written. A generation never changes once written, so the record of
        one is read once. ``None`` when the loaded source has no working
        copy or its manifest cannot be read.
        """

        restorable = self._restorable_generation()
        if restorable is None:
            return None
        descriptor, manifest = restorable
        cached = getattr(self, "_mask_record_by_generation", None)
        if cached is not None and cached[0] == descriptor.generation_id:
            return cached[1]
        try:
            record = read_working_snapshot_mask_record(manifest)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            return None
        self._mask_record_by_generation = (descriptor.generation_id, record)
        return record

    def _restorable_generation(self) -> tuple[Any, Path] | None:
        """The newest saved generation whose manifest is on disk, with that manifest's path."""

        if not self.has_current_snapshot():
            return None
        store = self._recovery_store
        if store is None:
            return None
        try:
            heads = store.read_heads()
        except (OSError, RuntimeError, ValueError):
            return None
        for descriptor in (heads.manual, heads.autosave, heads.previous_autosave):
            if descriptor is None:
                continue
            manifest = store.generations_root / descriptor.generation_id / "working.yaml"
            if manifest.is_file():
                return descriptor, manifest
        return None

    def has_current_snapshot(self) -> bool:
        if self._recovery_store is None and self._state.identity.source_paths:
            try:
                self._ensure_recovery_store()
            except _RECOVERY_STORE_ERRORS:
                return False
        path = self.current_snapshot_path()
        return bool(path is not None and (path / "working.yaml").exists())

    @staticmethod
    def _snapshot_paths_for_heads(
        store: RecoveryStore,
        heads: RecoveryHeads,
    ) -> tuple[Path, ...]:
        paths: list[Path] = []
        generation_ids: set[str] = set()
        for descriptor in (heads.manual, heads.autosave, heads.previous_autosave):
            if descriptor is None or descriptor.generation_id in generation_ids:
                continue
            generation_ids.add(descriptor.generation_id)
            paths.append(store.generations_root / descriptor.generation_id)
        return tuple(paths)

    def can_save_snapshot(self) -> bool:
        return bool(
            self._recovery_ownership_block_reason is None
            and self._state.identity.sample_id
            and self._state.identity.source_paths
            and (self._state.image_layers or self._state.image_layer is not None)
        )

    def save_current_snapshot(self, *, autosave: bool = False) -> Path | None:
        if autosave and self._active_edit_session_is_running():
            return None
        transient_block = self.transient_block_reason()
        if transient_block is not None:
            if not autosave:
                self._status(transient_block)
            return None
        edit_session = self._edit_session_coordinator()
        if not autosave and edit_session is not None:
            if not edit_session.auto_save_if_active("save draft"):
                self._status("Draft not saved; finish or cancel the active edit first.")
                return None
        try:
            snapshot = self.build_snapshot()
            store = self._ensure_recovery_store()
            key = PersistenceKey(
                self._persistence_machine.source_epoch,
                self._persistence_machine.persistence.dirty_generation,
            )
            heads = store.write_autosave(snapshot, key=key)
            if heads.autosave is None:
                raise RuntimeError("autosave did not establish a verified generation")
            if not autosave:
                heads = store.pin_manual(heads.autosave.generation_id)
            descriptor = heads.autosave
            assert descriptor is not None
            path = store.generations_root / descriptor.generation_id
            durable_before = self._persistence_machine.persistence.durable_generation
        except (*_RECOVERY_STORE_ERRORS, TypeError) as err:
            # TypeError is the snapshot validator refusing a malformed field.
            if refused_while_in_use(err) is not None:
                self._note_refused_save(err, will_be_repeated=False)
            else:
                self._status(user_facing_failure("Saving the draft", err))
            return None
        transition = reduce_persistence(
            self._persistence_machine,
            RecordDurable(key),
        )
        self._persistence_machine = transition.machine
        self._durable_checkpoint = DurableWorkingCheckpoint(
            key=key,
            path=path,
            source_fingerprint=snapshot.source_fingerprint,
        )
        self._set_fov_dirty(False)
        self._clear_refused_save()
        summary = snapshot.instance_inventory().describe()
        self._last_capture_summary = summary
        self._say_saved(
            snapshot.sample_id,
            summary,
            channel_choices_only=self._saved_only_channel_choices(key, durable_before),
        )
        section = self._working_copy_section()
        if section is not None:
            section.refresh_state()
        return path

    def _say_saved(
        self, sample_id: str | None, summary: str, *, channel_choices_only: bool = False
    ) -> None:
        """Say in the footer what was just stored.

        The footer is one line of a narrow dock, and an image name can be
        wider than the line by itself, so the line gives the counts and
        the tooltip names the image; the image list above the tabs shows
        which image is open. A save holding only a change of what the
        image's channels are called (``channel_choices_only``) says that,
        not the counts of objects it left as they were.
        """

        if channel_choices_only:
            if self._folder_refused_the_image():
                self._confirm_saved(
                    "Kept the image's channel choices in the saved draft.",
                    after_action="Kept in the saved draft.",
                    full_text=f"Kept the channel choices of {sample_id} in the saved draft.",
                )
                return
            self._confirm_saved(
                "Saved the image's channel choices.",
                after_action="Saved.",
                full_text=f"Saved the channel choices of {sample_id}.",
            )
            return
        if self._folder_refused_the_image():
            # The folder does not hold the image's current state, so the
            # line says where it is kept rather than that it was saved.
            self._confirm_saved(
                f"Kept in the saved draft: {summary}.",
                after_action="Kept in the saved draft.",
                full_text=f"Kept in the saved draft of {sample_id}: {summary}.",
            )
            return
        self._confirm_saved(
            f"Saved: {summary}.",
            after_action="Saved.",
            full_text=f"Saved {sample_id}: {summary}.",
        )

    def _confirm_saved(self, message: str, *, after_action: str, full_text: str) -> None:
        """Say a save in the footer, remembering it so the next edit can take it down."""

        self._shown_confirmation = full_text
        self._confirm_status(message, after_action=after_action, full_text=full_text)

    def set_folder_refusal_probe(self, probe: Callable[[], bool]) -> None:
        """Give the coordinator the question "did the folder refuse the open image"."""

        self._folder_refused_the_image = probe

    def set_folder_package_probe(
        self, probe: Callable[[], tuple[bool, FolderPackageMasks | None]]
    ) -> None:
        """Give the coordinator what the folder's package of the open image records now.

        The probe answers as
        :meth:`ciliascope.cohort.working_store.CohortWorkingStore.folder_package_for_working_copy`
        does, ``(False, None)`` for an image not opened from a folder. Each
        snapshot records the answer, so a working copy says which package
        of the image it followed and the folder can tell later which of the
        two holds the later masks.
        """

        self._folder_package_now = probe

    def last_capture_summary(self) -> str | None:
        """Captured-instance summary of the most recent save, or None.

        Lets a visible surface disclose what the last checkpoint actually held
        (e.g. ``"1 cilium, 0 nuclei, 1 link"``) instead of a bare success.
        """

        return self._last_capture_summary

    def transient_block_reason(self) -> str | None:
        if self._exclusive_action_token is not None:
            return "Wait for the current Unfinalize operation to finish."
        if self._restore_thread is not None:
            return "Wait for the current Restore operation to finish."
        if self._recovery_ownership_block_reason is not None:
            return self._recovery_ownership_block_reason
        workspace_block = self._workspace_write_block()
        if workspace_block is not None:
            return workspace_block
        if self._transient_input_issue is None:
            return None
        return self._transient_input_issue()

    def schedule_autosave(self, *, channel_choices: bool = False) -> None:
        """Count a change of the open image as unsaved and arm the autosave.

        ``channel_choices`` says the change only renamed the image's
        channels (a stain, a Role, the basal-body skip), so a save holding
        nothing else says that rather than counting its objects.
        """

        if self._is_shutting_down():
            return
        # The footer's "Saved: <counts>." no longer describes the image.
        confirmation, self._shown_confirmation = self._shown_confirmation, None
        if confirmation is not None:
            self._withdraw_confirmation(confirmation)
        transition = reduce_persistence(self._persistence_machine, MarkDirty())
        self._persistence_machine = transition.machine
        if channel_choices:
            self._channel_choice_generations.add(
                (
                    self._persistence_machine.source_epoch,
                    self._persistence_machine.persistence.dirty_generation,
                )
            )
        self._set_fov_dirty(True)
        if not self.can_save_snapshot():
            return
        if self._active_edit_session_is_running():
            return
        if self.transient_block_reason() is not None:
            return
        self._autosave_retry.reset()
        self._working_autosave_timer.start()

    def _saved_only_channel_choices(self, key: PersistenceKey, durable_before: int) -> bool:
        """Whether a save of ``key`` held only changes of what the image's channels are called.

        The save holds every change after the one last saved,
        ``durable_before``, up to ``key``; it is one of channel choices
        when there is at least one and each was one
        (:meth:`schedule_autosave`). Changes up to ``key`` are forgotten,
        as are those of an earlier source.
        """

        changes = range(durable_before + 1, key.generation + 1)
        only = bool(changes) and all(
            (key.source_epoch, generation) in self._channel_choice_generations
            for generation in changes
        )
        self._channel_choice_generations = {
            (epoch, generation)
            for epoch, generation in self._channel_choice_generations
            if epoch == key.source_epoch and generation > key.generation
        }
        return only

    def autosave_is_pending(self) -> bool:
        """Whether an edit is waiting for the autosave timer to write it."""

        return bool(self._working_autosave_timer.isActive())

    def write_pending_autosave(self) -> bool:
        """Write the waiting autosave at once; False when it could not be written.

        Leaving an image less than the autosave delay after an edit would
        otherwise find the edit unwritten and ask about unsaved changes,
        although the autosave was about to write it. The write is the
        autosave itself, made early: it is not kept as the version the user
        saved. When it cannot be made (an edit is in progress, the working
        folder cannot be written) the timer is armed again, so the edit is
        still written if the user stays.
        """

        self._working_autosave_timer.stop()
        if self.save_current_snapshot(autosave=True) is not None:
            return True
        self._rearm_autosave_if_dirty()
        return False

    def write_pending_autosave_after_writes_under_way(
        self, callback: Callable[[bool], None]
    ) -> None:
        """Write the waiting autosave once the writes under way have ended.

        ``callback`` is given whether the image's edits are then all written.

        A background write of an earlier state of the image can be under
        way when the image is left. It is let end first, on its thread,
        while the Qt event loop runs on: when it ends, the write that
        follows it of the latest edits (:meth:`_on_persistence_succeeded`)
        runs too, and then the waiting autosave is written as
        :meth:`write_pending_autosave` writes it, if any edit is still
        unwritten. So the copies of the image reach the working copy in the
        order they were taken, and the newest holds the last edit. The wait
        ends when nothing is pending (:meth:`settle_pending_persistence`).
        With no write under way it is written at once and ``callback`` is
        called before this returns.
        """

        if not self._persistence_worker.is_running():
            callback(self.write_pending_autosave())
            return

        def settled() -> None:
            callback(not self.has_newer_edits() or self.write_pending_autosave())

        self.settle_pending_persistence(settled)

    def resume_autosave(self) -> None:
        """Write edits held back while the workspace could not be written to.

        A source loaded while the workspace was blocked was made read-only
        because its recovery store could not be opened; that is retried here
        so the sample becomes editable and saves again.
        """

        if self._ownership_waits_on_workspace and self._workspace_write_block() is None:
            self._ownership_waits_on_workspace = False
            if not self.is_pending():
                # The reason the source was read-only was the workspace, and
                # that is gone. With it still set the source would count as
                # unsaveable and its store would not be looked for now, so a
                # cause that remains in the workspace chosen (a working copy
                # of this image that cannot be read) would show only at the
                # first save.
                self._recovery_ownership_block_reason = None
                self._complete_recovery_source_change()
                if self._recovery_ownership_block_reason is None:
                    self._status("Saving resumed.")
        self._rearm_autosave_if_dirty()

    def edit_closed(self) -> None:
        """Bring the working copy up to date once an edit of an object has ended.

        The autosave timer writes nothing while an edit is open, so a change
        made just before the edit can still be unwritten when it ends. And
        a write that follows one already under way is started as soon as
        that one completes, edit open or not; such a copy holds the mask as
        the edit had it at that moment, which Cancel then takes back. In
        that case the canvas is counted as changed again, so that the copy
        is replaced by one of the canvas as the edit left it.
        """

        if self._wrote_while_edit_open:
            self._wrote_while_edit_open = False
            transition = reduce_persistence(self._persistence_machine, MarkDirty())
            self._persistence_machine = transition.machine
        self._rearm_autosave_if_dirty()

    def _rearm_autosave_if_dirty(self) -> None:
        if self._is_shutting_down():
            return
        if not self.can_save_snapshot():
            return
        if self._active_edit_session_is_running():
            return
        if self.transient_block_reason() is not None:
            return
        state = self._persistence_machine.persistence
        if state.dirty_generation > state.durable_generation:
            self._working_autosave_timer.start()

    def autosave_current_snapshot(self) -> None:
        # A debounced autosave that fires after the application has begun
        # shutting down must not write: the snapshot write would race Qt/Python
        # teardown and can leave the working copy torn. Dropping at most one
        # debounce interval of edits is the deliberate trade.
        if self._is_shutting_down():
            return
        if not self.can_save_snapshot():
            return
        if self._active_edit_session_is_running():
            return
        if self.transient_block_reason() is not None:
            return
        state = self._persistence_machine.persistence
        if state.dirty_generation == state.durable_generation:
            return
        self._request_background_persistence()

    def _request_background_persistence(self) -> None:
        state = self._persistence_machine.persistence
        if state.dirty_generation == state.durable_generation:
            dirty = reduce_persistence(self._persistence_machine, MarkDirty())
            self._persistence_machine = dirty.machine
        transition = reduce_persistence(
            self._persistence_machine,
            RetryWrite(),
        )
        self._persistence_machine = transition.machine
        self._apply_persistence_commands(transition.commands)

    def request_save(self, callback: Callable[[bool], None]) -> None:
        """Persist the named current generation and resolve *callback* later."""

        self._last_persistence_error = None
        transient_block = self.transient_block_reason()
        if transient_block is not None:
            self._last_persistence_error = transient_block
            self._status(transient_block)
            callback(False)
            return
        edit_session = self._edit_session_coordinator()
        if edit_session is not None and not edit_session.auto_save_if_active("save draft"):
            message = "Draft not saved; finish or cancel the active edit first."
            self._last_persistence_error = message
            self._status(message)
            callback(False)
            return
        self._working_autosave_timer.stop()
        state = self._persistence_machine.persistence
        if state.dirty_generation == state.durable_generation:
            dirty = reduce_persistence(self._persistence_machine, MarkDirty())
            self._persistence_machine = dirty.machine
        token = self._next_action_token("save")
        self._action_callbacks[token] = callback
        self._manual_save_targets[token] = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        self._notify_pending_changed()
        transition = reduce_persistence(
            self._persistence_machine,
            RequestAction("save"),
        )
        self._persistence_machine = transition.machine
        self._apply_persistence_commands(transition.commands)

    def request_finalize(
        self,
        capture: Callable[[PersistenceKey, ActionToken], object],
        callback: Callable[[bool, object | None], None],
    ) -> None:
        """Capture, persist, and return one exact immutable finalization graph."""

        self._last_persistence_error = None
        self._finalize_capture_error = None
        transient_block = self.transient_block_reason()
        if transient_block is not None:
            self._last_persistence_error = transient_block
            self._status(transient_block)
            callback(False, None)
            return
        edit_session = self._edit_session_coordinator()
        if edit_session is not None and not edit_session.auto_save_if_active("finalize this FOV"):
            message = "Can't finalize: finish or cancel the edit in progress first."
            self._last_persistence_error = message
            self._status(message)
            callback(False, None)
            return
        state = self._persistence_machine.persistence
        if state.dirty_generation == state.durable_generation:
            dirty = reduce_persistence(self._persistence_machine, MarkDirty())
            self._persistence_machine = dirty.machine
        state = self._persistence_machine.persistence
        key = PersistenceKey(self._persistence_machine.source_epoch, state.dirty_generation)
        token = self._next_action_token("finalize")
        self._finalize_capture = capture
        self._finalize_request = None
        self._finalize_key = key
        self._finalize_token = token

        def resolved(succeeded: bool) -> None:
            request = self._finalize_request if succeeded else None
            callback(succeeded and request is not None, request)

        self._action_callbacks[token] = resolved
        self._notify_pending_changed()
        transition = reduce_persistence(
            self._persistence_machine,
            RequestAction("finalize"),
        )
        self._persistence_machine = transition.machine
        self._apply_persistence_commands(transition.commands)

    def finalize_result_is_current(
        self,
        key: PersistenceKey,
        token: ActionToken,
    ) -> bool:
        """Return whether a worker result still identifies the active generation."""

        state = self._persistence_machine.persistence
        return bool(
            token.kind == "finalize"
            and token == self._finalize_token
            and key == self._finalize_key
            and key.source_epoch == self._persistence_machine.source_epoch
            and token.source_epoch == self._persistence_machine.source_epoch
            and key.generation == state.durable_generation
            and state.dirty_generation == key.generation
        )

    def complete_finalize(self, token: ActionToken | None) -> None:
        """Release the exact finalization action after its worker/UI completion."""

        if token is not None and token != self._finalize_token:
            return
        self._finalize_capture = None
        self._finalize_request = None
        self._finalize_key = None
        self._finalize_token = None
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()

    def current_persistence_key(self) -> PersistenceKey:
        """The source epoch and edit generation the image on the canvas is at now.

        A snapshot of the canvas taken now carries this key to the working
        copy's store, which orders the image's saved states by it.
        """

        return PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )

    def has_newer_edits(self) -> bool:
        state = self._persistence_machine.persistence
        return state.dirty_generation > state.durable_generation

    def last_persistence_error(self) -> str | None:
        return self._last_persistence_error

    def finalize_capture_error(self) -> Exception | None:
        """What the last finalize capture raised, or ``None`` when it built its request."""

        return self._finalize_capture_error

    def request_restore(self, callback: Callable[[bool], None]) -> None:
        """Restore only after the non-cancellable writer has quiesced."""

        transient_block = self.transient_block_reason()
        if transient_block is not None:
            self._status(transient_block)
            callback(False)
            return
        store = self._recovery_store
        if store is not None:
            try:
                heads = store.read_heads()
            except (OSError, RuntimeError, ValueError) as exc:
                self._status(user_facing_failure("Restoring the saved draft", exc))
                callback(False)
                return
            paths = self._snapshot_paths_for_heads(store, heads)
            if not paths:
                self._status("No saved draft is kept for this image.")
                callback(False)
                return
            snapshot_path = next(
                (path for path in paths if (path / "working.yaml").is_file()),
                paths[0],
            )
            self._restore_store = store
        else:
            snapshot_path = self.current_snapshot_path()
            self._restore_store = None
        if snapshot_path is None or not snapshot_path.exists():
            self._status("No saved draft is kept for this image.")
            callback(False)
            return
        persistence = self._persistence_machine.persistence
        self._restore_live_was_dirty = self.has_newer_edits()
        self._restore_covering_write_key = (
            persistence.inflight
            if persistence.inflight is not None
            and persistence.inflight.generation == persistence.dirty_generation
            else None
        )
        self._discard_write_requested = False
        self._restore_fallback_path = snapshot_path
        self.quiesce(lambda: self._restore_after_quiescence(callback))

    def _restore_after_quiescence(self, callback: Callable[[bool], None]) -> None:
        fallback_path = self._restore_fallback_path
        restore_store = self._restore_store
        self._restore_fallback_path = None
        self._restore_store = None
        if fallback_path is None:
            self._restore_live_was_dirty = False
            self._restore_covering_write_key = None
            self._status("No saved draft is kept for this image.")
            callback(False)
            return

        def read_snapshot() -> WorkingAnnotationSnapshot | _RecoveryStoreRestoreRead:
            if restore_store is not None:
                selection = self._select_restore_generation_for_action(restore_store)
                return _RecoveryStoreRestoreRead(
                    store=restore_store,
                    selection=selection,
                )
            return read_working_annotation_snapshot(fallback_path)

        self._restore_key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        self._restore_thread = run_in_background(
            read_snapshot,
            lambda result: self._finish_background_restore(result, callback),
            lambda message: self._fail_background_restore(message, callback),
        )
        self._notify_pending_changed()

    def _finish_background_restore(
        self,
        result: object,
        callback: Callable[[bool], None],
    ) -> None:
        restore_key = self._restore_key
        current_key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        store_result = result if isinstance(result, _RecoveryStoreRestoreRead) else None
        snapshot = store_result.selection.snapshot if store_result is not None else result
        if restore_key is None or restore_key != current_key:
            self._discard_restore_read(callback)
            return
        if not isinstance(snapshot, WorkingAnnotationSnapshot):
            _LOG.error("the checkpoint reader returned %r, not a snapshot", type(snapshot))
            self._fail_background_restore(
                "the saved draft could not be read; details are in the session log.",
                callback,
            )
            return
        if not self._fingerprint_matches_current_source(snapshot.source_fingerprint):
            self._status("No saved draft is kept for this image.")
            self._discard_restore_read(callback)
            return
        self._apply_validated_restore(
            snapshot,
            callback,
            selection=None if store_result is None else store_result.selection,
            store=None if store_result is None else store_result.store,
        )

    def _apply_validated_restore(
        self,
        snapshot: WorkingAnnotationSnapshot,
        callback: Callable[[bool], None],
        *,
        selection: RecoverySelection | None = None,
        store: RecoveryStore | None = None,
    ) -> None:
        live_rollback = self._live_rollback_snapshot()
        try:
            self._restore_snapshot_for_live_topology(snapshot, pixel_size_in_use_stays=True)
            if selection is None:
                selection = self._select_restore_generation(self._ensure_recovery_store())
        except (OSError, RuntimeError, TypeError, ValueError) as err:
            try:
                self._restore_live_rollback(
                    live_rollback,
                    remain_dirty=self._restore_live_was_dirty,
                )
            except (OSError, RuntimeError, TypeError, ValueError) as rollback_error:
                self._fail_background_restore(
                    _not_put_back(worker_failure_text(err), rollback_error),
                    callback,
                )
                return
            self._fail_background_restore(worker_failure_text(err), callback)
            return
        if selection.kind == "manual" and store is not None:
            restore_key = PersistenceKey(
                self._persistence_machine.source_epoch,
                self._persistence_machine.persistence.dirty_generation,
            )
            self._restore_thread = run_in_background(
                lambda: restore_manual_checkpoint(store),
                lambda committed: self._finish_manual_restore_authority(
                    committed,
                    selection,
                    snapshot,
                    store,
                    restore_key,
                    live_rollback,
                    callback,
                ),
                lambda message: self._rollback_failed_manual_restore(
                    restore_key,
                    live_rollback,
                    message,
                    callback,
                ),
            )
            self._notify_pending_changed()
            return
        self._record_restored_checkpoint(selection, snapshot, store)
        self._finish_applied_restore(callback)

    def _finish_manual_restore_authority(
        self,
        committed: object,
        selection: RecoverySelection,
        snapshot: WorkingAnnotationSnapshot,
        store: RecoveryStore,
        restore_key: PersistenceKey | None,
        live_rollback: WorkingAnnotationSnapshot,
        callback: Callable[[bool], None],
    ) -> None:
        self._restore_thread = None
        current_key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        if restore_key is None or restore_key != current_key:
            self._finish_rejected_restore(callback)
            return
        if not isinstance(committed, RecoverySelection) or (
            committed.descriptor != selection.descriptor
        ):
            self._rollback_failed_manual_restore(
                restore_key,
                live_rollback,
                "the copy saved with Save changed while it was being restored.",
                callback,
            )
            return
        self._record_restored_checkpoint(selection, snapshot, store)
        self._finish_applied_restore(callback)

    def _rollback_failed_manual_restore(
        self,
        restore_key: PersistenceKey | None,
        live_rollback: WorkingAnnotationSnapshot,
        message: str,
        callback: Callable[[bool], None],
    ) -> None:
        self._restore_thread = None
        current_key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        if restore_key is None or restore_key != current_key:
            self._fail_background_restore(message, callback)
            return
        try:
            self._restore_live_rollback(
                live_rollback,
                remain_dirty=self._restore_live_was_dirty,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as rollback_error:
            self._fail_background_restore(_not_put_back(message, rollback_error), callback)
            return
        self._fail_background_restore(message, callback)

    def _record_restored_checkpoint(
        self,
        selection: RecoverySelection,
        snapshot: WorkingAnnotationSnapshot,
        store: RecoveryStore | None,
    ) -> None:
        descriptor = selection.descriptor
        assert descriptor is not None
        if selection.warning is not None:
            # The store names which copy it fell back to; the line says why.
            # It replaces the restore's own line in the one-line footer, so
            # it carries that line after it (records or centerlines the
            # restore left out, a pixel size that stayed in use); the footer
            # cuts what does not fit at the end and its tooltip holds all.
            why = (
                "the latest one could not be read"
                if selection.kind == "previous_autosave"
                else "no automatic save could be read"
            )
            fallback = f"{selection.warning}; {why}."
            restored, self._restored_line = self._restored_line, None
            self._status(f"{fallback} {restored}" if restored else fallback)
        key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        self._durable_checkpoint = DurableWorkingCheckpoint(
            key=key,
            path=(
                (store or self._ensure_recovery_store()).generations_root / descriptor.generation_id
            ),
            source_fingerprint=snapshot.source_fingerprint,
            generation_id=descriptor.generation_id,
        )

    def _apply_restored_snapshot(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        rollback_must_remain_dirty: bool = True,
    ) -> None:
        live_rollback = self._live_rollback_snapshot()
        try:
            self._restore_snapshot_for_live_topology(snapshot)
        except Exception as apply_error:
            # Any failure part-way through leaves the live layers half
            # replaced, so the rollback runs whatever the error was.
            try:
                self._restore_live_rollback(
                    live_rollback,
                    remain_dirty=rollback_must_remain_dirty,
                )
            except Exception as rollback_error:
                raise RuntimeError(
                    f"{apply_error}; live rollback failed: {rollback_error}"
                ) from rollback_error
            if not isinstance(apply_error, (*_SNAPSHOT_READ_ERRORS, RuntimeError)):
                # Not a snapshot the live topology refused but a defect in the
                # restore code: keep its type so it is not reported as an
                # ordinary failed restore.
                raise
            raise RuntimeError(str(apply_error)) from apply_error

    def _live_rollback_snapshot(self) -> WorkingAnnotationSnapshot:
        """The live annotations to put back if a restore fails, with the masks opened with noted."""

        prediction = self._state.prediction
        self._masks_when_opened_for_rollback = {
            target: prediction.mask_when_opened(target) for target in ("nucleus", "cilium")
        }
        return detach_snapshot_for_memory(self.build_snapshot())

    def _restore_live_rollback(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        remain_dirty: bool,
    ) -> None:
        self._restore_snapshot_for_live_topology(
            snapshot,
            record_durable=not remain_dirty,
        )
        for target, mask in self._masks_when_opened_for_rollback.items():
            self._state.prediction.record_mask_when_opened(target, mask)
        if not remain_dirty:
            return
        self._ensure_live_state_dirty()

    def _ensure_live_state_dirty(self) -> None:
        state = self._persistence_machine.persistence
        if state.dirty_generation <= state.durable_generation:
            transition = reduce_persistence(
                self._persistence_machine,
                MarkDirty(),
            )
            self._persistence_machine = transition.machine
        self._set_fov_dirty(True)

    def _restore_dirty_state_belongs_to_current_source(self) -> bool:
        restore_key = self._restore_key
        return bool(
            self._restore_live_was_dirty
            and restore_key is not None
            and restore_key.source_epoch == self._persistence_machine.source_epoch
        )

    def _restore_snapshot_for_live_topology(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        record_durable: bool = True,
        pixel_size_in_use_stays: bool = False,
    ) -> None:
        image_layers = tuple(self._state.image_layers or ())
        live_channel_count = len(image_layers)
        snapshot_channel_count = int(np.asarray(snapshot.image).shape[0])
        same_topology = (
            live_channel_count == snapshot_channel_count
            and (self._state.layers.mask_layer is not None) == (snapshot.cilium_mask is not None)
            and (self._state.layers.nucleus_mask_layer is not None)
            == (snapshot.nucleus_mask is not None)
        )
        self.restore_snapshot(
            snapshot,
            reuse_layers=same_topology,
            pixel_size_in_use_stays=pixel_size_in_use_stays,
        )
        if not record_durable:
            return
        key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        transition = reduce_persistence(self._persistence_machine, RecordDurable(key))
        self._persistence_machine = transition.machine
        snapshot_path = self.current_snapshot_path()
        if snapshot_path is not None:
            self._durable_checkpoint = DurableWorkingCheckpoint(
                key=key,
                path=snapshot_path,
                source_fingerprint=snapshot.source_fingerprint,
            )
        self._set_fov_dirty(False)

    def _finish_applied_restore(self, callback: Callable[[bool], None]) -> None:
        self._restore_thread = None
        self._restore_key = None
        self._restore_live_was_dirty = False
        self._restore_covering_write_key = None
        callback(True)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()
        self._rearm_autosave_if_dirty()

    def _discard_restore_read(self, callback: Callable[[bool], None]) -> None:
        self._restore_thread = None
        if self._restore_dirty_state_belongs_to_current_source():
            self._ensure_live_state_dirty()
        self._restore_key = None
        self._restore_live_was_dirty = False
        self._restore_covering_write_key = None
        callback(False)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()
        self._rearm_autosave_if_dirty()

    def _finish_rejected_restore(self, callback: Callable[[bool], None]) -> None:
        self._restore_thread = None
        if self._restore_dirty_state_belongs_to_current_source():
            self._ensure_live_state_dirty()
        self._restore_key = None
        self._restore_live_was_dirty = False
        self._restore_covering_write_key = None
        callback(False)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()
        self._rearm_autosave_if_dirty()

    def _fail_background_restore(
        self,
        message: str,
        callback: Callable[[bool], None],
    ) -> None:
        self._restore_thread = None
        if self._restore_dirty_state_belongs_to_current_source():
            self._ensure_live_state_dirty()
        self._restore_key = None
        self._restore_live_was_dirty = False
        self._restore_covering_write_key = None
        self._status(f"Restoring the saved draft failed: {message}")
        callback(False)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()
        self._rearm_autosave_if_dirty()

    def discard_pending_persistence(self, callback: Callable[[bool], None]) -> None:
        """Quiesce a write and reinstate the checkpoint it replaced."""

        self._discard_write_requested = self._persistence_worker.is_running()
        self._discard_write_succeeded = False
        self._discard_prior_heads = (
            self._ensure_recovery_store().read_heads() if self._discard_write_requested else None
        )
        self._discard_fallback_path = self.current_snapshot_path()
        self.quiesce(lambda: self._finish_discard_after_quiescence(callback))

    def _finish_discard_after_quiescence(
        self,
        callback: Callable[[bool], None],
    ) -> None:
        requested = self._discard_write_requested
        write_succeeded = self._discard_write_succeeded
        prior_heads = self._discard_prior_heads
        fallback_path = self._discard_fallback_path
        self._discard_write_requested = False
        self._discard_write_succeeded = False
        self._discard_prior_heads = None
        self._discard_fallback_path = None
        if requested and write_succeeded and prior_heads is not None:
            store = self._ensure_recovery_store()
            # A source-change callback may open the next source's store before
            # this discard callback runs. The retired write cannot alter that
            # store, so its prior heads do not need to be restored there.
            if prior_heads.source_fingerprint != store.identity.source_fingerprint:
                callback(True)
                return
            try:
                restored = store.replace_heads(
                    lambda current: replace(
                        prior_heads,
                        revision=current.revision + 1,
                    )
                )
                if (
                    restored.autosave != prior_heads.autosave
                    or restored.previous_autosave != prior_heads.previous_autosave
                    or restored.manual != prior_heads.manual
                    or restored.authority_transaction_id != prior_heads.authority_transaction_id
                    or restored.authority_transaction_kind != prior_heads.authority_transaction_kind
                ):
                    raise RuntimeError("discard did not restore prior recovery heads")
            except (OSError, RuntimeError, ValueError) as exc:
                self._status(user_facing_failure("Discarding the unfinished draft save", exc))
                callback(False)
                return
            callback(True)
            return
        if not requested or fallback_path is None or not write_succeeded:
            callback(True)
            return

        def rollback() -> None:
            if fallback_path.exists():
                shutil.rmtree(fallback_path)

        self._restore_key = PersistenceKey(
            self._persistence_machine.source_epoch,
            self._persistence_machine.persistence.dirty_generation,
        )
        self._restore_thread = run_in_background(
            rollback,
            lambda _result: self._finish_discard_rollback(callback),
            lambda message: self._fail_discard_rollback(message, callback),
        )
        self._notify_pending_changed()

    def _finish_discard_rollback(self, callback: Callable[[bool], None]) -> None:
        self._restore_thread = None
        self._restore_key = None
        callback(True)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()

    def _fail_discard_rollback(
        self,
        message: str,
        callback: Callable[[bool], None],
    ) -> None:
        self._restore_thread = None
        self._restore_key = None
        self._status(f"Discarding the unfinished draft save failed: {message}")
        callback(False)
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()

    def quiesce(self, callback: Callable[[], None]) -> None:
        """Invalidate queued generations and resolve after the live writer exits."""

        self._working_autosave_timer.stop()
        transition = reduce_persistence(self._persistence_machine, ChangeSource())
        self._persistence_machine = transition.machine
        self._last_persistence_error = None
        self._apply_persistence_commands(transition.commands)
        if not self.is_pending():
            callback()
            return
        self._quiesce_callbacks.append(callback)

    def settle_pending_persistence(self, callback: Callable[[], None]) -> None:
        """Stop the autosave timer and resolve after queued writes finish.

        Unlike :meth:`quiesce`, this does not change the source epoch. It is
        used before replacing the current working-copy directory in place,
        where an already-running writer must finish but the active sample has
        not changed.
        """

        self._working_autosave_timer.stop()
        if not self.is_pending():
            callback()
            return
        self._quiesce_callbacks.append(callback)

    def is_pending(self) -> bool:
        return bool(
            self._persistence_worker.is_running()
            or self._restore_thread is not None
            or self._action_callbacks
            or self._finalize_token is not None
            or self._exclusive_action_token is not None
        )

    def begin_exclusive_action(self, kind: str) -> ActionToken:
        """Exclude persistence actions while one external authority change runs."""

        if self.is_pending():
            raise RuntimeError("another saved-draft action is already pending")
        token = self._next_action_token(kind)
        self._exclusive_action_token = token
        self._notify_pending_changed()
        return token

    def exclusive_action_is_current(
        self,
        token: ActionToken | None,
        store: RecoveryStore | None,
    ) -> bool:
        return bool(
            token is not None
            and token == self._exclusive_action_token
            and token.source_epoch == self._persistence_machine.source_epoch
            and store is not None
            and store is self._recovery_store
        )

    def complete_exclusive_action(self, token: ActionToken | None) -> None:
        if token is None or token != self._exclusive_action_token:
            return
        self._exclusive_action_token = None
        if self._recovery_source_change_deferred:
            self._recovery_source_change_deferred = False
            self._complete_recovery_source_change()
        self._notify_pending_changed()
        self._finish_quiescence_if_idle()
        self._rearm_autosave_if_dirty()

    def set_pending_changed_callback(self, callback: Callable[[], None]) -> None:
        self._pending_changed = callback

    def _notify_pending_changed(self) -> None:
        if self._pending_changed is None:
            return
        try:
            self._pending_changed()
        except RuntimeError:
            self._pending_changed = None

    def _next_action_token(self, kind: str) -> ActionToken:
        return ActionToken(
            source_epoch=self._persistence_machine.source_epoch,
            sequence=self._persistence_machine.next_action_sequence,
            kind=kind,
        )

    def _apply_persistence_commands(self, commands: tuple[object, ...]) -> None:
        for command in commands:
            if isinstance(command, StartWrite):
                self._start_persistence_write(command.key)
            elif isinstance(command, ActionResolved):
                callback = self._action_callbacks.pop(command.token, None)
                self._manual_save_targets.pop(command.token, None)
                if callback is not None:
                    callback(command.outcome is ActionOutcome.SUCCEEDED)

    def _finish_quiescence_if_idle(self) -> None:
        while self._quiesce_callbacks and not self.is_pending():
            callback = self._quiesce_callbacks.pop(0)
            callback()

    def _start_persistence_write(self, key: PersistenceKey) -> None:
        if (
            key.source_epoch != self._persistence_machine.source_epoch
            or self._persistence_machine.persistence.inflight != key
        ):
            return
        try:
            if self._finalize_capture is not None and key == self._finalize_key:
                assert self._finalize_token is not None
                try:
                    self._finalize_request = self._finalize_capture(
                        key,
                        self._finalize_token,
                    )
                except Exception as exc:
                    # The capture declined before anything was written: no
                    # working copy save was attempted, so none is reported
                    # as failed; the finalize caller says what happened and
                    # logs what it does not count as an expected outcome.
                    self._finalize_capture_error = exc
                    reason = plain_failure_reason(exc)
                    self._on_persistence_failed(
                        PersistenceWriteFailure(
                            key,
                            f"{reason}." if reason else "details are in the session log.",
                        ),
                        announce=False,
                    )
                    return
                snapshot = getattr(self._finalize_request, "snapshot", None)
                if not isinstance(snapshot, WorkingAnnotationSnapshot):
                    raise TypeError("finalize capture did not return a working snapshot")
            else:
                if self._active_edit_session_is_running():
                    self._wrote_while_edit_open = True
                snapshot = detach_snapshot_for_memory(self.build_snapshot())
            self._ensure_recovery_store()
            request = DetachedSnapshotWrite(
                key=key,
                workspace_root=Path(self._session.workspace_root),
                snapshot=snapshot,
            )
            self._persistence_worker.enqueue(request)
            self._notify_pending_changed()
        except Exception as exc:
            self._on_persistence_failed(PersistenceWriteFailure(key, worker_failure_text(exc)))

    def _on_persistence_succeeded(self, result: object) -> None:
        if not isinstance(result, PersistenceWriteResult):
            return
        if result.key == self._restore_covering_write_key:
            self._restore_live_was_dirty = False
        manual_requested = any(
            target == result.key for target in self._manual_save_targets.values()
        )
        if manual_requested:
            try:
                self._ensure_recovery_store().pin_manual(result.generation_id)
            except _RECOVERY_STORE_ERRORS as exc:
                self._on_persistence_failed(
                    PersistenceWriteFailure(result.key, worker_failure_text(exc)),
                    stands_after_a_later_save=True,
                )
                return
        if self._discard_write_requested:
            self._discard_write_succeeded = True
        durable_before = self._persistence_machine.persistence.durable_generation
        transition = reduce_persistence(
            self._persistence_machine,
            WriteSucceeded(result.key),
        )
        if transition.machine == self._persistence_machine:
            self._notify_pending_changed()
            self._finish_quiescence_if_idle()
            return
        self._persistence_machine = transition.machine
        self._last_persistence_error = None
        if result.key.generation >= durable_before:
            # A write that lands after a write made at once of later edits
            # holds an earlier state; the checkpoint of the later one stays.
            self._durable_checkpoint = DurableWorkingCheckpoint(
                key=result.key,
                path=result.path,
                source_fingerprint=result.source_fingerprint,
                generation_id=result.generation_id,
            )
            self._last_capture_summary = result.summary
        if (
            self._persistence_machine.persistence.durable_generation
            == self._persistence_machine.persistence.dirty_generation
        ):
            self._set_fov_dirty(False)
        if not self._is_shutting_down():
            try:
                self._clear_refused_save()
                channel_choices_only = self._saved_only_channel_choices(
                    result.key, durable_before
                )
                # A save that lands after a later edit holds counts the image
                # no longer has; the save of that edit confirms instead, as a
                # write made at once of later edits already has.
                persistence = self._persistence_machine.persistence
                if (
                    persistence.durable_generation == persistence.dirty_generation
                    and result.key.generation >= durable_before
                ):
                    self._say_saved(
                        result.sample_id,
                        result.summary,
                        channel_choices_only=channel_choices_only,
                    )
                section = self._working_copy_section()
                if section is not None:
                    section.refresh_state()
            except RuntimeError:
                # The worker can complete after Qt has deleted the dock's
                # status timer during application teardown. Persistence
                # already completed; do not call back into dead Qt state.
                pass
        self._notify_pending_changed()
        self._apply_persistence_commands(transition.commands)
        self._finish_quiescence_if_idle()

    def _on_persistence_failed(
        self,
        failure: object,
        *,
        announce: bool = True,
        stands_after_a_later_save: bool = False,
    ) -> None:
        """Record a write that did not happen; ``announce`` False keeps it out of the footer.

        A background write can fail, or be refused by the store as holding
        an earlier state, after a write made at once while it was under way
        saved the same or later edits (the save made on leaving an image,
        say). Every edit it held is then saved, so nothing is said, nothing
        is repeated, and no Save waiting on it is told it failed; the cause
        goes to the session log. ``stands_after_a_later_save`` is for a
        failure that stands all the same (a Save whose copy could not be
        kept as the saved draft).
        """

        if not isinstance(failure, PersistenceWriteFailure):
            return
        edits_saved_later = not stands_after_a_later_save and (
            write_is_covered_by_a_later_save(self._persistence_machine, failure.key)
        )
        transition = reduce_persistence(
            self._persistence_machine,
            WriteFailed(failure.key, stands_after_a_later_save=stands_after_a_later_save),
        )
        if transition.machine == self._persistence_machine:
            self._notify_pending_changed()
            self._finish_quiescence_if_idle()
            return
        self._persistence_machine = transition.machine
        if edits_saved_later:
            _LOG.info(
                "A working-copy write of %s did not land (%s); a later save holds its edits.",
                failure.key,
                failure.message,
            )
            self._notify_pending_changed()
            self._apply_persistence_commands(transition.commands)
            self._finish_quiescence_if_idle()
            return
        self._last_persistence_error = failure.message
        if announce and not self._is_shutting_down():
            try:
                if failure.refused is not None:
                    self._note_refused_save(
                        failure.refused,
                        will_be_repeated=self._autosave_retry.schedule(),
                    )
                else:
                    self._status(f"Saving the draft failed: {failure.message}")
            except RuntimeError:
                pass
        self._notify_pending_changed()
        self._apply_persistence_commands(transition.commands)
        self._finish_quiescence_if_idle()

    def _note_refused_save(self, error: BaseException, *, will_be_repeated: bool) -> None:
        """Tell the person the working copy save was refused, in the footer and in a notice that stays.

        ``will_be_repeated`` says whether the autosave timer was started
        again for it. When no repeat is left the sentence asks the person to
        try again: the next edit, Save, or the question asked on leaving the
        image writes it.
        """

        sentence = user_facing_failure(
            "Saving the draft", error, will_be_repeated=will_be_repeated
        )
        self._status(sentence)
        self._show_save_refusal(sentence)
        self._save_refusal_shown = True

    def stop_refused_save_repeats(self) -> None:
        """Make no further repeat of a refused save; the dock is closing."""

        self._autosave_retry.cancel()

    def _clear_refused_save(self) -> None:
        """Take the notice down and make the repeats available again once a save lands."""

        self._autosave_retry.reset()
        if self._save_refusal_shown:
            self._save_refusal_shown = False
            self._show_save_refusal(None)

    def restore_current_snapshot(self) -> bool:
        persistence_worker = getattr(self, "_persistence_worker", None)
        if persistence_worker is not None and persistence_worker.is_running():
            self.request_restore(lambda _succeeded: None)
            return False
        return self._restore_current_snapshot_from_disk()

    def _restore_current_snapshot_from_disk(self) -> bool:
        state = getattr(self, "_state", None)
        identity = None if state is None else getattr(state, "identity", None)
        can_resolve_source = bool(
            getattr(self, "_recovery_ownership_block_reason", None) is None
            and identity is not None
            and identity.source_paths
        )
        if getattr(self, "_recovery_store", None) is None and can_resolve_source:
            try:
                self._ensure_recovery_store()
            except _RECOVERY_STORE_ERRORS as err:
                self._status(user_facing_failure("Restoring the saved draft", err))
                return False
        snapshot_path = self.current_snapshot_path()
        if snapshot_path is None or not snapshot_path.exists():
            self._status("No saved draft is kept for this image.")
            return False
        try:
            snapshot = read_working_annotation_snapshot(snapshot_path)
        except _SNAPSHOT_READ_ERRORS as err:
            self._status(user_facing_failure("Restoring the saved draft", err))
            return False
        if not self._fingerprint_matches_current_source(snapshot.source_fingerprint):
            self._status("No saved draft is kept for this image.")
            return False
        return self.restore_working_annotation_snapshot(
            snapshot_path,
            guard=False,
            allow_guard_working_save=False,
        )

    def durable_checkpoint(self) -> DurableWorkingCheckpoint | None:
        """Return the lightweight descriptor for the last completed write."""

        return self._durable_checkpoint

    def on_source_changed(self, *, package_root: Path | None = None) -> None:
        """Invalidate pending generations when the loaded source changes."""

        self._recovery_source_identity = None
        self._package_source_root = (
            None if package_root is None else Path(package_root).resolve(strict=True)
        )
        self._working_autosave_timer.stop()
        # A refused save and its repeats belong to the image being left.
        self._clear_refused_save()
        # So does the last save's confirmation: it stays true of that image,
        # and an edit of the next one is not a reason to take it down.
        self._shown_confirmation = None
        transition = reduce_persistence(
            self._persistence_machine,
            ChangeSource(),
        )
        self._persistence_machine = transition.machine
        self._apply_persistence_commands(transition.commands)
        self._durable_checkpoint = None
        self.complete_finalize(self._finalize_token)
        self._recovery_ownership_block_reason = None
        if self._exclusive_action_token is not None:
            self._recovery_source_change_deferred = True
            return
        if self._persistence_worker.is_running() or self._restore_thread is not None:
            self._quiesce_callbacks.append(self._complete_recovery_source_change)
            return
        self._complete_recovery_source_change()

    def _complete_recovery_source_change(self) -> None:
        try:
            self._reset_recovery_store_for_source()
        except Exception as exc:
            # Whatever the failure, the source must end up read-only: editing
            # without a held recovery store would lose work. Expected store
            # refusals become the status text; anything else is a defect and
            # is also logged with its traceback so it is not mistaken for an
            # ordinary lock refusal. A working copy CiliaML wrote is reported
            # by its short cause and then its whole sentence: the footer and
            # the save headline have room for the first, and their tooltips
            # and the save section's status line carry both.
            if not isinstance(exc, _RECOVERY_STORE_ERRORS):
                _LOG.exception("recovery store reset failed unexpectedly")
            if isinstance(exc, (CiliaMLWorkingCopyRefused, RecoveryEditOwnershipError)):
                # Both carry a sentence written for the person at the image.
                sentence = refusal_or_failure(
                    "Opening the saved draft",
                    exc,
                    authored=(CiliaMLWorkingCopyRefused, RecoveryEditOwnershipError),
                )
                reason = (
                    f"{exc.headline}. {sentence}"
                    if isinstance(exc, CiliaMLWorkingCopyRefused)
                    else sentence
                )
            else:
                # Said in the same form as the refusals above, with the plain
                # cause where there is one (a file the system refused, say);
                # the error itself is in the session log with its traceback.
                if isinstance(exc, _RECOVERY_STORE_ERRORS):
                    _LOG.warning("opening the checkpoint failed", exc_info=exc)
                plain = plain_failure_reason(exc)
                refused = refused_while_in_use(exc)
                if refused is not None:
                    # Opening the store ends in a rename, refused at every
                    # attempt; the refused step moved nothing, and opening
                    # the image again tries once more.
                    cause = (
                        "another program is reading the workspace folder (a sync or "
                        "backup program, for example)"
                        if refused.in_use_known
                        else "Windows denied access to the workspace folder (another "
                        "program with a file in it open is the likely cause)"
                    )
                    reason = (
                        f"This image's saved draft could not be opened because {cause}, "
                        "so nothing was changed and the image stays read-only until it is "
                        "opened again."
                    )
                elif plain is None:
                    reason = (
                        "This image's saved draft could not be opened, so it is open "
                        "read-only; the details are in the session log."
                    )
                else:
                    reason = (
                        f"This image's saved draft could not be opened ({plain}), so it "
                        "is open read-only."
                    )
            self._ownership_waits_on_workspace = self._workspace_write_block() is not None
            self._recovery_ownership_block_reason = reason
            self._set_recovery_editable(False, reason)
            self._status(reason)
        else:
            self._ownership_waits_on_workspace = False
            self._recovery_ownership_block_reason = None
            self._set_recovery_editable(True, None)

    def recovery_ownership_block_reason(self) -> str | None:
        """Return why the loaded source is read-only, when ownership was refused."""

        return self._recovery_ownership_block_reason

    def recovery_store(self) -> RecoveryStore | None:
        """Return the source-epoch recovery store while its edit lock is held."""

        return self._recovery_store

    def release_recovery_store(self) -> None:
        """Release recovery ownership after all source continuations quiesce."""

        if self.is_pending():
            raise RuntimeError("cannot release recovery ownership while work is pending")
        self._release_recovery_store()

    def _ensure_recovery_store(self) -> RecoveryStore:
        if self._recovery_store is None:
            self._open_recovery_store_for_source()
        assert self._recovery_store is not None
        return self._recovery_store

    def _reset_recovery_store_for_source(self) -> None:
        self._release_recovery_store()
        if self.can_save_snapshot():
            self._open_recovery_store_for_source()

    def _open_recovery_store_for_source(self) -> None:
        # Opening a store allocates its directory and takes its edit lock inside
        # the workspace, which a workspace folder that is refused must not
        # receive.
        workspace_block = self._workspace_write_block()
        if workspace_block is not None:
            raise RecoveryEditOwnershipError(workspace_block)
        cached_identity = self._recovery_source_identity
        state_fingerprint = self._state.identity.source_fingerprint
        if cached_identity is None and state_fingerprint is None:
            cached_identity = self._identity_for_source_epoch()
        expected = (
            cached_identity.source_fingerprint
            if cached_identity is not None
            else str(state_fingerprint)
        )
        located = find_recovery_store_identity(self._session.workspace_root, expected)
        if located is not None:
            store_root, identity = located
            self._recovery_source_identity = identity
        else:
            identity = cached_identity
            if identity is None:
                try:
                    identity = self._identity_for_source_epoch()
                except (OSError, ValueError):
                    identity = None
            if identity is None:
                if self._package_source_root is None:
                    raise RecoveryEditOwnershipError(
                        "This image's files and its saved draft cannot be found, so "
                        "it is open read-only."
                    ) from None
                identity = recovery_identity_for_package(
                    self._package_source_root,
                    source_fingerprint=expected,
                )
            if identity.source_fingerprint != expected:
                if self._package_source_root is None:
                    raise ValueError(
                        "loaded source identity does not match its recovery fingerprint"
                    )
                identity = recovery_identity_for_package(
                    self._package_source_root,
                    source_fingerprint=expected,
                )
            self._recovery_source_identity = identity
            store_root = allocate_recovery_store(self._session.workspace_root, identity)
        acquired = SourceEditLock.try_acquire(store_root, identity)
        if isinstance(acquired, DifferentHostLeaseConfirmationRequired):
            try:
                confirmed = bool(
                    self._confirm_different_host_takeover is not None
                    and self._confirm_different_host_takeover(acquired)
                )
            except Exception:
                acquired.cancel()
                raise
            if not confirmed:
                acquired.cancel()
                raise RecoveryEditOwnershipError(
                    "This image's saved draft was last edited on another computer and "
                    "taking it over here was not confirmed, so it is open read-only."
                )
            acquired = acquired.confirm_takeover()
        if not isinstance(acquired, SourceEditLock):
            # The lock's own reason names the other holder for the log; the
            # person reads what it means for this window.
            _LOG.info(
                "checkpoint lock refused: %s", getattr(acquired, "reason", "no reason given")
            )
            raise RecoveryEditOwnershipError(
                "This image is open for editing in another CiliaSCOPE window, so it is open "
                "read-only here; close it there to edit it here."
            )
        self._source_edit_lock = acquired
        self._recovery_store = RecoveryStore(store_root, identity, acquired)
        try:
            from ciliascope.finalization.recovery_transactions import (
                reconcile_finalization_store,
            )

            reconciliations = reconcile_finalization_store(
                Path(self._session.workspace_root),
                self._recovery_store,
            )
            blocked = next(
                (result for result in reconciliations if result.blocked_reason is not None),
                None,
            )
            if blocked is not None:
                _LOG.warning("unfinished finalize or unfinalize: %s", blocked.blocked_reason)
                why = (
                    blocked.person_reason
                    or "an earlier step on its saved draft did not finish"
                )
                raise RecoveryEditOwnershipError(
                    f"This image's saved draft opens read-only because {why}; the "
                    "details are in the session log."
                )
        except Exception:
            self._release_recovery_store()
            raise
        self._persistence_worker.bind_store(self._recovery_store)
        self._recovery_ownership_block_reason = None
        self._set_recovery_editable(True, None)

    def _release_recovery_store(self) -> None:
        store = self._recovery_store
        source_lock = self._source_edit_lock
        self._recovery_store = None
        self._source_edit_lock = None
        self._persistence_worker.bind_store(None)
        if store is not None and store.source_lock is not source_lock:
            raise RuntimeError("recovery store and source lock ownership diverged")
        if source_lock is not None:
            source_lock.release()

    def build_snapshot(self) -> WorkingAnnotationSnapshot:
        if not self._state.identity.sample_id:
            raise ValueError("current sample has no sample_id")
        # The working copy, the folder's package and the finalized package
        # are all written from this snapshot, and a package holding a record
        # of an object its masks lack is refused. Some routes ask for the
        # write before they report the mask change that drops such a record
        # (an applied prediction writes the folder from the run's own
        # signal, a fill reaches the paint handler before the layer holds
        # it), so the records are compared with the masks here as well.
        self._mask_coordinator.hold_records_to_masks()
        # A nucleus drawn since the no-nuclei statement withdraws it. The Save
        # tab withdraws it too when it next refreshes, but an autosave can be
        # built before that, and the writer refuses the statement beside a
        # nucleus.
        self._state.withdraw_no_nuclei_statement_beside_a_nucleus()
        source_paths = self.current_source_paths()
        if self._recovery_store is not None:
            source_paths = {
                role: Path(file_identity.resolved_path)
                for role, file_identity in self._recovery_store.identity.files.items()
            }
        source_fingerprint = self.current_source_fingerprint()
        pixel_size_payload = self._state.pixel_size.serialize_for_save()
        link_payload = self._state.link.serialize_for_save()
        recorded_annotator = self.recorded_annotator()
        try:
            folder_package_recorded, folder_package_masks = self._folder_package_now()
        except (OSError, ValueError):
            # Unread, the package is not recorded, and the folder later
            # says the working copy may hold the later masks.
            folder_package_recorded, folder_package_masks = False, None
        cilium_mask = (
            None
            if self._state.layers.mask_layer is None
            else np.asarray(self._state.layers.mask_layer.data)
        )
        length_bounds, objects_edited = self._state.prediction.cilium_length_bounds_for_save(
            cilium_mask
        )
        return WorkingAnnotationSnapshot(
            sample_id=str(self._state.identity.sample_id),
            slide_id=self._sample_loader_export.current_slide_id() or None,
            experiment_id=self._sample_loader_export.current_experiment_id(),
            mask_schema_id=(None if self._state.schema is None else self._state.schema.schema_id),
            working_key=working_key_for_source(source_fingerprint),
            source_fingerprint=source_fingerprint,
            saved_at=datetime.now(UTC),
            image=self.current_image_array(),
            cilium_mask=cilium_mask,
            cilium_length_bounds=length_bounds,
            cilium_length_bounds_objects_edited_by_hand=objects_edited,
            nucleus_mask=(
                None
                if self._state.layers.nucleus_mask_layer is None
                else np.asarray(self._state.layers.nucleus_mask_layer.data)
            ),
            predicted_cilium_mask=self._state.prediction.predicted_cilium_mask,
            predicted_nucleus_mask=self._state.prediction.predicted_nucleus_mask,
            filtered_nucleus_prediction_mask=(
                self._state.prediction.filtered_nucleus_prediction_mask
            ),
            imported_cilium_masks=(
                {}
                if self._state.prediction.cilium_imported_from_prediction_mask is None
                else {
                    "from_prediction": np.asarray(
                        self._state.prediction.cilium_imported_from_prediction_mask
                    )
                }
            ),
            cilium_imported_from_prediction_source=(
                None
                if self._state.prediction.cilium_imported_from_prediction_source is None
                else self._state.prediction.cilium_imported_from_prediction_source.to_dict()
            ),
            cilium_imported_from_prediction_source_key_present=(
                self._state.prediction.cilium_imported_from_prediction_mask is not None
                and bool(np.any(self._state.prediction.cilium_imported_from_prediction_mask != 0))
            ),
            cilium_imported_from_prediction_preserves_on_rerun=(
                self._state.prediction.cilium_imported_from_prediction_preserves_on_rerun
            ),
            imported_nucleus_masks=(
                {}
                if self._state.prediction.nucleus_imported_from_prediction_mask is None
                else {
                    "from_prediction": np.asarray(
                        self._state.prediction.nucleus_imported_from_prediction_mask
                    )
                }
            ),
            nucleus_imported_from_prediction_source=(
                None
                if self._state.prediction.nucleus_imported_from_prediction_source is None
                else self._state.prediction.nucleus_imported_from_prediction_source.to_dict()
            ),
            nucleus_imported_from_prediction_source_key_present=(
                self._state.prediction.nucleus_imported_from_prediction_mask is not None
                and bool(np.any(self._state.prediction.nucleus_imported_from_prediction_mask != 0))
            ),
            nucleus_objects=tuple(
                self._state.nucleus_objects[nucleus_id]
                for nucleus_id in sorted(self._state.nucleus_objects)
            ),
            nucleus_object_masks={
                int(nucleus_id): mask
                for nucleus_id, mask in self._state.nucleus_object_masks.items()
            },
            cilium_objects=tuple(
                self._state.cilium_objects[cilium_id]
                for cilium_id in sorted(self._state.cilium_objects)
            ),
            cilium_object_masks={
                int(cilium_id): mask for cilium_id, mask in self._state.cilium_object_masks.items()
            },
            parent_links=link_payload["parent_links"],
            basal_body_annotations=self._state.basal_body.serialize_for_save(),
            cilium_polylines=tuple(self._state.cilium_polylines),
            prediction_source_model_ids=dict(self._state.prediction.prediction_source_model_ids),
            prediction_source_model_identities=dict(
                self._state.prediction.prediction_source_model_identities
            ),
            prediction_settings_by_type=dict(self._state.prediction.prediction_settings_by_type),
            source_paths={key: str(path) for key, path in source_paths.items()},
            overlay_derived=bool(self._state.overlay_derived),
            overlay_source_planes=(
                None
                if not self._state.overlay_derived
                or self._state.overlay_source_plane_indices is None
                else tuple(self._state.overlay_source_plane_indices)
            ),
            overlay_source_plane_count=(
                self._state.overlay_source_plane_count
                if self._state.overlay_derived
                else None
            ),
            source_plane_count=self._state.overlay_source_plane_count,
            channel_marker_ids={
                str(index): str(marker_id)
                for index, marker_id in enumerate(self._state.channel_marker_ids)
                if marker_id is not None
            },
            channel_marker_sources=self.current_channel_marker_sources(),
            channel_source_plane_indices={
                str(index): source_plane
                for index, source_plane in self._state.channel_source_plane_indices().items()
            },
            deferred_contested_indices=tuple(
                self._sample_loader_export.acknowledged_unidentified_channel_indices()
            ),
            pixel_size_um=pixel_size_payload["pixel_size_um"],
            pixel_size_source=pixel_size_payload["pixel_size_um_source"],
            pixel_size_cross_checked_sources=pixel_size_payload["cross_checked_sources"],
            pixel_size_cross_check_drift_um_per_px=(
                pixel_size_payload["drift_warning_absolute_um_per_px"]
            ),
            pixel_size_cross_checked_stated_um_per_px=(
                pixel_size_payload.get("cross_checked_stated_um_per_px") or {}
            ),
            pixel_size_stated_by_channel=pixel_size_payload.get("stated_by_channel") or {},
            # A nucleus edited since its circle was fitted is stored without
            # the fit, which no longer describes it.
            nucleus_instance_provenance=_arc_fit_records_on_canvas(self._state),
            cilium_filter_state=self.current_cilium_filter_state(),
            nucleus_filter_state=self.current_nucleus_filter_state(),
            cohort_metadata=self.current_cohort_metadata(),
            cohort_metadata_sources=self.current_cohort_metadata_sources(),
            annotator=recorded_annotator.name,
            identity_sources=self._identity_sources_for_save(recorded_annotator),
            dirty_revision=self._mask_coordinator.current_export_revision,
            confirmed_no_cilia=self._state.confirmed_no_cilia,
            confirmed_no_nuclei=self._state.confirmed_no_nuclei,
            spec_overrides=self._state.spec_overrides,
            object_cardinality=self._object_cardinality_provider(),
            marker_entries=self._state.marker_entries,
            source_lab=self._state.source_lab,
            folder_package_recorded=folder_package_recorded,
            folder_package_masks=folder_package_masks,
        )

    def _canvas_masks(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The cilium and nucleus label masks on the canvas, as a save reads them."""

        return tuple(
            None if layer is None else np.asarray(layer.data)
            for layer in (self._state.layers.mask_layer, self._state.layers.nucleus_mask_layer)
        )

    def _mask_author_image_key(self) -> str | None:
        """The image a mask author is kept for: its source fingerprint.

        ``None`` when the image on the canvas has no source files to be
        identified by (a package opened on its own); no author is kept for
        it then, and the person at the dock is recorded.
        """

        try:
            return self.current_source_fingerprint()
        except ValueError:
            return None

    def keep_package_mask_author(self, package: Any) -> None:
        """Note that the masks on the canvas were read from ``package``.

        They are its recorded annotator's until someone changes them, as the
        masks of a restored working copy are: a save of them unchanged keeps
        that name and the origin the package recorded for it. A package
        that names no annotator leaves the person at the dock recorded.
        """

        annotator = getattr(package, "annotator", None)
        source = getattr(package, "annotator_source", None)
        origin = (
            None
            if source is None
            else WorkingIdentitySource(
                source=source,
                source_recipe_id=getattr(package, "annotator_source_recipe_id", None),
            )
        )
        self._state.mask_authorship.keep_from_restore(
            annotator,
            origin,
            image=self._mask_author_image_key(),
            masks=self._canvas_masks(),
        )

    def recorded_annotator(self) -> RecordedAnnotator[WorkingIdentitySource]:
        """The annotator a save of the image on the canvas records, with its origin.

        The person who last changed its masks: the annotator of a restored
        working copy while its masks are unchanged, the person at the dock
        otherwise (``MaskAuthorship``).
        """

        dock = (self._sample_loader_export.current_annotator() or "").strip() or None
        return self._state.mask_authorship.recorded(
            dock,
            self.current_identity_sources().get("annotator"),
            image=self._mask_author_image_key(),
            masks=self._canvas_masks(),
        )

    def _identity_sources_for_save(
        self, recorded: RecordedAnnotator[WorkingIdentitySource]
    ) -> dict[str, WorkingIdentitySource]:
        """The identity origins a snapshot records, the annotator's following ``recorded``."""

        sources = self.current_identity_sources()
        sources.pop("annotator", None)
        if recorded.name and recorded.origin is not None:
            sources["annotator"] = recorded.origin
        return sources

    def current_image_array(self) -> np.ndarray:
        layers = tuple(self._state.image_layers or ())
        if not layers and self._state.image_layer is not None:
            layers = (self._state.image_layer,)
        if not layers:
            raise ValueError("current sample has no image layers")
        arrays = [np.asarray(layer.data) for layer in layers]
        if len(arrays) == 1 and arrays[0].ndim == 3:
            return arrays[0]
        return np.stack(arrays, axis=0)

    def current_channel_marker_sources(self) -> dict[str, str]:
        result: dict[str, str] = {}
        channels = self._state.channels
        if channels is None:
            return result
        for assignment in channels.assignments:
            if assignment.marker_id_source is None:
                continue
            source = str(assignment.marker_id_source).strip()
            if source:
                result[str(assignment.index)] = source
        return result

    def current_cilium_filter_state(self) -> dict[str, object]:
        payload = self._state.filter_params.serialize_for_save()
        return dict(payload["cilium_filter_state"])

    def current_nucleus_filter_state(self) -> dict[str, object]:
        payload = self._state.filter_params.serialize_for_save()
        return dict(payload["nucleus_filter_state"])

    def current_cohort_metadata(self) -> dict[str, object]:
        # The QLineEdits in the sample-loader section do not stream
        # keystrokes into the registry; the registry is only written on
        # package reopen, working-copy restore, FOV carry-over, and the
        # sample-switch / identity-reset clears. The widget text is
        # therefore the working draft and the registry is the
        # saved state. On save the registry's three slots override
        # the matching widget entries when they hold a truthy value,
        # and the widget entries fill in for slots the registry has
        # not saved yet. The per-slot truthy filter applied below
        # is also where empty-string slots collapse to absent on disk:
        # a slot held as the empty string is dropped on save and
        # reads back as None on reopen. This preserves an annotator's
        # unsaved typing across save → reopen without forcing the
        # registry to track unsaved edits.
        values = dict(self._sample_loader_export.current_cohort_metadata())
        for name, value in self._state.cohort_metadata.serialize_for_save().items():
            if value:
                values[name] = value
        return values

    def current_cohort_metadata_sources(self) -> dict[str, str]:
        return dict(self._sample_loader_export.current_cohort_metadata_sources())

    def current_identity_sources(self) -> dict[str, WorkingIdentitySource]:
        """Origins of the loaded identity values, as a working snapshot records them.

        Only fields that carry both a value and a source are recorded; a field
        with no recorded origin reads back on reopen as unattested.
        """

        slots = self._sample_loader_export.top_level_metadata_export_slots()
        sources: dict[str, WorkingIdentitySource] = {}
        for field_name in WORKING_IDENTITY_FIELDS:
            slot = slots.get(field_name)
            if slot is None or not slot.value or slot.source is None:
                continue
            sources[field_name] = WorkingIdentitySource(
                source=slot.source,
                source_recipe_id=slot.source_recipe_id,
            )
        return sources

    def current_source_fingerprint(self) -> str:
        if self._recovery_store is not None:
            return self._recovery_store.identity.source_fingerprint
        if self._recovery_source_identity is not None:
            return self._recovery_source_identity.source_fingerprint
        source_fingerprint = self._state.identity.source_fingerprint
        if source_fingerprint is not None:
            return str(source_fingerprint)
        return self._identity_for_source_epoch().source_fingerprint

    def _identity_for_source_epoch(self) -> RecoverySourceIdentity:
        identity = self._recovery_source_identity
        if identity is None:
            identity = source_identity_for_paths(
                self.current_source_paths(),
                fov_identity=self.current_fov_identity(),
            )
            self._recovery_source_identity = identity
        return identity

    @staticmethod
    def _select_restore_generation(store: RecoveryStore) -> RecoverySelection:
        heads = store.read_heads()
        if heads.manual is not None:
            return store.read_manual_checkpoint()
        return store.select_recovery_generation()

    @staticmethod
    def _select_restore_generation_for_action(
        store: RecoveryStore,
    ) -> RecoverySelection:
        heads = store.read_heads()
        if heads.manual is not None:
            return store.read_manual_checkpoint()
        return store.select_recovery_generation()

    def _fingerprint_matches_current_source(self, stored_fingerprint: str) -> bool:
        """Whether a stored fingerprint names the currently loaded source.

        The fingerprint already carried on state or the working-copy store (a
        reopened package's stored value) is compared first, so it stays
        authoritative without re-reading the source. Otherwise the source is
        hashed from its live paths and must produce the stored fingerprint.
        """

        # Computing the source identity reads the source files: an unreadable
        # or missing file raises OSError, and no loaded source (or a source
        # that changed while it was hashed) raises ValueError. Either means
        # the live source cannot vouch for the stored fingerprint.
        try:
            if stored_fingerprint == self.current_source_fingerprint():
                return True
        except (OSError, ValueError):
            pass
        try:
            source_paths = self.current_source_paths()
        except ValueError:
            return False
        try:
            return source_paths_match_fingerprint(
                stored_fingerprint,
                source_paths,
                fov_identity=self.current_fov_identity(),
            )
        except (OSError, ValueError):
            return False

    def current_source_paths(self) -> dict[str, Path]:
        source_paths = tuple(self._state.identity.source_paths or ())
        if not source_paths:
            raise ValueError("current sample has no source paths")
        return {f"source_{index}": Path(path) for index, path in enumerate(source_paths)}

    def current_fov_identity(self) -> str | None:
        return self._sample_load_application.current_fov_identity()

    def _split_snapshot_projection(
        self,
        mask: np.ndarray | None,
        *,
        object_backed_ids,
    ) -> tuple[np.ndarray | None, tuple[SplitRecord, ...]]:
        """Split multi-component projection-only labels out of a stored mask.

        For each disconnected label the largest piece keeps its ID and
        smaller pieces receive fresh IDs before the layer is built.
        Protect object-backed IDs because an overlap can hide the pixels
        connecting two parts of the same object in the projection.
        """

        if mask is None:
            return None, ()
        return split_multicomponent_ids_except(
            np.asarray(mask),
            protected_ids={int(object_id) for object_id in object_backed_ids},
        )

    def restore_snapshot(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        reuse_layers: bool = False,
        pixel_size_in_use_stays: bool = False,
    ) -> None:
        """Restore masks, links and declarations after checking the marker definitions.

        Set ``reuse_layers`` to preserve contrast when the channel count and
        presence of cilium and nucleus masks match. Otherwise rebuild the
        stack. The restore action sets ``pixel_size_in_use_stays`` to retain
        the current calibration when available. By default the snapshot
        supplies the calibration.
        """
        # Reject incompatible marker definitions before retiring the open field.
        local_declared_markers().with_package_entries(
            snapshot.marker_entries, package=f"the saved draft of sample {snapshot.sample_id}"
        )
        # Capture the calibration before rebuilding the layers clears it.
        kept_pixel_size = self._sample_load_application.pixel_size_in_use()
        pixel_size_in_use = kept_pixel_size.pixel_size_um
        pixel_size_in_use_source = kept_pixel_size.source
        # Explain a retained calibration in the footer only if it differs.
        pixel_size_kept: str | None = None
        # Split disconnected instance IDs before rebuilding objects. Semantic
        # cilium labels denote classes and may span disconnected regions.
        nucleus_mask_array, nucleus_splits = self._split_snapshot_projection(
            snapshot.nucleus_mask,
            object_backed_ids=snapshot.nucleus_object_masks.keys(),
        )
        if (
            snapshot.cilium_mask is not None
            and snapshot.mask_schema_id == CILIUM_INSTANCE.schema_id
        ):
            cilium_mask_array, cilium_splits = self._split_snapshot_projection(
                snapshot.cilium_mask,
                object_backed_ids=snapshot.cilium_object_masks.keys(),
            )
        else:
            cilium_mask_array = (
                None if snapshot.cilium_mask is None else np.asarray(snapshot.cilium_mask)
            )
            cilium_splits = ()
        if reuse_layers:
            # Release the mask-content subscriptions before the existing layer
            # data is swapped below, so the swap is not seen as an annotator
            # edit; the shared tail reconnects them, mirroring how the cold
            # rebuild retires the old layers and reconnects the new ones.
            self._disconnect_mask_content_events()
        else:
            self._exit_annotate_workflow_to_neutral("sample_load")
            self._sample_load_application.retire_previous_sample(
                skip_layers=(),
                include_untracked=True,
            )
            self._lifecycle.clear_sample_bound_annotation_state(clear_links=False)
        # The marker definitions the opened package carried name the restored
        # channels and give them their colour maps, so they are back before
        # either is read.
        self._state.marker_entries = tuple(snapshot.marker_entries)
        self._state.source_lab = snapshot.source_lab

        image = np.asarray(snapshot.image)
        channel_count = int(image.shape[0])
        marker_ids = _channel_indexed_marker_ids(
            snapshot.channel_marker_ids,
            channel_count=channel_count,
        )
        marker_id_sources = _channel_indexed_sources(
            snapshot.channel_marker_sources,
            marker_ids=marker_ids,
        )
        schema = (
            None if snapshot.mask_schema_id is None else get_mask_schema(snapshot.mask_schema_id)
        )
        if reuse_layers:
            # The image layers and their live contrast are untouched; only the
            # existing mask layers' data is swapped to the checkpoint, keeping
            # each layer's identity and styling. The dispatch guard guarantees a
            # mask layer is present exactly when the checkpoint carries that
            # mask, so a present layer always has an array to receive.
            image_layers = list(self._state.image_layers or ())
            mask_layer = self._state.layers.mask_layer
            if mask_layer is not None and cilium_mask_array is not None:
                mask_layer.data = cilium_mask_array
            nucleus_layer = self._state.layers.nucleus_mask_layer
            if nucleus_layer is not None and nucleus_mask_array is not None:
                nucleus_layer.data = nucleus_mask_array
        else:
            image_layers = []
            channel_arrays: list[np.ndarray] = []
            for channel_index in range(channel_count):
                channel_array = np.asarray(image[channel_index])
                if self._viewer_layer_controller is not None:
                    layer = self._viewer_layer_controller.add_image_layer(
                        channel_array,
                        name=f"channel_{channel_index}",
                        transaction=LayerTransaction.WORKING_COPY_RESTORE,
                        reason=RESTORE_WORKING_COPY_REASON,
                    )
                else:
                    layer = self._viewer.add_image(
                        channel_array,
                        name=f"channel_{channel_index}",
                    )
                image_layers.append(layer)
                channel_arrays.append(channel_array)
            apply_contrast_and_colormap(
                tuple(image_layers),
                channel_arrays,
                channel_marker_ids=marker_ids or None,
                marker_colormaps=self._sample_load_application.current_marker_colormaps(),
                marker_gamma=self._sample_load_application.current_marker_gamma(),
                marker_contrast_percentiles=(
                    self._sample_load_application.current_marker_contrast_percentiles()
                ),
            )

            mask_layer = None
            if snapshot.cilium_mask is not None:
                schema_id = snapshot.mask_schema_id
                if schema_id is None:
                    raise ValueError("working snapshot has a cilium mask without mask_schema_id")
                if self._viewer_layer_controller is not None:
                    mask_layer = self._viewer_layer_controller.add_labels_layer(
                        cilium_mask_array,
                        name=f"{schema_id} mask",
                        transaction=LayerTransaction.WORKING_COPY_RESTORE,
                        schema_id=schema_id,
                        reason=RESTORE_WORKING_COPY_REASON,
                    )
                else:
                    mask_layer = self._viewer.add_labels(
                        cilium_mask_array,
                        name=f"{schema_id} mask",
                    )
                if schema_id == CILIUM_INSTANCE.schema_id:
                    self._cilium_label_style(mask_layer)
                else:
                    apply_review_label_layer_style(mask_layer)
                apply_schema_editing_defaults(mask_layer, schema_id)

            nucleus_layer = None
            if snapshot.nucleus_mask is not None:
                if self._viewer_layer_controller is not None:
                    nucleus_layer = self._viewer_layer_controller.add_labels_layer(
                        nucleus_mask_array,
                        name="nucleus mask",
                        transaction=LayerTransaction.WORKING_COPY_RESTORE,
                        schema_id=NUCLEUS_INSTANCE.schema_id,
                        reason=RESTORE_WORKING_COPY_REASON,
                    )
                else:
                    nucleus_layer = self._viewer.add_labels(
                        nucleus_mask_array,
                        name="nucleus mask",
                    )
                apply_review_label_layer_style(nucleus_layer)
                apply_schema_editing_defaults(nucleus_layer, NUCLEUS_INSTANCE.schema_id)

        source_paths = tuple(
            Path(value) for value in _ordered_mapping_values(snapshot.source_paths)
        )
        self._state.set_channels_from_marker_ids(
            marker_ids if snapshot.channel_source_plane_indices else marker_ids or None,
            marker_id_sources=marker_id_sources,
            source_plane_indices={
                int(index): source_plane
                for index, source_plane in snapshot.channel_source_plane_indices.items()
            },
        )
        if snapshot.deferred_contested_indices:
            from ciliascope.io.source.channel_role_patching import fill_unidentified_channels

            self._state.replace_channels(
                fill_unidentified_channels(
                    self._state.channels,
                    len(image_layers),
                    deferred_contested_indices=snapshot.deferred_contested_indices,
                    source_plane_indices={
                        int(index): source_plane
                        for index, source_plane in snapshot.channel_source_plane_indices.items()
                    },
                )
            )
        self._state.identity.hydrate_from_save(
            sample_id=snapshot.sample_id,
            source_paths=source_paths,
            source_fingerprint=snapshot.source_fingerprint,
            channel_marker_assignments=(
                self._state.channels.assignments if self._state.channels is not None else ()
            ),
        )
        self._state.channel_layer_paths = logical_channel_layer_paths(
            source_paths,
            image_layer_count=len(image_layers),
        )
        self._state.overlay_derived = snapshot.overlay_derived
        # A working copy of an image whose stains its file names, or the
        # channel names its OME-TIFF states, gave keeps them as read, as an
        # image opened from its files does. A packed file states no stain,
        # so none of its channels carries one as read.
        self._state.stains_read_from_file_names = bool(
            source_paths and stains_read_from_file_names(self._state.channels)
        )
        self._state.overlay_source_plane_indices = (
            snapshot.overlay_source_planes
            or _source_planes_in_channel_order(
                snapshot.channel_source_plane_indices, len(image_layers)
            )
        )
        self._state.overlay_source_plane_count = (
            snapshot.source_plane_count or snapshot.overlay_source_plane_count
        )
        self._state.pixel_size.hydrate_from_save(
            pixel_size_um=snapshot.pixel_size_um,
            pixel_size_um_source=snapshot.pixel_size_source,
            cross_checked_sources=snapshot.pixel_size_cross_checked_sources,
            drift_warning_absolute_um_per_px=(
                snapshot.pixel_size_cross_check_drift_um_per_px
            ),
            cross_checked_stated_um_per_px=snapshot.pixel_size_cross_checked_stated_um_per_px,
            stated_by_channel=snapshot.pixel_size_stated_by_channel,
        )
        self._state.filter_params.hydrate_from_save(
            cilium_filter_state=snapshot.cilium_filter_state,
            nucleus_filter_state=snapshot.nucleus_filter_state,
        )
        self._state.schema = schema
        self._state.image_layer = image_layers[0] if image_layers else None
        self._state.image_layers = tuple(image_layers)
        self._state.layers.set_mask_layer(mask_layer)
        self._state.layers.set_nucleus_mask_layer(nucleus_layer)
        self._state.nucleus_objects = {
            int(record.nucleus_id): record for record in snapshot.nucleus_objects
        }
        self._state.nucleus_object_masks = {
            int(nucleus_id): mask for nucleus_id, mask in snapshot.nucleus_object_masks.items()
        }
        self._state.cilium_objects = {
            int(record.cilium_id): record for record in snapshot.cilium_objects
        }
        self._state.cilium_object_masks = {
            int(cilium_id): mask for cilium_id, mask in snapshot.cilium_object_masks.items()
        }
        self._state.selection.set_active_nucleus_object(None)
        self._state.object_backed_projection_read_only = False
        if self._state.nucleus_objects and nucleus_layer is not None:
            from ciliascope_napari.shared.overlays.object_projection_ui import (
                mark_nucleus_projection_layer_read_only,
            )

            mark_nucleus_projection_layer_read_only(
                nucleus_layer,
                policy="working-copy-nucleus-object-projection",
            )
        # Preserve projection-only labels and re-derive the stored object masks.
        # A working-copy snapshot
        # stores the integer projection and the object masks separately, and the
        # stored projection cannot show same-target overlap; deriving repaints
        # the lowest-id-wins projection so a restored overlapping instance is
        # visible on the layer, not only in the dict.
        if nucleus_layer is not None:
            nucleus_controller = ObjectOverlapController(nucleus_target_spec())
            nucleus_controller.derive_projection_and_overlay(self._state)
        if schema is not None and schema.schema_id == CILIUM_INSTANCE.schema_id:
            cilium_controller = ObjectOverlapController(cilium_target_spec())
            cilium_controller.derive_projection_and_overlay(self._state)
        link_hydration_result = self._state.link.hydrate_from_save(
            parent_links=snapshot.parent_links,
            cilium_label_ids=self._cilium_link_label_ids(mask_layer),
            nucleus_label_ids=self._nucleus_link_label_ids(nucleus_layer),
        )
        # The channel rows show Cilium on the channel the restored copy names.
        self._state.spec_overrides = snapshot.spec_overrides
        self._sample_load_application.populate_channel_markers()
        basal_hydration_result = self._state.basal_body.hydrate_from_save(
            snapshot.basal_body_annotations,
            cilium_label_ids=self._cilium_link_label_ids(mask_layer),
            channels=self._state.channels,
        )
        self._state.prediction.hydrate_from_save(self._prediction_payload_from_snapshot(snapshot))
        self._state.cilium_polylines = tuple(snapshot.cilium_polylines)
        # A stored centerline is kept only while the restored mask holds its
        # object. A copy written while a record named an object its mask had
        # lost comes back without it.
        self._mask_coordinator.hold_records_to_masks(arrived_from_store=True)
        self._state.confirmed_no_cilia = snapshot.confirmed_no_cilia
        self._state.confirmed_no_nuclei = snapshot.confirmed_no_nuclei
        self._state.object_cardinality = snapshot.object_cardinality
        self._apply_cohort_identity_from_snapshot(snapshot)
        if pixel_size_in_use_stays and pixel_size_in_use and pixel_size_in_use_source:
            # The value keeps the evidence it had, in what the next save
            # records and in what the Load images tab shows for it.
            self._sample_load_application.keep_pixel_size_in_use(kept_pixel_size)
            if snapshot.pixel_size_um is not None:
                recorded = pixel_size_value_text(float(snapshot.pixel_size_um))
                in_use = pixel_size_value_text(float(pixel_size_in_use))
                if recorded != in_use:
                    # The value in use comes first: the footer cuts a line
                    # that is too long for it at the end.
                    pixel_size_kept = (
                        f"{in_use} µm/px stays in use; "
                        f"the saved draft recorded {recorded} µm/px"
                    )
        elif snapshot.pixel_size_um is not None and snapshot.pixel_size_source is not None:
            self._sample_load_application.apply_loaded_pixel_size(
                pixel_size_um=float(snapshot.pixel_size_um),
                pixel_size_um_source=snapshot.pixel_size_source,
            )
            # Applying the value to the load form drops cross-check
            # provenance, as it must for a value newly chosen there. This
            # value was chosen before the working copy was written, so the
            # provenance recorded with it is put back.
            self._state.pixel_size.set_cross_checked_sources(
                snapshot.pixel_size_cross_checked_sources,
                snapshot.pixel_size_cross_checked_stated_um_per_px,
            )
            self._state.pixel_size.set_drift_warning(
                snapshot.pixel_size_cross_check_drift_um_per_px
            )
        elif pixel_size_in_use and pixel_size_in_use_source:
            # A working copy that recorded no pixel size is restored onto an
            # image that has one by now: stated by its files, or entered
            # since. That value stays in use. Dropping it would leave the
            # restored masks on an image the folder refuses for want of a
            # pixel size the person had already given. It keeps the
            # evidence it had, as above.
            self._sample_load_application.keep_pixel_size_in_use(kept_pixel_size)
        else:
            self._sample_load_application.reset_calibration(message="no calibration")

        self._instance_edit_section.on_package_loaded()
        self._closed_contour_section.on_package_loaded()
        self._get_export_section().on_sample_loaded()
        self._get_export_section().on_schema_selected()
        self._linking_section.rehydrate_from_state()
        self._basal_body_section.rehydrate_from_state()
        self._run_section.on_package_loaded()
        self._mask_coordinator.seed_proximity_signature_for_restored_state()
        self._nucleus_object_overlay.refresh()
        if self._cilium_overlap_overlay is not None:
            self._cilium_overlap_overlay.refresh()
        self._nucleus_object_editor.refresh_panel()
        self._mask_coordinator.reset_package_freshness()
        # The restored masks are the working copy annotator's until someone
        # changes them; saves of them unchanged record that annotator.
        self._state.mask_authorship.keep_from_restore(
            snapshot.annotator,
            snapshot.identity_sources.get("annotator"),
            image=self._mask_author_image_key(),
            masks=self._canvas_masks(),
        )
        self._connect_mask_content_events()
        self._selection_overlay.bind()
        self._set_fov_dirty(True)
        self._refresh_save_empty_state()
        # The footer holds one line. A pixel size that stayed in use over
        # the recorded one is what the person has to know; that the restore
        # happened is said by the save section and shown by the canvas.
        status = pixel_size_kept or f"Saved draft restored: {snapshot.sample_id}"
        if link_hydration_result.dropped_count:
            plural = "s" if link_hydration_result.dropped_count != 1 else ""
            status = (
                f"{status}; {link_hydration_result.dropped_count} stale "
                f"parent link{plural} dropped on reload"
            )
        basal_dropped = (
            basal_hydration_result.stale_cilium_count + basal_hydration_result.not_applicable_count
        )
        if basal_dropped:
            plural = "s" if basal_dropped != 1 else ""
            status = f"{status}; {basal_dropped} basal-body record{plural} dropped on reload"
        # Stored centerlines are kept only as a whole set that matches the
        # restored cilia (records_following_masks says why), so a set left
        # out is the whole stored set; it is said, with its reason. Every
        # stored centerline is one measurement derived, never one a person
        # drew, so measuring the image gives them back.
        centerlines_left_out = len(snapshot.cilium_polylines) - len(self._state.cilium_polylines)
        if centerlines_left_out > 0:
            mask_layer_now = self._state.layers.mask_layer
            why = why_stored_centerlines_were_left_out(
                snapshot.cilium_polylines,
                None if mask_layer_now is None else np.asarray(mask_layer_now.data),
            )
            plural = "s" if centerlines_left_out != 1 else ""
            status = (
                f"{status}; {centerlines_left_out} stored centerline{plural} left out because "
                f"{why}, and measuring the image derives them again"
            )
        if link_hydration_result.dropped_count or basal_dropped:
            # The canvas holds fewer records than the copy it was restored
            # from, so the copy is to be saved again.
            self._mask_coordinator.note_store_copy_corrected()
        self._restored_line = f"{status}."
        self._status(self._restored_line)
        self._mask_coordinator.refresh_workflow_summary()
        self._refresh_annotate_entry_panel()
        # Surface any auto-split through the same component-split banner a
        # package load uses. The cilium instance projection is the primary mask
        # and the nucleus its companion, mirroring the package roles, so the
        # banner reads identically across both load paths. An empty split set
        # dismisses any stale banner.
        companion_mask_splits: dict[str, tuple[SplitRecord, ...]] = {}
        if nucleus_splits:
            companion_mask_splits["nucleus"] = tuple(nucleus_splits)
        self._sample_loader_section.surface_mask_component_split_banner(
            mask_splits=tuple(cilium_splits),
            companion_mask_splits=companion_mask_splits,
        )

    @staticmethod
    def _label_ids_from_layer(layer: object | None) -> set[int]:
        if layer is None:
            return set()
        data = getattr(layer, "data", None)
        if data is None:
            return set()
        return set(foreground_labels(np.asarray(data)))

    def _nucleus_link_label_ids(self, layer: object | None) -> set[int]:
        label_ids = self._label_ids_from_layer(layer)
        if label_ids:
            return label_ids
        if layer is None and self._state.nucleus_objects:
            return {int(nucleus_id) for nucleus_id in self._state.nucleus_objects}
        return label_ids

    def _cilium_link_label_ids(self, layer: object | None) -> set[int]:
        label_ids = self._label_ids_from_layer(layer)
        if self._state.cilium_objects:
            return label_ids | {int(cilium_id) for cilium_id in self._state.cilium_objects}
        return label_ids

    @staticmethod
    def _prediction_payload_from_snapshot(
        snapshot: WorkingAnnotationSnapshot,
    ) -> dict[str, Any]:
        """Translate the snapshot's prediction fields into a registry payload.

        The on-disk schema embeds the imported-from-prediction masks as
        role-keyed mappings (``imported_cilium_masks``,
        ``imported_nucleus_masks``) so future companion roles can join
        the same map without a schema change; the registry owns one
        slot per target, so this helper pulls the ``from_prediction``
        entry out of each map and re-shapes the payload into the flat
        dict :meth:`PredictionRegistry.hydrate_from_save` expects. The
        cache key is intentionally omitted: the on-disk filtered
        mask is a recomputable baseline and the next read recomputes
        its key from the registry's current filter state. The
        per-mask ``nucleus_instance_provenance`` field is included so
        the registry owns the prediction round-trip in one call.
        """

        payload = {
            "predicted_nucleus_mask": (
                None
                if snapshot.predicted_nucleus_mask is None
                else np.asarray(snapshot.predicted_nucleus_mask)
            ),
            "filtered_nucleus_prediction_mask": (
                None
                if snapshot.filtered_nucleus_prediction_mask is None
                else np.asarray(snapshot.filtered_nucleus_prediction_mask)
            ),
            "nucleus_imported_from_prediction_mask": _first_named_array(
                snapshot.imported_nucleus_masks, "from_prediction"
            ),
            "predicted_cilium_mask": (
                None
                if snapshot.predicted_cilium_mask is None
                else np.asarray(snapshot.predicted_cilium_mask)
            ),
            "cilium_imported_from_prediction_mask": _first_named_array(
                snapshot.imported_cilium_masks, "from_prediction"
            ),
            "cilium_imported_from_prediction_preserves_on_rerun": (
                snapshot.cilium_imported_from_prediction_preserves_on_rerun
            ),
            "prediction_source_model_ids": dict(snapshot.prediction_source_model_ids),
            "prediction_source_model_identities": dict(snapshot.prediction_source_model_identities),
            "prediction_settings_by_type": dict(snapshot.prediction_settings_by_type),
            "nucleus_instance_provenance": tuple(snapshot.nucleus_instance_provenance),
            # The length-bound record and its mark, with the cilia they were
            # saved beside: whether a later save finds the cilia edited is
            # decided against those.
            "cilium_length_bounds": snapshot.cilium_length_bounds,
            "cilium_length_bounds_objects_edited_by_hand": (
                snapshot.cilium_length_bounds_objects_edited_by_hand
            ),
            "cilium_mask": (
                None if snapshot.cilium_mask is None else np.asarray(snapshot.cilium_mask)
            ),
        }
        if (
            snapshot.nucleus_imported_from_prediction_source_key_present is not False
            or snapshot.nucleus_imported_from_prediction_source is not None
        ):
            payload["nucleus_imported_from_prediction_source"] = (
                snapshot.nucleus_imported_from_prediction_source
            )
        if (
            snapshot.cilium_imported_from_prediction_source_key_present is not False
            or snapshot.cilium_imported_from_prediction_source is not None
        ):
            payload["cilium_imported_from_prediction_source"] = (
                snapshot.cilium_imported_from_prediction_source
            )
        return payload

    def _apply_cohort_identity_from_snapshot(self, snapshot: WorkingAnnotationSnapshot) -> None:
        """Hydrate the cohort registry and apply identity from the snapshot.

        Routes the three registry-owned cohort slots through
        :meth:`CohortMetadataRegistry.hydrate_from_save`, reads them
        back as a frozen composite, and forwards every cohort field
        plus its source tag to
        :meth:`SampleLoadApplicationPort.apply_package_identity`. The
        wider snapshot-only keys (``condition`` through ``insulin_nM``)
        flow through directly from ``snapshot.cohort_metadata`` because
        the registry does not own them.

        The identity fields carry the origin the snapshot recorded. A
        snapshot without a recorded origin passes no source, which the load
        surface shows as unattested; it is never promoted to typed by hand.

        The annotator is the exception among them. The name in the field is
        the person at the dock now, so a name present in the field stays,
        with its origin, whatever the snapshot recorded; the snapshot's name
        fills the field only when the field is empty. The field is not what a
        save records as the masks' annotator. A package's annotator is the
        person who last changed its masks: saves of the restored masks
        unchanged record the snapshot's annotator, and once the masks change
        (a stroke, an erase, a merge, split or delete, an imported or new
        prediction) saves record the person at the dock. A snapshot that
        names no annotator leaves the person at the dock recorded. See
        :meth:`recorded_annotator`.
        """

        annotator_slot = _identity_slot(snapshot, "annotator", snapshot.annotator)
        if (self._sample_loader_export.current_annotator() or "").strip():
            annotator_slot = self._sample_loader_export.top_level_metadata_export_slots().get(
                "annotator", annotator_slot
            )
        self._state.cohort_metadata.hydrate_from_save(snapshot.cohort_metadata)
        cohort = self._state.cohort_metadata.metadata
        sources = snapshot.cohort_metadata_sources
        self._sample_load_application.apply_package_identity(
            metadata_slots={
                "sample_id": _identity_slot(snapshot, "sample_id", snapshot.sample_id),
                "slide_id": _identity_slot(snapshot, "slide_id", snapshot.slide_id or ""),
                "annotator": annotator_slot,
                "experiment_id": _identity_slot(
                    snapshot, "experiment_id", snapshot.experiment_id
                ),
                "microscope": MetadataSlot(
                    cohort.microscope,
                    sources.get("microscope"),
                ),
                "protocol": MetadataSlot(
                    cohort.protocol,
                    sources.get("protocol"),
                ),
                "cell_line": MetadataSlot(
                    cohort.cell_line,
                    sources.get("cell_line"),
                ),
                "condition": MetadataSlot(
                    _optional_str(snapshot.cohort_metadata.get("condition")),
                    sources.get("condition"),
                ),
                "replicate": MetadataSlot(
                    _optional_str(snapshot.cohort_metadata.get("replicate")),
                    sources.get("replicate"),
                ),
                "position": MetadataSlot(
                    _optional_str(snapshot.cohort_metadata.get("position")),
                    sources.get("position"),
                ),
                "objective": MetadataSlot(
                    _optional_str(snapshot.cohort_metadata.get("objective")),
                    sources.get("objective"),
                ),
                "acquisition_date": MetadataSlot(
                    _optional_str(snapshot.cohort_metadata.get("acquisition_date")),
                    sources.get("acquisition_date"),
                ),
                "glucose_mM": MetadataSlot(
                    _optional_float(snapshot.cohort_metadata.get("glucose_mM")),
                    sources.get("glucose_mM"),
                ),
                "insulin_nM": MetadataSlot(
                    _optional_float(snapshot.cohort_metadata.get("insulin_nM")),
                    sources.get("insulin_nM"),
                ),
            }
        )


def _arc_fit_records_on_canvas(state) -> tuple[NucleusInstanceProvenance, ...]:
    """The arc-fit records that still describe the nuclei on the canvas.

    A nucleus edited by hand since its circle was fitted no longer has the
    area the fit recorded, and its record is not stored with it.
    """

    layer = state.layers.nucleus_mask_layer
    if layer is None:
        return ()
    return arc_fit_records_still_describing(
        state.prediction.nucleus_instance_provenance, np.asarray(layer.data)
    )


def _identity_slot(
    snapshot: WorkingAnnotationSnapshot,
    field_name: str,
    value: str | None,
) -> MetadataSlot:
    recorded = snapshot.identity_sources.get(field_name)
    if not value or recorded is None:
        return MetadataSlot(value, None)
    return MetadataSlot(value, recorded.source, recorded.source_recipe_id)


@dataclass(frozen=True)
class _RecoveryStoreRestoreRead:
    store: RecoveryStore
    selection: RecoverySelection


def _ordered_mapping_values(mapping: Mapping[str, Any]) -> tuple[Any, ...]:
    def _key(item: tuple[str, Any]) -> tuple[int, int | str]:
        key, _value = item
        try:
            return (0, int(key))
        except (TypeError, ValueError):
            return (1, str(key))

    return tuple(value for _key_name, value in sorted(mapping.items(), key=_key))


def _source_planes_in_channel_order(
    channel_source_planes: Mapping[str, int], channel_count: int
) -> tuple[int, ...] | None:
    """The file plane behind each channel, or ``None`` unless every channel has one.

    A working copy of a raw channel stack records the plane per channel
    rather than as overlay planes; the per-cohort channel mapping needs the
    whole ordered tuple, so a partial record yields nothing.
    """

    planes = {int(key): int(value) for key, value in channel_source_planes.items()}
    if channel_count <= 0 or set(planes) != set(range(channel_count)):
        return None
    return tuple(planes[index] for index in range(channel_count))


def _channel_index(raw_key: object, *, field_name: str) -> int:
    try:
        index = int(str(raw_key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} key must be a channel index, got {raw_key!r}") from exc
    if index < 0:
        raise ValueError(f"{field_name} key must be non-negative, got {raw_key!r}")
    return index


def _channel_indexed_marker_ids(
    mapping: Mapping[str, str],
    *,
    channel_count: int,
) -> tuple[str | None, ...]:
    marker_ids: list[str | None] = [None for _ in range(channel_count)]
    for raw_key, raw_marker in mapping.items():
        index = _channel_index(raw_key, field_name="channel_marker_ids")
        if index >= channel_count:
            raise ValueError(
                f"channel_marker_ids index {index} exceeds image channel count {channel_count}"
            )
        marker_ids[index] = str(raw_marker)
    return tuple(marker_ids)


def _channel_indexed_sources(
    value: Mapping[str, str] | str | None,
    *,
    marker_ids: tuple[str | None, ...],
) -> tuple[str, ...]:
    sources = ["" for _ in marker_ids]
    if value is None:
        return tuple(sources)
    if isinstance(value, str):
        for index, marker_id in enumerate(marker_ids):
            if marker_id is not None:
                sources[index] = value
        return tuple(sources)
    for raw_key, raw_source in value.items():
        index = _channel_index(raw_key, field_name="channel_marker_sources")
        if index >= len(sources):
            raise ValueError(
                f"channel_marker_sources index {index} exceeds image channel count {len(sources)}"
            )
        if marker_ids[index] is not None:
            sources[index] = str(raw_source)
    return tuple(sources)


def _first_named_array(mapping: Mapping[str, Any], preferred_name: str):
    if preferred_name in mapping:
        return mapping[preferred_name]
    if not mapping:
        return None
    return next(iter(mapping.values()))


def _record_mapping(record: object) -> dict[str, object]:
    if isinstance(record, Mapping):
        return dict(record)
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if not isinstance(payload, Mapping):
            raise TypeError("record to_dict() must return a mapping")
        return dict(payload)
    raise TypeError(f"unsupported record mapping: {record!r}")


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)
