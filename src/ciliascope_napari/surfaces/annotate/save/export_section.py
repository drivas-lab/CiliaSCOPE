"""Export section for the annotation dock widget."""

from __future__ import annotations

import os
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from qtpy.compat import isalive
from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import ciliascope
from ciliascope.contracts.companion_roles import list_companion_roles
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import (
    ObjectCardinality,
    SamplePackage,
    arc_fit_records_still_describing,
    is_finalization_eligible_basal_body,
    is_finalization_eligible_parent_link,
    object_cardinality_for_multiciliated,
    several_cilia_on_one_nucleus_warning,
)
from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.knowledge.channels.input_bindings import NUCLEUS_RUNNER_BINDING
from ciliascope.finalization import validate_finalized_sample_package
from ciliascope.finalization.recovery_transactions import (
    UnfinalizeRefused,
    UnfinalizeRequest,
    finalize_with_recovery,
    unfinalize_with_recovery,
)
from ciliascope.finalization.sample_finalization import (
    FinalizeRequest,
    FinalizeResult,
)
from ciliascope.io.workspace.audit_events import record_unfinalize
from ciliascope.io.workspace.persistence_identity import PersistenceKey
from ciliascope.io.workspace.recovery_store import RecoveryStore, acquire_recovery_stores
from ciliascope.io.package.assembly import (
    ChannelLayerSnapshot,
    SectionState,
    align_imported_mask_to_target_shape,
)
from ciliascope.io.package.assembly import (
    assemble_channel_stack as _assemble_channel_stack,
)
from ciliascope.io.package.export import SamplePackageExporter
from ciliascope.io.package.finalization_records import (
    FinalizedPackagePixelSizeOutOfRange,
    FinalizedPackageValidationError,
    UnfinalizeRequiresExportedAcknowledgment,
    read_source_fingerprint_lenient,
)
from ciliascope.io.package.package_faults import (
    array_store_fault,
    fault_clause,
    manifest_fault,
)
from ciliascope.io.package.source_fingerprints import (
    source_fingerprint_for_paths,
    source_identity_for_paths,
    source_paths_match_fingerprint,
)
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationSnapshot,
    detach_snapshot_for_memory,
    read_working_annotation_snapshot,
)
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import (
    refusal_or_failure,
    user_facing_failure,
    worker_failure_text,
)
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.layers.mask_events import MaskLayerEventSubscription
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoaderExportPort,
)
from ciliascope_napari.surfaces.annotate.save.blocker_disclosure import (
    SaveBlockerDisclosure,
)
from ciliascope_napari.surfaces.annotate.save.create_mask_action import CreateMaskActionRow
from ciliascope_napari.surfaces.annotate.save.export_inputs import (
    ExportInputsCollector,
    ExportInputsPorts,
    classify_existing_finalized_package,
)
from ciliascope_napari.surfaces.annotate.save.export_policy import (
    ExistingPackageValidity,
    classify_export_blockers,
)
from ciliascope.name_lists import some_names
from ciliascope_napari.surfaces.annotate.save.export_presentation import (
    FINALIZE_BUTTON_TEXT,
    UNFINALIZE_BUTTON_TEXT,
    UNFINALIZE_RUNNING_TOOLTIP,
    ExportFinalizeActionState,
    ExportInlineActionState,
    ExportUnfinalizeActionState,
    UnfinalizeStage,
    present_finalize_action,
    present_inline_create_mask_action,
    present_unfinalize_action,
)
from ciliascope_napari.surfaces.annotate.save.finalize import (
    _SAMPLE_ID_REQUIRED_MESSAGE,
    AnnotationExportFinalizeController,
    FinalizeControllerPorts,
    FinalizeDeclined,
    FinalizeRefused,
)
from ciliascope_napari.shared.ports.save_blockers import (
    BlockerCategory,
    BlockerEntry,
    ExportBlockerReport,
)
from ciliascope_napari.surfaces.annotate.save.section_state import (
    _BLOCKER_LINE_MAX_CHARS as _SECTION_BLOCKER_LINE_MAX_CHARS,
)
from ciliascope_napari.surfaces.annotate.save.section_state import (
    SaveBlockerPresentationController,
)

_BLOCKER_LINE_MAX_CHARS = _SECTION_BLOCKER_LINE_MAX_CHARS
# How many channel names the not-measured banner's tooltip gives before it
# counts the rest: an image rarely has more channels than this.
_CHANNELS_NAMED = 6
# What reading a package's manifest raises when the package on disk cannot be
# read as one: the file system's error, the YAML parser's (which is not a
# ValueError), and the errors a manifest of the wrong shape gives (a list, an
# empty file, a field of the wrong type).
_UNREADABLE_PACKAGE = (OSError, ValueError, TypeError, AttributeError, KeyError, yaml.YAMLError)
_UNFINALIZE_TOOLTIP = "Remove this image from the training set; a backup is kept."
_UNFINALIZE_RUNNING = "Unfinalizing…"
# Why Unfinalize is not offered: it archives the finalized package of the open
# sample at its place in the workspace's Packages folder, and there is none
# (the sample was never saved for training here, or it was opened from a
# package kept somewhere else).
_NO_FINALIZED_PACKAGE = "This image is not finalized in this workspace."
# What the line under Finalize says when Unfinalize's background step gave
# back nothing it could use; what happened is in the session log.
_UNFINALIZE_NO_USABLE_RESULT = "it stopped without a result; the cause is in the log."


def _unfinalize_failed(reason: str) -> str:
    """The line under Finalize when Unfinalize changed nothing: two sentences,
    the failure and then its reason, which may be the program's own sentence
    about the package and so already starts with a capital."""

    reason = reason.strip()
    reason = reason if reason.endswith(".") else f"{reason}."
    return f"Unfinalize failed. {reason[:1].upper()}{reason[1:]}"


# After Unfinalize took the package back, but another image was opened before
# the restored annotations were shown.
_UNFINALIZE_IMAGE_CHANGED = "another image was opened; reopen this image to see it."

def _lexical_path_key(path: str | Path) -> str:
    """Normalize an absolute path lexically without filesystem access."""

    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _plugin_version() -> str | None:
    """Return the ciliascope build version stamped onto every exported package.

    ``None`` when the plugin runs from an unbuilt source checkout with no
    generated version, so the package records that no version is known
    instead of the display placeholder.
    """

    return ciliascope.provenance_version


def _sync_overlap_records_for_gate(state: AnnotationState) -> None:
    """Refresh overlap object records for the export gate, read-only.

    The export-blocker classification reads each target's object records, so
    they are synced to the current object masks before the gate runs. This
    must not write the integer projection layer: the gate refresh fires on
    every mask edit, and re-deriving the projection mid-edit would revert an
    in-progress stroke (every instance is object-backed, so the derive is no
    longer the no-op it was when only overlapping instances carried masks).
    The projection is kept current by the edit, save, and load paths that own
    the masks; only the export snapshot derives it explicitly.
    """

    for controller in (
        ObjectOverlapController(nucleus_target_spec()),
        ObjectOverlapController(cilium_target_spec()),
    ):
        controller.sync_overlap_records(state)


def _sync_overlap_records_for_export(state: AnnotationState) -> None:
    """Back projection labels, sync object records, then derive export projections.

    Plain integer projection labels are accepted reviewed instances at export
    time. Lift them into per-object masks before the snapshot is read, then
    sync records and flush the object masks to a deterministic lowest-id-wins
    projection (no active winner) for the serialized package.
    """

    for controller in (
        ObjectOverlapController(nucleus_target_spec()),
        ObjectOverlapController(cilium_target_spec()),
    ):
        accepted_status = controller.spec.accepted_review_status
        controller.seed_object_backing_from_projection(
            state,
            review_status_for=lambda _label, status=accepted_status: status,
        )
        controller.sync_overlap_records(state)
        controller.derive_projection_and_overlay(state, active_id=None)


class ReplacementArchiveUnresolvedError(RuntimeError):
    """A finalized package cannot be re-exported because its archive location
    cannot be determined: a slide-less package whose source fingerprint is
    unreadable, so the bucket that would hold the replaced copy is unknown.
    Carries a user-facing message the Finalize slot surfaces as a blocker."""


@dataclass(frozen=True)
class PackageReplacementPreview:
    sample_id: str
    active_package_dir: Path
    archive_entry_dir: Path
    archived_package_dir: Path
    active_modified_time: datetime | None
    replacement_timestamp: datetime


@dataclass(frozen=True)
class _UnfinalizeWorkerOutcome:
    kind: str
    value: object | None = None
    message: str | None = None


def _describe_unfinalize_outcome(outcome: _UnfinalizeWorkerOutcome) -> str:
    """The outcome's kind, message and value type, for the session log."""

    return (
        f"kind={outcome.kind!r}, message={outcome.message!r}, "
        f"value type={type(outcome.value).__name__}"
    )


def _execute_unfinalize_worker(
    *,
    workspace_root: Path,
    sample_id: str,
    package_dir: Path,
    slide_id: str | None,
    allow_replace_export: bool,
    store: RecoveryStore,
) -> _UnfinalizeWorkerOutcome:
    damaged_manifest = manifest_fault(package_dir)
    if damaged_manifest is not None:
        # Said before anything is attempted, in words about the package: every
        # reader would refuse this manifest with its own parser's report.
        return _UnfinalizeWorkerOutcome(
            kind="failed", message=_unreadable_package_message(package_dir, damaged_manifest)
        )
    try:
        result = unfinalize_with_recovery(
            UnfinalizeRequest(
                workspace_root=workspace_root,
                sample_id=sample_id,
                package_dir=package_dir,
                slide_id=slide_id,
                allow_replace_export=allow_replace_export,
                record_unfinalize_event=record_unfinalize,
            ),
            store,
        )
    except UnfinalizeRequiresExportedAcknowledgment:
        return _UnfinalizeWorkerOutcome(kind="requires_acknowledgment")
    except UnfinalizeRefused as exc:
        # Refused before anything was moved, in a sentence written for the person.
        return _UnfinalizeWorkerOutcome(kind="failed", message=refusal_or_failure("Unfinalize", exc))
    except FileNotFoundError as exc:
        # The package, or a file of it, went away after the button was shown.
        missing = (
            array_store_fault(package_dir) or fault_clause(exc) or "one of its files is missing"
        )
        return _UnfinalizeWorkerOutcome(
            kind="failed", message=_unreadable_package_message(package_dir, missing)
        )
    except OSError as exc:
        # The sentence starts with a word, never with the file's own name, so
        # the line that capitalizes its first letter leaves the name as it is.
        # The file's name and the reason the system gave are said; its path
        # and the system's own text go to the session log.
        cause = worker_failure_text(exc).rstrip(".")
        return _UnfinalizeWorkerOutcome(
            kind="failed", message=f"the finalized package was left as it is: {cause}."
        )
    except FinalizedPackageValidationError as exc:
        # The finalization checks word their own refusals (a finalization
        # record that does not verify); they run before anything is moved.
        damaged = array_store_fault(package_dir) or fault_clause(exc)
        if damaged is not None:
            message = _unreadable_package_message(package_dir, damaged)
        elif isinstance(exc, (FinalizedPackagePixelSizeOutOfRange, InputRefusal)):
            # Written for the person: shown as it is.
            message = _unreadable_package_message(
                package_dir, str(exc)[:1].lower() + str(exc)[1:].rstrip(".")
            )
        else:
            session_log.get_session_logger().warning(
                "unfinalize refused: the finalized package failed its check", exc_info=exc
            )
            message = _unreadable_package_message(
                package_dir,
                "it does not pass the finalization check (the details are in the session log)",
            )
        return _UnfinalizeWorkerOutcome(kind="failed", message=message)
    except (
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        yaml.YAMLError,
    ) as exc:
        # A damaged package is worded as such. Anything else is an internal
        # check of the records kept at finalizing, which can fail after the
        # package was moved aside, so nothing is said about what was left.
        damaged = array_store_fault(package_dir) or fault_clause(exc)
        if damaged is not None:
            message = _unreadable_package_message(package_dir, damaged)
        else:
            session_log.get_session_logger().warning(
                "unfinalize stopped by an internal check", exc_info=exc
            )
            message = "an internal check stopped it; the cause is in the log."
        return _UnfinalizeWorkerOutcome(kind="failed", message=message)
    return _UnfinalizeWorkerOutcome(kind="succeeded", value=result)


def _unreadable_package_message(package_dir: Path, fault: str) -> str:
    """One clause: the finalized package cannot be read, and why.

    The package is left as it is. Its location goes to the session log, not
    the line under Finalize, which a full path would fill.
    """

    session_log.get_session_logger().warning(
        f"unfinalize left the finalized package at {package_dir} as it is: {fault}"
    )
    return f"the finalized copy of this image was left as it is because {fault}"


class ExportSection(QWidget):
    """Review the export gate and write the current annotation to disk.

    Identity (sample id, slide id, annotator) and calibration (pixel
    size) live on the loader surface; this section reads them through
    ``SampleLoaderExportPort`` so Save for training surfaces only review
    and export, not duplicated editors.
    """

    export_succeeded = Signal(object)  # FinalizeResult
    # Unfinalize put the finalized annotations back on the canvas, which it
    # does only when the working copy held nothing newer than them.
    unfinalize_restored = Signal()
    annotate_requested = Signal()
    # An Unfinalize started or ended. While one runs, from its confirmation
    # through the wait for a save in progress to its end, the image's drafts
    # are its own and the Save draft and Restore buttons are off.
    unfinalize_pending_changed = Signal()

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        export_root: str | Path,
        workspace_root: str | Path | None = None,
        sample_loader_export_port: SampleLoaderExportPort | None = None,
        mask_coordinator=None,
        working_copy_coord=None,
        working_copy_pending: Callable[[], bool] | None = None,
        pre_finalize_snapshot_provider: Callable[[], WorkingAnnotationSnapshot] | None = None,
        last_exported_sample_id: Callable[[], str | None] | None = None,
        current_export_revision: Callable[[], int] | None = None,
        last_exported_revision: Callable[[], int | None] | None = None,
        last_exported_package_dir: Callable[[], str | Path | None] | None = None,
        last_exported_package_fingerprint: Callable[[], str | None] | None = None,
        package_is_current: Callable[[], bool] | None = None,
        current_fov_identity: Callable[[], str | None] | None = None,
        transient_input_issue: Callable[[], str | None] | None = None,
        confirm_replace: Callable[[PackageReplacementPreview], bool] | None = None,
        create_cilium_mask: Callable[[], None] | None = None,
        activate_workflow_tab: Callable[[WorkflowTab], None] | None = None,
        activate_blocker_entry: Callable[[BlockerEntry], None] | None = None,
        can_activate_workflow_tab: Callable[[WorkflowTab], bool] | None = None,
        set_export_blocker_status: Callable[..., None] | None = None,
        load_preferences: Callable[[], UserPreferences],
        declaration_changed: Callable[[], None] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self.controller = SamplePackageExporter(export_root=export_root)
        self.workspace_root = (
            Path(workspace_root)
            if workspace_root is not None
            else self.controller.export_root.parent
        )
        self._mask_coordinator = mask_coordinator
        self._working_copy_coord = working_copy_coord
        self._working_copy_pending = working_copy_pending or (lambda: False)
        self._finalize_pending = False
        self._finalize_editable_layers: list[tuple[object, bool]] = []
        self._finalize_disabled_tabs: list[tuple[object, int]] = []
        # The rail whose rows are held while Finalize runs, with the dock
        # that owns it; ``None`` when no Finalize is running.
        self._finalize_held_rows: tuple[object, object] | None = None
        self._finalize_disabled_shortcuts: list[QShortcut] = []
        self._finalize_started_at: float | None = None
        self._finalize_action_token = None
        self._pre_finalize_snapshot_provider = pre_finalize_snapshot_provider
        self._last_exported_sample_id = last_exported_sample_id or (
            lambda: (
                self._mask_coordinator.last_exported_sample_id
                if self._mask_coordinator is not None
                else None
            )
        )
        self._current_export_revision = current_export_revision or (
            lambda: (
                self._mask_coordinator.current_export_revision
                if self._mask_coordinator is not None
                else 0
            )
        )
        self._last_exported_revision = last_exported_revision or (
            lambda: (
                self._mask_coordinator.last_exported_revision
                if self._mask_coordinator is not None
                else None
            )
        )
        self._last_exported_package_dir = last_exported_package_dir or (
            lambda: (
                self._mask_coordinator.last_exported_package_dir
                if self._mask_coordinator is not None
                else None
            )
        )
        self._last_exported_package_fingerprint = last_exported_package_fingerprint or (
            lambda: (
                self._mask_coordinator.last_exported_package_fingerprint
                if self._mask_coordinator is not None
                else None
            )
        )
        self._package_is_current_override = package_is_current
        self._current_fov_identity = current_fov_identity or (
            lambda: (
                self._working_copy_coord.current_fov_identity() or self._current_sample_id()
                if self._working_copy_coord is not None
                else self._current_sample_id()
            )
        )
        self._transient_input_issue = transient_input_issue or (
            self._working_copy_coord.transient_block_reason
            if self._working_copy_coord is not None
            else None
        )
        self._confirm_replace = confirm_replace
        self._create_cilium_mask = create_cilium_mask
        self._activate_workflow_tab = activate_workflow_tab
        self._activate_blocker_entry = activate_blocker_entry
        self._can_activate_workflow_tab = can_activate_workflow_tab
        # Called with the footer's short line, and with the reasons in full
        # as a second argument when the line is a shortened form. While the
        # image has no mask there is nothing to save, so the footer is not
        # told what would block a save; the Save surface says there is
        # nothing to save instead.
        footer_status = set_export_blocker_status or (
            lambda _text, _full_text=None: None
        )

        def set_footer_blocker_status(text, full_text=None) -> None:
            if text is not None and not self._has_annotation_surface():
                text, full_text = None, None
            if full_text is None:
                footer_status(text)
            else:
                footer_status(text, full_text)

        self._set_export_blocker_status = set_footer_blocker_status
        self._load_preferences = load_preferences
        self._declaration_changed = declaration_changed or (lambda: None)
        # The loader owns the canonical identity / calibration editors.
        # The dock shell constructs the loader and injects its export
        # port, so Save for training reads identity and calibration through
        # the port without holding a loader reference or duplicating the
        # editors.
        if sample_loader_export_port is None:
            raise ValueError(
                "ExportSection requires a sample_loader_export_port; the "
                "dock shell owns loader construction and injects the port."
            )
        self._sample_loader_export = sample_loader_export_port
        # Paint and data on each mask layer route to one slot: the export
        # gate only cares that the layer changed, not which event fired.
        self._mask_event_names = ("paint", "data")
        self._mask_events = MaskLayerEventSubscription(
            dict.fromkeys(self._mask_event_names, self._on_mask_data_changed)
        )
        self._nucleus_mask_events = MaskLayerEventSubscription(
            dict.fromkeys(self._mask_event_names, self._on_mask_data_changed)
        )
        # The export gate runs a full mask walk per refresh. Routing
        # every identity / batch-metadata keystroke directly into
        # ``refresh_enabled`` makes the loader form feel viscous on
        # samples with megapixel masks. Coalesce text-like loader-port
        # updates through a 150 ms single-shot timer so the gate runs
        # once after typing settles. The numeric pixel-size spinbox
        # already changes value one-step-per-click and stays
        # synchronous.
        self._cached_blocker_report: ExportBlockerReport | None = None
        self._cached_finalize_action_state: ExportFinalizeActionState | None = None
        self._refresh_defer_depth = 0
        self._refresh_requested_while_deferred = False
        self._force_package_validation = False
        self._source_fingerprint_recorded_here = False
        self._source_fingerprint_fov_identity: str | None = None
        self._metadata_refresh_timer = QTimer(self)
        self._metadata_refresh_timer.setSingleShot(True)
        self._metadata_refresh_timer.setInterval(150)
        self._metadata_refresh_timer.timeout.connect(self.refresh_enabled)
        self._sample_loader_export.sample_id_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.slide_id_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.annotator_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.pixel_size_changed.connect(lambda _value: self.refresh_enabled())
        # The optional batch-metadata fields live on the loader form on a
        # different tab and are written into the sample package, so an edit
        # there refreshes what Finalize would write.
        self._sample_loader_export.microscope_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.protocol_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.cell_line_changed.connect(self._schedule_metadata_refresh)
        self._sample_loader_export.acquisition_date_changed.connect(self._schedule_metadata_refresh)
        # The export-input collection (state → typed ExportInputs +
        # integrity walk) and the finalize gate cascade are plain-object
        # collaborators. The collector reads the loader port and the
        # state; the section keeps the few probes that reach the writer
        # or the working-copy coordinator and feeds them in as callables.
        # Both are built before the widgets so the gate-paint and
        # unfinalize refresh that ``_build_ui`` triggers can read current
        # identity through the collector.
        self._inputs_collector = ExportInputsCollector(
            ExportInputsPorts(
                state=self.state,
                sample_loader=self._sample_loader_export,
                target_package_dir=lambda slide_id, sample_id: self.controller.target_package_dir(
                    slide_id, sample_id
                ),
                source_paths_issue=self._source_paths_issue,
                existing_package_source_issue=self._existing_package_source_issue,
                transient_finalization_issue=self._transient_finalization_issue,
            )
        )
        self._finalize_controller = AnnotationExportFinalizeController(
            FinalizeControllerPorts(
                controller=lambda: self.controller,
                workspace_root_provider=lambda: self.workspace_root,
                force_reclassify=self._force_reclassify_for_export,
                current_annotator=self._current_annotator,
                has_unresolved_unassigned_channels=(
                    self._sample_loader_export.has_unresolved_unassigned_channels
                ),
                pixel_size_conflict_unresolved=(
                    self._sample_loader_export.pixel_size_conflict_unresolved
                ),
                all_gates_pass=self._all_gates_pass,
                current_sample_id_is_present=self._current_sample_id_is_present,
                identity_issue=self._identity_issue,
                sample_id_package_folder_issue=self._sample_id_package_folder_issue,
                source_paths_issue=self._source_paths_issue,
                existing_package_source_issue=self._existing_package_source_issue,
                blocked_export_issue=self._blocked_export_issue,
                source_fingerprint_for_finalization=self._source_fingerprint_for_finalization,
                target_package_exists=self._target_package_exists,
                package_is_current=self._package_is_current,
                replacement_preview=self._replacement_preview,
                confirm_replace=self._replacement_confirmed,
                current_pixel_size_um_exact=self._current_pixel_size_um_exact,
                build_section_state=self._build_section_state,
                current_sample_id=self._current_sample_id,
                current_slide_id=self._current_slide_id,
                pre_finalize_snapshot_provider=self._pre_finalize_snapshot_provider,
                current_persistence_key=self._current_persistence_key,
                execute_request=self._execute_finalize_request,
                on_succeeded=self._on_export_succeeded,
            )
        )
        self._build_ui()
        self._blocker_presentation_controller = SaveBlockerPresentationController(
            completeness_label=self.completeness_label,
            disclosure=self.blocker_details_disclosure,
            set_export_blocker_status=self._set_export_blocker_status,
        )
        self.refresh_enabled()

    def _force_reclassify_for_export(self) -> None:
        self._metadata_refresh_timer.stop()
        self._force_package_validation = True
        try:
            self.refresh_enabled()
        finally:
            self._force_package_validation = False

    def _on_export_succeeded(self, result: FinalizeResult) -> None:
        self.state.identity.record_source_fingerprint(
            result.package.source_fingerprint
        )
        self._source_fingerprint_recorded_here = True
        self._source_fingerprint_fov_identity = self._current_fov_identity()
        self.export_succeeded.emit(result)
        self.refresh_enabled()

    def _current_cilium_mask_array(self) -> np.ndarray | None:
        if self.state.layers.mask_layer is None:
            return None
        return np.asarray(self.state.layers.mask_layer.data)

    def _current_nucleus_mask_array(self) -> np.ndarray | None:
        if self.state.layers.nucleus_mask_layer is None:
            return None
        return np.asarray(self.state.layers.nucleus_mask_layer.data)

    def set_workspace_root(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root)

    # Identity / calibration accessors ---------------------------------
    # The canonical reads live on ``ExportInputsCollector``, which holds
    # the loader export port. The section keeps thin forwarders so the
    # gate-paint and write paths read current values without holding a
    # loader reference of their own.

    def _current_sample_id(self) -> str:
        return self._inputs_collector.current_sample_id()

    def _current_sample_id_is_present(self) -> bool:
        return self._inputs_collector.current_sample_id_is_present()

    def _sample_id_package_folder_issue(self) -> str | None:
        return self._inputs_collector.sample_id_package_folder_issue()

    def _current_slide_id(self) -> str:
        return self._inputs_collector.current_slide_id()

    def _current_slide_id_for_package_path(self) -> str:
        return self._inputs_collector.current_slide_id_for_package_path()

    def current_slide_id(self) -> str:
        return self._current_slide_id()

    def current_slide_id_for_package_path(self) -> str:
        return self._current_slide_id_for_package_path()

    def current_target_package_dir_without_io(self) -> Path | None:
        """Return the active package target from owned identity state only."""

        source_fingerprint = self.state.identity.source_fingerprint
        if source_fingerprint is None:
            return None
        try:
            return self.controller.expected_target_package_dir(
                self._current_slide_id_for_package_path(),
                self._current_sample_id(),
                source_fingerprint=str(source_fingerprint),
            )
        except ValueError:
            return None

    def _current_experiment_id(self) -> str | None:
        return self._inputs_collector.current_experiment_id()

    def _current_annotator(self) -> str:
        return self._inputs_collector.current_annotator()

    def _current_pixel_size_um(self) -> float:
        return self._inputs_collector.current_pixel_size_um()

    def _current_pixel_size_um_exact(self) -> float | None:
        return self._inputs_collector.current_pixel_size_um_exact()

    def _current_pixel_size_um_source(self):
        return self._inputs_collector.current_pixel_size_um_source()

    def _current_microscope(self) -> str | None:
        return self._inputs_collector.current_microscope()

    def _current_protocol(self) -> str | None:
        return self._inputs_collector.current_protocol()

    def _current_cell_line(self) -> str | None:
        return self._inputs_collector.current_cell_line()

    def _current_acquisition_date(self) -> str | None:
        return self._inputs_collector.current_acquisition_date()

    def _current_cohort_metadata_slots(self) -> dict[str, MetadataSlot]:
        """Read structured cohort-metadata slots from the loader."""
        return self._inputs_collector.current_cohort_metadata_slots()

    def _current_top_level_metadata_slots(self) -> dict[str, MetadataSlot]:
        """Read structured top-level metadata slots from the loader."""
        return self._inputs_collector.current_top_level_metadata_slots()

    def _build_ui(self) -> None:
        group = SectionGroup("Finalize this image", "", self)
        self.finalize_group = group
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        group.layout().addLayout(form)

        # Says how many cilia an image that nothing blocks would be finalized
        # with. While something blocks it the line is hidden: the blocker
        # rows below name each problem with a button to where it is fixed,
        # and the label's tooltip keeps every reason for the Finalize
        # button's tooltip.
        self.completeness_label = QLabel("", self)
        self.completeness_label.setVisible(False)
        self.completeness_label.setWordWrap(True)
        self.completeness_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.completeness_label)
        self.contested_channel_advisory_banner = InlineBanner("", parent=self)
        self.contested_channel_advisory_banner.setObjectName(
            "contestedChannelAdvisoryBanner"
        )
        self.contested_channel_advisory_banner.setVisible(False)
        # Names each nucleus recorded as the parent of several cilia. A
        # warning only: Finalize stays available, because two cilia on one
        # cell is possible biology and the annotator decides.
        self.several_cilia_per_nucleus_banner = InlineBanner("", parent=self, tier="neutral")
        self.several_cilia_per_nucleus_banner.setObjectName(
            "severalCiliaPerNucleusBanner"
        )
        self.several_cilia_per_nucleus_banner.setVisible(False)

        self.blocker_details_disclosure = SaveBlockerDisclosure(
            activate_workflow_tab=self._activate_workflow_tab,
            activate_blocker_entry=self._activate_blocker_entry,
            can_activate_workflow_tab=self._can_activate_workflow_tab,
            parent=self,
        )
        self.blocker_details_view = self.blocker_details_disclosure.rows_container

        self.export_button = set_button_role(QPushButton(FINALIZE_BUTTON_TEXT, self), "primary")
        self.export_button.clicked.connect(self.finalize_sample_package)
        allow_narrow_width(self.export_button)
        self.export_status_label = QLabel("", self)
        self.export_status_label.setWordWrap(True)
        self.export_status_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.export_status_label)

        self.create_mask_action_row = CreateMaskActionRow(
            target="cilium",
            start_creation=lambda _target: self._action_clicked(),
            message=None,
            parent=self,
        )
        self.create_mask_action_row.hide()
        self.action_button = self.create_mask_action_row.button
        self.action_button.hide()
        allow_narrow_width(self.action_button)

        # Shown only when the cilium mask exists but holds no cilia: the
        # annotator confirms the field of view is a genuine true-negative,
        # which clears the otherwise-hard "cilium mask is empty" gate. Hidden
        # the moment any cilium is present, so it can never be left checked
        # against a populated mask.
        self.confirm_no_cilia_checkbox = QCheckBox(
            "No cilia in this image",
            self,
        )
        self.confirm_no_cilia_checkbox.setObjectName("confirmNoCiliaCheckbox")
        self.confirm_no_cilia_checkbox.setToolTip(
            "Saved as an image confirmed to hold no cilia, not as unfinished work."
        )
        self.confirm_no_cilia_checkbox.toggled.connect(self._on_confirm_no_cilia_toggled)
        self.confirm_no_cilia_checkbox.hide()
        allow_narrow_width(self.confirm_no_cilia_checkbox)

        # Shown only when the image has cilia and a nucleus channel but its
        # nucleus mask is absent or empty: cilia whose cells lie outside the
        # frame. The statement completes the empty nucleus mask and records
        # every cilium as an orphan; drawing a nucleus hides it and withdraws
        # the statement.
        self.confirm_no_nuclei_checkbox = QCheckBox(
            "No nuclei in this image",
            self,
        )
        self.confirm_no_nuclei_checkbox.setObjectName("confirmNoNucleiCheckbox")
        self.confirm_no_nuclei_checkbox.setToolTip(
            "Saved as holding no nuclei, with every cilium recorded as having no parent in frame."
        )
        self.confirm_no_nuclei_checkbox.toggled.connect(self._on_confirm_no_nuclei_toggled)
        self.confirm_no_nuclei_checkbox.hide()
        allow_narrow_width(self.confirm_no_nuclei_checkbox)

        form.addRow(self.completeness_label)
        form.addRow(self.contested_channel_advisory_banner)
        form.addRow(self.several_cilia_per_nucleus_banner)
        form.addRow(self.blocker_details_disclosure)
        form.addRow(self.confirm_no_cilia_checkbox)
        form.addRow(self.confirm_no_nuclei_checkbox)
        # The "Finalization" row reports what a press of Finalize or
        # Unfinalize produced (progress, a failure, a refusal) and is hidden
        # until there is such a result.
        self._export_gate_label_widget = QLabel("Finalization", self)
        form.addRow(self._export_gate_label_widget, self.export_status_label)
        form.addRow(self.create_mask_action_row)
        form.addRow(self.export_button)

        self.unfinalize_button = set_button_role(
            QPushButton(UNFINALIZE_BUTTON_TEXT, self), "secondary"
        )
        self.unfinalize_button.setToolTip(_UNFINALIZE_TOOLTIP)
        self.unfinalize_button.clicked.connect(self._on_unfinalize_clicked)
        allow_narrow_width(self.unfinalize_button)
        form.addRow(self.unfinalize_button)

        self.unfinalize_confirm_text = QLabel("", self)
        self.unfinalize_confirm_text.setWordWrap(True)
        self.unfinalize_confirm_text.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        allow_narrow_width(self.unfinalize_confirm_text)
        form.addRow(self.unfinalize_confirm_text)

        self.unfinalize_confirm_row = QWidget(self)
        unfinalize_confirm_layout = QHBoxLayout(self.unfinalize_confirm_row)
        unfinalize_confirm_layout.setContentsMargins(0, 0, 0, 0)
        self.unfinalize_confirm_button = set_button_role(
            QPushButton("Confirm unfinalize", self.unfinalize_confirm_row),
            "destructive",
        )
        self.unfinalize_confirm_button.clicked.connect(
            self._on_unfinalize_confirm_clicked
        )
        self.unfinalize_cancel_button = set_button_role(
            QPushButton("Cancel", self.unfinalize_confirm_row), "secondary"
        )
        self.unfinalize_cancel_button.clicked.connect(
            self._on_unfinalize_cancel_clicked
        )
        # Equal shares of the row, so Cancel is not squeezed to its text at
        # the narrowest dock width.
        unfinalize_confirm_layout.addWidget(self.unfinalize_confirm_button, 1)
        unfinalize_confirm_layout.addWidget(self.unfinalize_cancel_button, 1)
        allow_narrow_width(self.unfinalize_confirm_row)
        form.addRow(self.unfinalize_confirm_row)

        # Whether the line above Finalize says nothing blocks the image, so a
        # refresh can word it for an image that already has a sample package.
        self._completeness_says_ready = False
        self._unfinalize_stage: UnfinalizeStage = "idle"
        self._unfinalize_pending = False
        self._unfinalize_requested_sample_id: str | None = None
        self._unfinalize_action_token = None
        self._unfinalize_store: RecoveryStore | None = None
        self._refresh_unfinalize_ui()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        annotate_button = set_button_role(QPushButton("Annotate masks", self), "primary")
        annotate_button.clicked.connect(self.annotate_requested.emit)
        # The title and the button that opens Masks say all there is to do.
        self.empty_state_banner = EmptyStateBanner(
            "No annotations to save",
            "",
            (annotate_button,),
            parent=self,
        )
        self.empty_state_banner.reason_label.setVisible(False)
        outer.addWidget(self.empty_state_banner)
        outer.addWidget(group)

    # Lifecycle hooks --------------------------------------------------

    def on_sample_loaded(self) -> None:
        self._disconnect_mask_events()
        self.refresh_enabled()

    def on_schema_selected(self) -> None:
        self._connect_mask_events()
        self.refresh_enabled()

    def set_mask_paint_refresh_deferred(self, deferred: bool) -> None:
        """Let the composed widget debounce paint-driven export refreshes."""
        event_names = ("data",) if deferred else ("paint", "data")
        if event_names == self._mask_event_names:
            return
        self._disconnect_mask_events()
        self._mask_event_names = event_names
        self._mask_events = MaskLayerEventSubscription(
            dict.fromkeys(event_names, self._on_mask_data_changed)
        )
        self._nucleus_mask_events = MaskLayerEventSubscription(
            dict.fromkeys(event_names, self._on_mask_data_changed)
        )
        self._connect_mask_events()

    def _schedule_metadata_refresh(self, *_args) -> None:
        # Reset the single-shot timer on every keystroke; the gate runs
        # once after typing stops.
        self._metadata_refresh_timer.start()

    @contextmanager
    def coalesce_refreshes(self) -> Iterator[None]:
        """Run one export integrity refresh after a compound state load.

        Package hydration updates identity, schema, masks, Save controls, and
        the workflow summary in one synchronous transaction. Each consumer is
        also valid in isolation and requests its own refresh, but repeating the
        full geometry-integrity walk for the same intermediate state makes
        image navigation block unnecessarily.
        """

        self._refresh_defer_depth += 1
        try:
            yield
        finally:
            self._refresh_defer_depth -= 1
            if (
                self._refresh_defer_depth == 0
                and self._refresh_requested_while_deferred
            ):
                self._refresh_requested_while_deferred = False
                self.refresh_enabled()

    def refresh_enabled(self) -> None:
        if self._refresh_defer_depth:
            self._refresh_requested_while_deferred = True
            return
        self._metadata_refresh_timer.stop()
        _sync_overlap_records_for_gate(self.state)
        self._refresh_empty_state_visibility()
        self._refresh_confirm_no_cilia_row()
        self._refresh_confirm_no_nuclei_row()
        # Run the export-blocker classification once per refresh and
        # cache it on the section. ``_refresh_completeness_label`` and
        # ``_all_gates_pass`` both read from this cache so a single
        # refresh drives one collector ``collect_export_inputs`` /
        # ``classify_export_blockers`` walk instead of two.
        self._refresh_export_classification()
        self._refresh_completeness_label()
        self._refresh_contested_channel_advisory()
        self._refresh_several_cilia_per_nucleus_warning()
        can_export = self._all_gates_pass()
        target_package_exists = False
        package_current = False
        if can_export:
            target_package_exists = self._target_package_exists()
            if target_package_exists:
                package_current = self._package_is_current()
        action_state = present_finalize_action(
            can_export=can_export,
            blocker_tooltip=self.completeness_label.toolTip(),
            target_package_exists=target_package_exists,
            package_current=package_current,
        )
        self._apply_finalize_action_state(action_state)
        if can_export and self._completeness_says_ready:
            self._word_ready_line(
                package_exists=target_package_exists,
                package_current=package_current,
            )
        self._refresh_unfinalize_ui()
        if not can_export:
            self._refresh_action_button()
            return

        self.create_mask_action_row.hide()
        self.action_button.hide()

    def _confirm_no_cilia_row_applicable(self) -> bool:
        """Whether the confirm-no-cilia checkbox should be offered.

        True exactly when a cilium-instance primary mask exists but holds no
        cilia, the one state in which the empty-mask gate is what stands
        between the annotator and a finalize, and confirming a true-negative
        is the right resolution. A populated mask, a missing mask, or a
        non-cilium primary schema all hide the row, so the confirmation can
        never be left checked against a field that actually has cilia.
        """

        schema = self.state.schema
        if schema is None or schema.schema_id != CILIUM_INSTANCE.schema_id:
            return False
        if self.state.layers.mask_layer is None:
            return False
        return not self._inputs_collector.cilium_ids_for_export()

    def _refresh_confirm_no_cilia_row(self) -> None:
        applicable = self._confirm_no_cilia_row_applicable()
        # A non-applicable row also clears the flag: if cilia were added after
        # a confirmation, the intent no longer holds and must not linger in
        # state where the autosave or a later finalize could pick it up.
        if not applicable and self.state.confirmed_no_cilia:
            self.state.confirmed_no_cilia = False
        checkbox = self.confirm_no_cilia_checkbox
        # Sync the control to live state without re-entering the toggle slot.
        was_blocked = checkbox.blockSignals(True)
        checkbox.setChecked(bool(self.state.confirmed_no_cilia))
        checkbox.blockSignals(was_blocked)
        checkbox.setVisible(applicable)

    def _on_confirm_no_cilia_toggled(self, checked: bool) -> None:
        if bool(self.state.confirmed_no_cilia) == bool(checked):
            return
        self.state.confirmed_no_cilia = bool(checked)
        # Confirming or retracting a true-negative changes what the package
        # records, so mark the working copy dirty and persist it the same way
        # a mask edit would.
        if self._mask_coordinator is not None:
            self._mask_coordinator.mark_export_affecting_mutation()
        # The true-negative declaration is part of the cohort package consumed
        # by Measure all, not only recovery state. Let the shell materialize it
        # synchronously before another action can read the store.
        self._declaration_changed()
        if self._working_copy_coord is not None:
            self._working_copy_coord.schedule_autosave()
        self.refresh_enabled()

    def _confirm_no_nuclei_row_applicable(self) -> bool:
        """Whether the no-nuclei statement should be offered.

        True exactly when a cilium-instance mask holds cilia, a nucleus
        channel is bound (so the finalize gate asks for a nucleus mask), and
        the nucleus mask is absent or holds no nucleus. Any nucleus on the
        canvas hides the row, so the statement can never stand beside one.
        """

        schema = self.state.schema
        if schema is None or schema.schema_id != CILIUM_INSTANCE.schema_id:
            return False
        if self.state.layers.mask_layer is None:
            return False
        if NUCLEUS_RUNNER_BINDING.required_marker_id not in self.state.channel_marker_ids:
            return False
        if self.state.holds_a_nucleus():
            return False
        return bool(self._inputs_collector.cilium_ids_for_export())

    def _refresh_confirm_no_nuclei_row(self) -> None:
        applicable = self._confirm_no_nuclei_row_applicable()
        # A nucleus drawn after the statement withdraws it, so it never
        # reaches an autosave or a finalize beside a nucleus.
        if not applicable and self.state.confirmed_no_nuclei:
            self.state.confirmed_no_nuclei = False
        checkbox = self.confirm_no_nuclei_checkbox
        was_blocked = checkbox.blockSignals(True)
        checkbox.setChecked(bool(self.state.confirmed_no_nuclei))
        checkbox.blockSignals(was_blocked)
        checkbox.setVisible(applicable)

    def _on_confirm_no_nuclei_toggled(self, checked: bool) -> None:
        if bool(self.state.confirmed_no_nuclei) == bool(checked):
            return
        self.state.confirmed_no_nuclei = bool(checked)
        # The statement changes what the package records (its nucleus status
        # and every cilium's parent record), so it is saved like a mask edit.
        if self._mask_coordinator is not None:
            self._mask_coordinator.mark_export_affecting_mutation()
        self._declaration_changed()
        if self._working_copy_coord is not None:
            self._working_copy_coord.schedule_autosave()
        self.refresh_enabled()

    def _apply_finalize_action_state(
        self,
        state: ExportFinalizeActionState,
    ) -> None:
        self._cached_finalize_action_state = state
        self.export_button.setText(state.button_text)
        self.export_button.setVisible(state.button_visible)
        pending = self._working_copy_pending() or self._finalize_pending
        self.export_button.setEnabled(state.button_enabled and not pending)
        self.export_button.setToolTip(
            "Wait for the draft to finish saving before finalizing this image."
            if pending
            else state.button_tooltip
        )
        if self._finalize_pending:
            # The row says the finalize is running until it ends; a refresh
            # in between does not take that away.
            return
        self.export_status_label.setText(state.status_text)
        self._set_export_gate_row_visible(state.gate_row_visible)

    def refresh_pending_state(self) -> None:
        """Apply only the pending overlay to the cached finalize action."""

        state = self._cached_finalize_action_state
        if state is not None:
            self._apply_finalize_action_state(state)

    def _has_annotation_surface(self) -> bool:
        if self.state.layers.mask_layer is not None:
            return True
        if self.state.layers.nucleus_mask_layer is not None:
            return True
        if self.state.nucleus_object_masks:
            return True
        prediction = self.state.prediction
        for mask in (
            prediction.predicted_cilium_mask,
            prediction.cilium_imported_from_prediction_mask,
            prediction.nucleus_view.predicted_mask,
            prediction.nucleus_view.imported_from_prediction_mask,
        ):
            if mask is not None and bool(np.any(np.asarray(mask) != 0)):
                return True
        return False

    def _refresh_empty_state_visibility(self) -> None:
        has_annotation = self._has_annotation_surface()
        self.empty_state_banner.setVisible(not has_annotation)
        self.finalize_group.setVisible(has_annotation)

    def _set_export_gate_row_visible(self, visible: bool) -> None:
        self._export_gate_label_widget.setVisible(visible)
        self.export_status_label.setVisible(visible)

    def _refresh_action_button(self) -> None:
        # The only Save-tab-resolvable blocker today is "no cilium
        # primary mask"; everything else (sample id, channel roles,
        # placeholder identity) requires a tab switch and is communicated
        # through the Status line alone.
        self._apply_inline_action_state(
            present_inline_create_mask_action(
                can_create_mask=self._create_cilium_mask is not None,
                needs_cilium_primary_mask=self._needs_cilium_primary_mask(),
            )
        )

    def _apply_inline_action_state(
        self,
        state: ExportInlineActionState,
    ) -> None:
        self.action_button.setText(state.text)
        self.action_button.setToolTip(state.tooltip)
        self.create_mask_action_row.setVisible(state.visible)
        self.action_button.setVisible(state.visible)

    def _needs_cilium_primary_mask(self) -> bool:
        if self.state.layers.mask_layer is not None:
            return False
        if not self._current_sample_id_is_present():
            return False
        if self._sample_id_package_folder_issue() is not None:
            return False
        if not self._current_annotator():
            return False
        # The slide id is optional (a blank slide lands the package in a
        # source-fingerprint bucket rather than a slide-named directory), so a
        # slide-less but otherwise-ready sample still offers the inline
        # mask-creation shortcut instead of withholding it until a slide is set.
        if self._current_pixel_size_um_source() is None or self._current_pixel_size_um() <= 0:
            return False
        source_paths_issue = self._source_paths_issue()
        if source_paths_issue is not None:
            return False
        if self._existing_package_source_issue() is not None:
            return False
        if self._transient_finalization_issue() is not None:
            return False
        if (
            self.state.schema is not None
            and self.state.schema.schema_id != CILIUM_INSTANCE.schema_id
        ):
            return False
        if self.state.image_layer is None and not self.state.image_layers:
            return False
        return True

    def _action_clicked(self) -> None:
        if self._create_cilium_mask is not None and self._needs_cilium_primary_mask():
            self._create_cilium_mask()
            self.refresh_enabled()

    def _refresh_unfinalize_ui(self) -> None:
        state = present_unfinalize_action(
            finalized_package_exists=self._target_package_exists(),
            stage=self._unfinalize_stage,
        )
        self._apply_unfinalize_action_state(state)

    def _apply_unfinalize_action_state(
        self, state: ExportUnfinalizeActionState
    ) -> None:
        self.unfinalize_button.setVisible(state.button_visible)
        self.unfinalize_confirm_row.setVisible(state.confirm_row_visible)
        self.unfinalize_confirm_text.setVisible(state.confirm_row_visible)
        self.unfinalize_confirm_text.setText(
            _UNFINALIZE_RUNNING if self._unfinalize_pending else state.confirm_text
        )
        # A control that is not shown is not left able to act: the button is
        # hidden while there is nothing to unfinalize or a confirmation is
        # open, and it says why when asked.
        self.unfinalize_button.setEnabled(state.button_visible)
        self.unfinalize_button.setToolTip(
            _UNFINALIZE_TOOLTIP
            if state.button_visible or state.confirm_row_visible
            else _NO_FINALIZED_PACKAGE
        )
        self._sync_unfinalize_confirm_enabled()

    def _sync_unfinalize_confirm_enabled(self) -> None:
        """Enable the confirm row's buttons only while the row is shown and nothing is running."""

        enabled = not self.unfinalize_confirm_row.isHidden() and not self._unfinalize_pending
        self.unfinalize_confirm_button.setEnabled(enabled)
        self.unfinalize_cancel_button.setEnabled(enabled)

    def _refuse_unfinalize_without_package(self) -> bool:
        """Say that there is nothing to unfinalize, and whether that was so."""

        if self._target_package_exists():
            return False
        self._unfinalize_stage = "idle"
        self._refresh_unfinalize_ui()
        reason = _NO_FINALIZED_PACKAGE[0].lower() + _NO_FINALIZED_PACKAGE[1:]
        self._say_unfinalize_refusal(f"Nothing to unfinalize: {reason}")
        return True

    def _say_unfinalize_refusal(self, text: str) -> None:
        """Write why Unfinalize did nothing on the status line, and show that line.

        The line is hidden while finalizing is blocked, and a refresh sets
        it from the finalize state, so this is called after any refresh. A
        refusal can name a file location, which a label wraps only where
        places to wrap at are put into it.
        """

        self.export_status_label.setText(breakable(text))
        self._set_export_gate_row_visible(True)

    def _on_unfinalize_clicked(self) -> None:
        if self._refuse_unfinalize_without_package():
            return
        self._unfinalize_stage = "confirming_primary"
        self._refresh_unfinalize_ui()

    def _on_unfinalize_cancel_clicked(self) -> None:
        self._unfinalize_stage = "idle"
        self._refresh_unfinalize_ui()

    def is_unfinalize_pending(self) -> bool:
        """Whether an Unfinalize is running, from its confirmation to its end."""

        return self._unfinalize_pending

    def _set_unfinalize_pending(self, pending: bool) -> None:
        changed = self._unfinalize_pending != pending
        self._unfinalize_pending = pending
        if changed:
            self.unfinalize_pending_changed.emit()
        self._sync_unfinalize_confirm_enabled()
        # The two buttons are greyed while it runs; the line above them says
        # why, in place of the question already answered.
        self._refresh_unfinalize_ui()
        if pending:
            self.unfinalize_confirm_button.setToolTip(UNFINALIZE_RUNNING_TOOLTIP)
            self.unfinalize_cancel_button.setToolTip(UNFINALIZE_RUNNING_TOOLTIP)
            return
        self.unfinalize_confirm_button.setToolTip("")
        self.unfinalize_cancel_button.setToolTip("")

    def _on_unfinalize_confirm_clicked(self) -> None:
        if self._unfinalize_pending:
            return
        sample_id = self._current_sample_id()
        if not sample_id:
            return
        if self._refuse_unfinalize_without_package():
            return
        allow_replace_export = self._unfinalize_stage == "confirming_exported"
        slide_id = self._current_slide_id() or None
        coordinator = self._working_copy_coord
        if coordinator is None:
            self._continue_unfinalize(sample_id, slide_id, allow_replace_export)
            return

        self._set_unfinalize_pending(True)
        owner_ref = weakref.ref(self)

        def continue_after_settle() -> None:
            owner = owner_ref()
            if owner is None or not isalive(owner):
                return
            owner._continue_unfinalize(sample_id, slide_id, allow_replace_export)

        coordinator.settle_pending_persistence(continue_after_settle)

    def _continue_unfinalize(
        self,
        sample_id: str,
        slide_id: str | None,
        allow_replace_export: bool,
    ) -> None:
        if sample_id != self._current_sample_id():
            self._set_unfinalize_pending(False)
            self._unfinalize_stage = "idle"
            self.refresh_enabled()
            return
        # Each refusal below is said after the refresh, which would erase it.
        coordinator = self._working_copy_coord
        if coordinator is None:
            self._set_unfinalize_pending(False)
            self._unfinalize_stage = "idle"
            self.refresh_enabled()
            self._say_unfinalize_refusal(
                _unfinalize_failed(
                    "this window has no saved draft open for the image, so nothing was "
                    "changed; open the image again and retry."
                )
            )
            return
        store = coordinator.recovery_store()
        if store is None:
            self._set_unfinalize_pending(False)
            self._unfinalize_stage = "idle"
            self.refresh_enabled()
            self._say_unfinalize_refusal(
                _unfinalize_failed(self._no_recovery_store_reason())
            )
            return
        try:
            action_token = coordinator.begin_exclusive_action("unfinalize")
        except RuntimeError as exc:
            self._set_unfinalize_pending(False)
            self._unfinalize_stage = "idle"
            del exc  # single known cause: an action is still pending
            self.refresh_enabled()
            self._say_unfinalize_refusal(
                _unfinalize_failed(
                    "another save of this image is still running, so nothing was changed; "
                    "try again in a moment."
                )
            )
            return
        package_dir = self._target_package_dir()
        workspace_root = Path(self.workspace_root)
        self._unfinalize_requested_sample_id = sample_id
        self._unfinalize_action_token = action_token
        self._unfinalize_store = store
        self._lock_annotation_edits_for_finalize()
        run_in_background(
            lambda: _execute_unfinalize_worker(
                workspace_root=workspace_root,
                sample_id=sample_id,
                package_dir=package_dir,
                slide_id=slide_id,
                allow_replace_export=allow_replace_export,
                store=store,
            ),
            self._on_unfinalize_worker_finished,
            self._on_unfinalize_worker_failed,
        )

    def _on_unfinalize_worker_finished(
        self,
        outcome: object,
    ) -> None:
        sample_id = self._unfinalize_requested_sample_id
        action_token = self._unfinalize_action_token
        store = self._unfinalize_store
        if not isinstance(outcome, _UnfinalizeWorkerOutcome):
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                _UNFINALIZE_NO_USABLE_RESULT,
                log_message=(
                    "unfinalize background step returned "
                    f"{type(outcome).__name__} instead of an outcome: {outcome!r}"
                ),
            )
            return
        if outcome.kind == "requires_acknowledgment":
            self._release_unfinalize_operation()
            self._unfinalize_stage = "confirming_exported"
            self._refresh_unfinalize_ui()
            return
        if outcome.kind == "failed":
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                outcome.message or _UNFINALIZE_NO_USABLE_RESULT,
                log_message=f"unfinalize refused: {_describe_unfinalize_outcome(outcome)}",
            )
            return
        if outcome.kind != "succeeded" or outcome.value is None:
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                _UNFINALIZE_NO_USABLE_RESULT,
                log_message=(
                    "unfinalize background step gave no usable result: "
                    f"{_describe_unfinalize_outcome(outcome)}"
                ),
            )
            return
        result = outcome.value
        if result.restored_snapshot_path is None:
            # The working copy held edits made after finalizing and keeps
            # them; the canvas already shows them, so nothing is reloaded.
            self._finish_unfinalize_success()
            return
        coordinator = self._working_copy_coord
        if (
            coordinator is None
            or sample_id != self._current_sample_id()
            or not coordinator.exclusive_action_is_current(action_token, store)
        ):
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                _UNFINALIZE_IMAGE_CHANGED,
                carried_out=True,
                log_message=(
                    "unfinalize carried out; the open image changed before the "
                    "restored annotations were shown"
                ),
            )
            return
        # Nothing was edited after finalizing, so Unfinalize made the finalized
        # snapshot the working copy. The layers are reloaded from that
        # generation so the canvas and the working copy name the same one.
        run_in_background(
            lambda: read_working_annotation_snapshot(result.restored_snapshot_path),
            self._on_unfinalize_snapshot_loaded,
            self._on_unfinalize_snapshot_load_failed,
        )

    def _on_unfinalize_snapshot_loaded(self, snapshot: object) -> None:
        coordinator = self._working_copy_coord
        if (
            coordinator is None
            or not isinstance(snapshot, WorkingAnnotationSnapshot)
            or not coordinator.exclusive_action_is_current(
                self._unfinalize_action_token,
                self._unfinalize_store,
            )
        ):
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                _UNFINALIZE_IMAGE_CHANGED,
                carried_out=True,
                log_message=(
                    "unfinalize carried out; the open image changed, or the restored "
                    f"snapshot read back as {type(snapshot).__name__}, before it was shown"
                ),
            )
            return
        if not coordinator.restore_loaded_working_annotation_snapshot(snapshot):
            self._release_unfinalize_operation()
            self._finish_unfinalize_failure(
                "the annotations it restored could not be put on the canvas; open the "
                "image again to see them.",
                carried_out=True,
                log_message=(
                    "unfinalize carried out; the restored snapshot was not applied "
                    "to the canvas"
                ),
            )
            return
        self._finish_unfinalize_success()
        # The canvas holds the finalized annotations again. Applying them
        # raises no edit, so the folder is told here.
        self.unfinalize_restored.emit()

    def _finish_unfinalize_success(self) -> None:
        self._unfinalize_stage = "idle"
        self._release_unfinalize_operation()
        self.refresh_enabled()

    def _on_unfinalize_worker_failed(self, message: str) -> None:
        self._release_unfinalize_operation()
        self._finish_unfinalize_failure(
            message, log_message="unfinalize background step failed"
        )

    def _on_unfinalize_snapshot_load_failed(self, message: str) -> None:
        # The package was already moved back and the working copy made the
        # recovery authority; only reading the restored annotations failed.
        self._release_unfinalize_operation()
        self._finish_unfinalize_failure(
            "the annotations it restored could not be read; open the image again "
            "to see them.",
            carried_out=True,
            log_message=(
                "unfinalize carried out; the restored snapshot could not be read: "
                f"{message}"
            ),
        )

    def _release_unfinalize_operation(self) -> None:
        coordinator = self._working_copy_coord
        action_token = self._unfinalize_action_token
        self._unfinalize_requested_sample_id = None
        self._unfinalize_action_token = None
        self._unfinalize_store = None
        if coordinator is not None:
            coordinator.complete_exclusive_action(action_token)
        self._set_unfinalize_pending(False)
        self._unlock_annotation_edits_after_finalize()

    def _finish_unfinalize_failure(
        self, message: str, *, log_message: str, carried_out: bool = False
    ) -> None:
        # The package on disk cannot be unfinalized (corrupt or otherwise
        # unrecoverable), or it was and the canvas could not be brought in
        # line. Surface the reason inline, ending with a full stop, and return
        # the action to idle rather than letting it crash the slot.
        message = message if message.endswith(".") else f"{message}."

        def said(reason: str) -> str:
            if carried_out:
                return f"Unfinalize was carried out, but {reason}"
            return _unfinalize_failed(reason)

        # ``log_message`` says what happened, for the session log the line
        # points to. No exception is being handled here, so nothing is logged
        # with a traceback.
        session_log.get_session_logger().warning(log_message)
        self._unfinalize_stage = "idle"
        try:
            self.refresh_enabled()
        except _UNREADABLE_PACKAGE:
            # The refresh reads the same package that could not be
            # unfinalized. Whatever it cannot read, the question is taken
            # down and the reason stays on the line.
            session_log.get_session_logger().warning(
                "refresh after a refused unfinalize could not read the package",
                exc_info=True,
            )
            self._refresh_unfinalize_ui()
        # Said after the refresh, which sets the line from the finalize state.
        self._say_unfinalize_refusal(said(message))

    def _target_package_dir(self) -> Path:
        return self.controller.target_package_dir(
            self._current_slide_id_for_package_path(),
            self._current_sample_id(),
        )

    def _target_package_exists(self) -> bool:
        try:
            target = self._target_package_dir()
        except ValueError:
            return False
        if not target.exists():
            return False
        if not target.is_dir():
            return True
        return any(target.iterdir())

    def _package_is_current(self) -> bool:
        if self._package_is_current_override is not None:
            return bool(self._package_is_current_override())
        return (
            self._last_exported_revision() == self._current_export_revision()
            and self._active_package_matches_last_export()
        )

    def _active_package_matches_last_export(self) -> bool:
        if self._mask_coordinator is not None:
            return self._mask_coordinator.active_package_matches_last_export()
        current_sample_id = self._current_sample_id()
        package_dir = self._last_exported_package_dir()
        package_fingerprint = self._last_exported_package_fingerprint()
        if (
            self._last_exported_sample_id() != current_sample_id
            or package_dir is None
            or package_fingerprint is None
        ):
            return False
        active_dir = self.current_target_package_dir_without_io()
        if active_dir is None:
            return False
        return _lexical_path_key(package_dir) == _lexical_path_key(active_dir)

    def _all_gates_pass(self) -> bool:
        # The cached report is built once per ``refresh_enabled`` tick
        # from the same inputs the completeness label renders, so the
        # export gate consults the cache instead of walking the mask
        # for a second classification pass per keystroke. The two
        # early-return cases (sample id missing, identity issue) carry
        # ``None`` in the cache; mirror those gates inline so the cache
        # contract stays "no report → no export" without re-deriving
        # the policy-side checks.
        if not self._current_sample_id_is_present():
            return False
        if self._identity_issue() is not None:
            return False
        report = self._cached_blocker_report
        if report is None:
            return False
        return not report.is_blocked()

    def _blocked_export_issue(self) -> str | None:
        """Return a concrete blocker message for direct export callers."""

        report = self._cached_blocker_report
        if report is None or not report.blockers:
            return None
        stale_parent = next(
            (entry.message for entry in report.blockers if "stale parent link" in entry.message),
            None,
        )
        if stale_parent is not None:
            return stale_parent
        return report.blockers[0].message

    def _connect_mask_events(self) -> None:
        self._mask_events.connect(self.state.layers.mask_layer)
        self._nucleus_mask_events.connect(self.state.layers.nucleus_mask_layer)

    def _disconnect_mask_events(self) -> None:
        self._mask_events.disconnect()
        self._nucleus_mask_events.disconnect()

    def _on_mask_data_changed(self, _event=None) -> None:
        self.refresh_enabled()

    def _refresh_export_classification(self) -> None:
        """Compute and cache the current export-blocker report.

        Short-circuits when the section cannot meaningfully classify
        (sample id missing, identity issue); the caching contract is
        that ``_cached_blocker_report is None`` means "no report
        available: fall back to the early-return display text".
        Otherwise the cache holds the same re-woven report the
        completeness label and details panel render, and the export
        gate consults ``report.is_blocked()`` instead of recomputing.
        """

        if not self._current_sample_id_is_present():
            self._cached_blocker_report = None
            return
        if self._identity_issue() is not None:
            self._cached_blocker_report = None
            return

        bundle = self._inputs_collector.collect_export_inputs()
        inputs, prepend_extras, append_extras = bundle
        report = classify_export_blockers(inputs)

        # Present identity and source findings before per-object corrections.
        def _of(cat: BlockerCategory) -> tuple[BlockerEntry, ...]:
            return tuple(e for e in report.blockers if e.category == cat)

        self._cached_blocker_report = ExportBlockerReport(
            blockers=(
                _of(BlockerCategory.IDENTITY)
                + _of(BlockerCategory.SOURCE)
                + _of(BlockerCategory.LEGACY_UNATTESTED_PROVENANCE)
                + tuple(prepend_extras)
                + _of(BlockerCategory.CHANNEL_MARKERS)
                + _of(BlockerCategory.PARENT_LINKS)
                + _of(BlockerCategory.BASAL_BODY)
                + _of(BlockerCategory.CILIUM_GEOMETRY)
                + _of(BlockerCategory.MEASUREMENT_PROFILE)
                + tuple(append_extras)
            )
        )

    def _refresh_completeness_label(self) -> None:
        # Reset the details panel up front; the early-return paths
        # (sample id missing, identity issue) do not flow through
        # ``_set_blocker_report``, so a stale grouped panel from a
        # prior refresh would otherwise linger.
        self._refresh_blocker_details_panel(ExportBlockerReport(blockers=()))
        self._completeness_says_ready = False
        if not self._current_sample_id_is_present():
            self._show_identity_blocker(_SAMPLE_ID_REQUIRED_MESSAGE)
            self._set_export_blocker_status(None)
            return
        identity_issue = self._identity_issue()
        if identity_issue is not None:
            self._show_identity_blocker(identity_issue)
            self._set_export_blocker_status(identity_issue)
            return

        report = self._cached_blocker_report
        if report is None or not report.is_blocked():
            self._word_ready_line(package_exists=False, package_current=False)
            self._completeness_says_ready = True
            self._set_export_blocker_status(None)
            return
        self._set_blocker_report(report)

    def _show_identity_blocker(self, message: str) -> None:
        """Show a missing sample ID or annotator as one blocker row.

        The row's button opens Load images, where the sample ID, slide ID
        and annotator of the open image are entered.
        """

        self.completeness_label.setText("")
        self.completeness_label.setVisible(False)
        self.completeness_label.setToolTip(message)
        if not self._has_annotation_surface():
            # Without masks the finalize group, rows included, is hidden
            # behind the empty-state banner; there is nothing to list.
            return
        self._refresh_blocker_details_panel(
            ExportBlockerReport(
                blockers=(
                    BlockerEntry(
                        message=message,
                        category=BlockerCategory.IDENTITY,
                        target_tab=WorkflowTab.LOAD,
                    ),
                )
            )
        )

    def _word_ready_line(self, *, package_exists: bool, package_current: bool) -> None:
        """Word the line above Finalize for an image nothing blocks.

        An image whose sample package already holds its current masks is
        said to be finalized, not ready to finalize.
        """

        count = len(self._inputs_collector.cilium_ids_for_export())
        noun = "cilium" if count == 1 else "cilia"
        if package_exists and package_current:
            text = f"Finalized with {count} {noun}."
        elif package_exists:
            text = f"Changed since finalized: {count} {noun}."
        else:
            text = f"Ready to finalize: {count} {noun}."
        self.completeness_label.setText(text)
        self.completeness_label.setToolTip(text)
        self.completeness_label.setVisible(True)

    def _cilium_ids_for_export(self, mask: np.ndarray | None = None) -> set[int]:
        return self._inputs_collector.cilium_ids_for_export(mask)

    def _cilium_geometry_findings(self, *, mask: np.ndarray, cilium_ids: set[int] | None = None):
        pixel_size_um = self._inputs_collector.resolved_pixel_size_um()
        if pixel_size_um is None:
            # Geometry is judged at the image's pixel size; without one the
            # missing pixel size is what blocks the image.
            return ()
        return self._inputs_collector.scanner.cilium_geometry_findings(
            mask=mask,
            cilium_ids=cilium_ids,
            pixel_size_um=pixel_size_um,
        )

    def _set_blocker_report(self, report: ExportBlockerReport) -> None:
        self._blocker_presentation_controller.set_report(report)

    def _refresh_blocker_details_panel(self, report: ExportBlockerReport) -> None:
        self._blocker_presentation_controller.refresh_details_panel(report)


    def _refresh_contested_channel_advisory(self) -> None:
        """Confirm the channels the user marked "not measured".

        A contested channel the user has not yet confronted hard-blocks
        export through the channel-marker gate (the user must identify it or
        mark it not measured in Load images). Once marked not measured it no
        longer blocks; this banner then confirms, at the finalize surface,
        that the channel will be saved as unidentified, so the deliberate
        choice is visible at the last step before export rather than only in
        the dropdown in Load images.
        """

        banner = self.contested_channel_advisory_banner
        names = tuple(
            self._sample_loader_export.acknowledged_unidentified_channel_filenames()
        )
        if not names:
            banner.setText("")
            banner.setToolTip("")
            banner.setVisible(False)
            return
        count = len(names)
        noun = "channel" if count == 1 else "channels"
        banner.setText(
            f"{count} {noun} will be saved as not measured"
        )
        banner.setToolTip(some_names(names, shown=_CHANNELS_NAMED))
        banner.setVisible(True)

    def _refresh_several_cilia_per_nucleus_warning(self) -> None:
        """Warn, before Finalize, of a nucleus the package would give several cilia.

        Reads the parent records the package will carry and the object type
        it will declare; a multiciliated declaration expects several cilia
        per nucleus and shows nothing.
        """

        banner = self.several_cilia_per_nucleus_banner
        warning = None
        if self.state.layers.mask_layer is not None:
            scanner = self._inputs_collector.scanner
            cilium_ids = scanner.cilium_ids_for_export()
            # A record for a cilium no longer in the mask is reported as a
            # stale link by the integrity walk and is not counted here.
            warning = several_cilia_on_one_nucleus_warning(
                (
                    link
                    for cilium_id, link in scanner.parent_links_as_recorded(
                        cilium_ids
                    ).items()
                    if cilium_id in cilium_ids
                ),
                self._declared_object_cardinality(),
            )
        if warning is None:
            banner.setText("")
            banner.setVisible(False)
            return
        banner.setText(warning)
        banner.setVisible(True)

    def _identity_issue(self) -> str | None:
        return self._sample_loader_export.current_identity_issue()

    def _source_paths_issue(self) -> str | None:
        if self.state.identity.source_fingerprint is not None:
            return None
        source_paths = tuple(self.state.identity.source_paths or ())
        if not source_paths:
            return "source image paths missing (Load images tab)"
        for raw_path in source_paths:
            path = Path(raw_path)
            if not path.exists():
                return f"source image path missing: {path} (Load images tab)"
            if not path.is_file():
                return f"source image path is not a file: {path} (Load images tab)"
        return None

    def _transient_finalization_issue(self) -> str | None:
        if self._transient_input_issue is None:
            return None
        issue = self._transient_input_issue()
        if issue is None:
            return None
        return issue.replace("saving a draft", "finalizing this image")

    def finalize_sample_package(self) -> None:
        if self._working_copy_pending() or self._finalize_pending:
            self.export_status_label.setText(
                "Finalize waits for the draft to finish saving."
            )
            self._set_export_gate_row_visible(True)
            return
        logger = session_log.get_session_logger()
        logger.info("finalize-clicked begin")
        self._finalize_pending = True
        self._finalize_started_at = perf_counter()
        self._lock_annotation_edits_for_finalize()
        self.export_button.setEnabled(False)
        self.export_status_label.setText("Finalizing…")
        self._set_export_gate_row_visible(True)
        # Finalization capture must be pure after the persistence coordinator
        # chooses its generation key. These synchronizations can mark the
        # working copy dirty, so complete them before requesting that key.
        try:
            self._force_reclassify_for_export()
            # The proximity rule runs before every export, whether or not a
            # mask changed since it last ran: a machine link read from
            # storage is held to the distance limit and object type in
            # force, as ``ciliascope link`` holds it.
            self._mask_coordinator.reset_prediction_cache()
            self._mask_coordinator.maybe_auto_bootstrap_parent_links()
            _sync_overlap_records_for_export(self.state)
        except Exception as exc:
            self._finish_finalize_exception(exc)
            return
        if self._working_copy_coord is None:
            self._finish_finalize_failure(
                "Finalize failed: reopen this image and try again."
            )
            return
        QTimer.singleShot(0, self._request_finalize_after_sync)

    def _request_finalize_after_sync(self) -> None:
        if not self._finalize_pending:
            return
        if self._working_copy_coord is None:
            self._finish_finalize_failure(
                "Finalize failed: reopen this image and try again."
            )
            return
        try:
            self._working_copy_coord.request_finalize(
                self._capture_finalize_request,
                self._on_finalize_generation_ready
            )
        except Exception as exc:  # capture and coordination remain on the UI thread
            self._finish_finalize_exception(exc)

    def _lock_annotation_edits_for_finalize(self) -> None:
        self._finalize_editable_layers = []
        self._finalize_disabled_tabs = []
        self._finalize_disabled_shortcuts = []
        for layer in (
            self.state.layers.mask_layer,
            self.state.layers.nucleus_mask_layer,
        ):
            if layer is None or not hasattr(layer, "editable"):
                continue
            editable = bool(layer.editable)
            self._finalize_editable_layers.append((layer, editable))
            layer.editable = False
        ancestor = self.parent()
        while ancestor is not None and not hasattr(ancestor, "workflow_tabs"):
            ancestor = ancestor.parent()
        tabs = None if ancestor is None else ancestor.workflow_tabs
        if tabs is not None and hasattr(tabs, "holdRows"):
            # The dock's rail holds its rows itself: a refresh of the rows
            # from their preconditions while Finalize runs (the folder write
            # landing does one) then cannot open any of them again.
            tabs.holdRows(tabs.currentIndex())
            self._finalize_held_rows = (tabs, ancestor)
        elif tabs is not None:
            current = tabs.currentIndex()
            for index in range(tabs.count()):
                if index == current or not tabs.isTabEnabled(index):
                    continue
                self._finalize_disabled_tabs.append((tabs, index))
                tabs.setTabEnabled(index, False)
        if ancestor is not None:
            for shortcut in ancestor.findChildren(QShortcut):
                if shortcut.isEnabled():
                    self._finalize_disabled_shortcuts.append(shortcut)
                    shortcut.setEnabled(False)

    def _unlock_annotation_edits_after_finalize(self) -> None:
        for layer, editable in self._finalize_editable_layers:
            try:
                layer.editable = editable
            except RuntimeError:
                pass
        self._finalize_editable_layers = []
        for tabs, index in self._finalize_disabled_tabs:
            try:
                tabs.setTabEnabled(index, True)
            except RuntimeError:
                pass
        self._finalize_disabled_tabs = []
        held_rows, self._finalize_held_rows = self._finalize_held_rows, None
        if held_rows is not None:
            tabs, owner = held_rows
            try:
                tabs.releaseRows()
                # The rows take what their preconditions say at this moment,
                # which Finalize itself can have changed.
                refresh = getattr(owner, "refresh_section_preconditions", None)
                if refresh is not None:
                    refresh()
            except RuntimeError:
                pass
        for shortcut in self._finalize_disabled_shortcuts:
            try:
                shortcut.setEnabled(True)
            except RuntimeError:
                pass
        self._finalize_disabled_shortcuts = []

    def _capture_finalize_request(self, key, action_token) -> FinalizeRequest:
        snapshot = detach_snapshot_for_memory(
            self._working_copy_coord.build_snapshot()
        )
        pixel_size_exact = self._current_pixel_size_um_exact()
        if pixel_size_exact is None:
            raise FinalizeRefused("set the pixel size (Load images tab)")
        section_state = self._build_section_state(
            pixel_size_exact=pixel_size_exact,
            source_fingerprint=snapshot.source_fingerprint,
            synchronize_for_export=False,
        )
        if snapshot.cilium_mask is None:
            raise FinalizeRefused("draw or find a cilium mask (Masks tab)")
        if snapshot.annotator and snapshot.annotator != section_state.annotator:
            # The masks are a restored working copy's, unchanged: the package
            # records the annotator who drew them, with the origin that copy
            # recorded for the name, not the person at the dock.
            origin = snapshot.identity_sources.get("annotator")
            slots = dict(section_state.top_level_metadata_slots)
            slots["annotator"] = MetadataSlot(
                snapshot.annotator,
                None if origin is None else origin.source,
                None if origin is None else origin.source_recipe_id,
            )
            section_state = replace(
                section_state,
                annotator=snapshot.annotator,
                top_level_metadata_slots=slots,
            )
        section_state = replace(
            section_state,
            channel_layers=(ChannelLayerSnapshot(data=snapshot.image),),
            cilium_mask_data=snapshot.cilium_mask,
            cilium_object_masks=dict(snapshot.cilium_object_masks) or None,
            nucleus_object_masks=dict(snapshot.nucleus_object_masks) or None,
        )
        waiting_duration_s = (
            0.0
            if self._finalize_started_at is None
            else perf_counter() - self._finalize_started_at
        )
        return self._finalize_controller.prepare_request(
            key=key,
            action_token=action_token,
            snapshot=snapshot,
            waiting_duration_s=waiting_duration_s,
            section_state=section_state,
            reclassify=False,
        )

    def _on_finalize_generation_ready(
        self,
        succeeded,
        request,
    ) -> None:
        if not succeeded or not isinstance(request, FinalizeRequest):
            declined = self._working_copy_coord.finalize_capture_error()
            if declined is not None:
                # The capture raised before anything was written: a package
                # already current or a replacement the person cancelled is
                # said as such, anything else in plain words, its details in
                # the session log.
                if isinstance(declined, (FinalizeDeclined, ReplacementArchiveUnresolvedError)):
                    self._finish_finalize_exception(declined)
                else:
                    self._finish_finalize_failure(
                        user_facing_failure("Finalize", declined), log=False
                    )
                return
            issue = self._working_copy_coord.last_persistence_error()
            self._finish_finalize_failure(
                f"Finalize failed: {issue or 'the draft could not be saved.'}"
            )
            return
        self._finalize_action_token = request.action_token
        store = self._working_copy_coord.recovery_store()
        if store is None:
            self._finish_finalize_failure(
                f"Finalize failed: {self._no_recovery_store_reason()}"
            )
            return
        run_in_background(
            lambda: finalize_with_recovery(request, store),
            self._on_finalize_worker_succeeded,
            self._finish_finalize_worker_failure,
        )

    def _finish_finalize_worker_failure(self, message: str) -> None:
        self._finish_finalize_failure(f"Finalize failed: {message}")

    def _on_finalize_worker_succeeded(self, value: object) -> None:
        if not isinstance(value, FinalizeResult):
            self._finish_finalize_failure(
                "Finalize failed: it stopped without a result; the cause is in the log."
            )
            return
        if not self._working_copy_coord.finalize_result_is_current(
            value.key,
            value.action_token,
        ):
            self._finish_finalize_failure(
                "Finalize cancelled: you opened another image."
            )
            return
        self._finalize_pending = False
        self._working_copy_coord.complete_finalize(value.action_token)
        self._finalize_action_token = None
        self._finalize_started_at = None
        self._unlock_annotation_edits_after_finalize()
        self._on_export_succeeded(value)
        session_log.get_session_logger().info(
            "finalize-clicked end outcome=finalize "
            f"status={self.export_status_label.text()!r}"
        )

    def _finish_finalize_exception(self, exc: Exception) -> None:
        if isinstance(exc, FinalizeDeclined):
            # An expected outcome (the package is already current, the
            # person cancelled replacing it), shown as a status, not logged
            # as a failure.
            self._finish_finalize_failure(exc.status, log=False)
            return
        if isinstance(exc, ReplacementArchiveUnresolvedError):
            self._finish_finalize_failure(
                refusal_or_failure("Finalize", exc, authored=(ReplacementArchiveUnresolvedError,))
            )
            return
        # Any other failure is said in plain words; ``user_facing_failure``
        # puts the exception and its traceback in the session log.
        self._finish_finalize_failure(user_facing_failure("Finalize", exc), log=False)

    def _finish_finalize_failure(self, message: str, *, log: bool = True) -> None:
        self._finalize_pending = False
        if self._working_copy_coord is not None:
            self._working_copy_coord.complete_finalize(self._finalize_action_token)
        self._finalize_action_token = None
        self._finalize_started_at = None
        self._unlock_annotation_edits_after_finalize()
        try:
            self.refresh_enabled()
            state = self._cached_finalize_action_state
            if state is not None:
                # Pending saved-draft updates reuse the cached action state,
                # including the reason finalization declined this image.
                self._apply_finalize_action_state(
                    replace(state, status_text=str(message), gate_row_visible=bool(message))
                )
            else:
                self.export_status_label.setText(str(message))
                self._set_export_gate_row_visible(bool(message))
        except RuntimeError:
            return
        if log:
            session_log.get_session_logger().error(str(message))
        session_log.get_session_logger().info(
            "finalize-clicked end outcome=failed "
            f"status={self.export_status_label.text()!r}"
        )

    def _typed_export_block(self) -> CiliaScopeError | None:
        return self._finalize_controller.typed_export_block()

    def export(self) -> SamplePackage:
        return self._finalize_controller.export()

    def _no_recovery_store_reason(self) -> str:
        """Why the loaded image has no recovery store to finalize or unfinalize through.

        The working-copy coordinator's own reason when it refused the store
        (a working copy CiliaML wrote, a lock held elsewhere), so the person
        reads the cause; the general statement when it recorded none.
        """

        coordinator = self._working_copy_coord
        reason = (
            coordinator.recovery_ownership_block_reason()
            if coordinator is not None
            else None
        )
        if not reason:
            return (
                "this window has no saved draft open for the image, so nothing was "
                "changed; open the image again and retry."
            )
        # The working copy's reasons are whole sentences for the footer; after
        # "failed: " the first word is in lower case unless it is a name.
        if not reason.startswith("CiliaML"):
            reason = reason[:1].lower() + reason[1:]
        return reason if reason.endswith(".") else f"{reason}."

    def _current_persistence_key(self) -> PersistenceKey:
        """The state of the open image a snapshot taken now is of.

        With the dock's working-copy coordinator, its source epoch and edit
        generation, the same name its own snapshots of that state carry in
        the store the finalization writes to. Without one the finalization
        opens a store of its own for this one transaction
        (:meth:`_execute_finalize_request`), in which this snapshot is the
        only one written, so the first state of the first epoch names it.
        """

        if self._working_copy_coord is not None:
            return self._working_copy_coord.current_persistence_key()
        return PersistenceKey(0, 0)

    def _execute_finalize_request(self, request: FinalizeRequest) -> FinalizeResult:
        coordinator = self._working_copy_coord
        if coordinator is not None:
            store = coordinator.recovery_store()
            if store is None:
                raise RuntimeError(self._no_recovery_store_reason())
            return finalize_with_recovery(request, store)

        # ``export()`` is the synchronous public entry point used by notebooks
        # and other headless callers that intentionally construct this section
        # without the dock's long-lived working-copy coordinator. Its source
        # epoch lasts for this one transaction, so acquire the same OS-held
        # lock and fenced store for the complete operation instead of falling
        # back to the unrecoverable package writer.
        identity = source_identity_for_paths(
            request.snapshot.source_paths,
            fov_identity=self._current_fov_identity(),
        )
        if identity.source_fingerprint != request.snapshot.source_fingerprint:
            raise ValueError(
                "finalize snapshot source identity changed before recovery ownership"
            )
        with acquire_recovery_stores(
            request.destination.workspace_root,
            (identity,),
        ) as stores:
            return finalize_with_recovery(request, stores[0])

    def _source_fingerprint_for_finalization(self) -> str:
        if self._working_copy_coord is not None:
            return self._working_copy_coord.current_source_fingerprint()
        # A fresh TIFF load leaves ``state.identity.source_fingerprint``
        # unset: only the snapshot-restore and package-reopen paths populate
        # it. The first export of a fresh load is where the source-bytes
        # identity is computed, so the fallback below derives it from
        # ``state.identity.source_paths`` on demand.
        source_fingerprint = self.state.identity.source_fingerprint
        if source_fingerprint is not None:
            return str(source_fingerprint)
        source_paths = tuple(self.state.identity.source_paths or ())
        if not source_paths:
            raise ValueError("source paths are required for finalization")
        return source_fingerprint_for_paths(
            {f"source_{index}": path for index, path in enumerate(source_paths)},
            fov_identity=self._current_fov_identity(),
        )

    def _existing_package_source_issue(self) -> ExistingPackageValidity | None:
        # Refuse to silently overwrite a finalized package already at this
        # slide/sample id. The core classifier separates the three cases
        # (a different image already finalized here, the active image's own
        # fingerprint being unreadable, and the directory not holding a
        # valid finalized package) into legible, action-naming reasons.
        # The lenient manifest read avoids the full validator (which
        # rejects packages written by older schemas) so a different image's
        # package surfaces as a collision, not an opaque "invalid". The
        # disk I/O stays section-owned through the callables below; raw
        # exception text is logged, never shown to the user.
        if not self._target_package_exists():
            return None
        # ``_target_package_exists`` already computed the target directory and
        # returned False on any path error, so this resolves cleanly here.
        target = self._target_package_dir()

        def _read_existing_fingerprint() -> str | None:
            try:
                return read_source_fingerprint_lenient(target)
            except _UNREADABLE_PACKAGE:
                # Not a readable package manifest; defer to the validator
                # path so the "not a valid package" case is reported.
                return None

        def _validate_package() -> None:
            validate_finalized_sample_package(target)

        def _validation_cache_is_current() -> bool:
            if self._force_package_validation:
                return False
            return self._active_package_matches_last_export()

        def _ciliaml_package_replaceable() -> bool | None:
            from ciliascope.io.workspace.ciliaml_workspace import (
                is_ciliaml_package,
                package_carries_ciliaml_identity,
            )

            if not package_carries_ciliaml_identity(target):
                return None
            return not is_ciliaml_package(target)

        return classify_existing_finalized_package(
            target_exists=True,
            read_existing_fingerprint=_read_existing_fingerprint,
            current_source_matches_fingerprint=self._current_source_matches_finalized_fingerprint,
            validate_package=_validate_package,
            logger=session_log.get_session_logger(),
            validation_cache_is_current=_validation_cache_is_current,
            ciliaml_package_replaceable=_ciliaml_package_replaceable,
        )

    def _current_source_matches_finalized_fingerprint(self, stored_fingerprint: str) -> bool:
        """Whether the active image is the source behind ``stored_fingerprint``.

        The active sample's fingerprint, if already resolved onto state, is
        compared first so re-finalizing the very package that was reopened is a
        plain string match. Otherwise the live source paths are re-hashed and
        must produce the stored fingerprint. Raises when no source paths are
        available: the
        "current fingerprint unreadable" case the classifier reports.
        """

        cached = self.state.identity.source_fingerprint
        cached_fov_is_current = (
            not self._source_fingerprint_recorded_here
            or self._source_fingerprint_fov_identity == self._current_fov_identity()
        )
        if (
            cached is not None
            and str(cached) == stored_fingerprint
            and cached_fov_is_current
        ):
            return True
        source_paths = tuple(self.state.identity.source_paths or ())
        if not source_paths:
            raise ValueError("source paths are required for finalization")
        return source_paths_match_fingerprint(
            stored_fingerprint,
            {f"source_{index}": path for index, path in enumerate(source_paths)},
            fov_identity=self._current_fov_identity(),
        )


    def _declared_object_cardinality(self) -> ObjectCardinality:
        """Read the package declaration, or the authoring preference for raw data.

        A reopened package already records the biological relationship under
        which its links were authored. A different machine preference must not
        silently rewrite that record. Raw images have no package declaration,
        so they continue to read the live Settings value on demand.
        """

        loaded = getattr(self.state, "object_cardinality", None)
        if loaded is not None:
            return loaded

        return object_cardinality_for_multiciliated(
            self._load_preferences().allow_multiple_cilia_per_nucleus
        )

    def _replacement_preview(self) -> PackageReplacementPreview:
        sample_id = self._current_sample_id()
        active_package_dir = self._target_package_dir()
        slide_for_path = self._current_slide_id_for_package_path()
        source_fingerprint: str | None = None
        if not slide_for_path.strip():
            # A slide-less package lives in a source-fingerprint bucket; read
            # the fingerprint back from the package being replaced so the
            # archive entry lands in the matching bucket. Without a readable
            # fingerprint the bucket (and so the archive location for the
            # replaced copy) cannot be determined; surface that as a typed
            # blocker here rather than passing None into the archive locator,
            # which would re-impose the same requirement as an opaque deep
            # ValueError that crashes the Finalize slot.
            from ciliascope.io.package.finalization_records import read_source_fingerprint_lenient
            from ciliascope.io.workspace.ciliaml_workspace import (
                package_carries_ciliaml_identity,
            )

            try:
                if package_carries_ciliaml_identity(active_package_dir):
                    # Not read; it lies in the bucket of the open image's
                    # fingerprint, which is how its folder was found.
                    source_fingerprint = self._source_fingerprint_for_finalization()
                else:
                    source_fingerprint = read_source_fingerprint_lenient(active_package_dir)
            except _UNREADABLE_PACKAGE as exc:
                raise ReplacementArchiveUnresolvedError(
                    "The finalized copy of this image is damaged. Delete its folder "
                    "to finalize again."
                ) from exc
        replacement_timestamp, archive_entry_dir = self.controller.target_replacement_archive_entry(
            slide_for_path,
            sample_id,
            source_fingerprint=source_fingerprint,
        )
        active_modified_time = None
        try:
            active_modified_time = datetime.fromtimestamp(
                active_package_dir.stat().st_mtime,
                tz=UTC,
            )
        except OSError:
            active_modified_time = None
        return PackageReplacementPreview(
            sample_id=sample_id,
            active_package_dir=active_package_dir,
            archive_entry_dir=archive_entry_dir,
            archived_package_dir=archive_entry_dir / "package",
            active_modified_time=active_modified_time,
            replacement_timestamp=replacement_timestamp,
        )

    def _replacement_confirmed(self, preview: PackageReplacementPreview) -> bool:
        if self._confirm_replace is not None:
            return bool(self._confirm_replace(preview))
        answer = QMessageBox.question(
            self,
            "Update",
            "Replace the finalized version of this image? The old one is kept as a backup.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _build_section_state(
        self,
        *,
        pixel_size_exact: float,
        source_fingerprint: str,
        synchronize_for_export: bool = True,
    ) -> SectionState:
        """Collect the section's current state into a frozen snapshot.

        Gathers companion masks (workflow, predicted, aligned imported),
        export-eligible parent links and basal-body annotations, the
        sorted nucleus-object set, the nucleus-object mask map, the
        full channel-layer set as ChannelLayerSnapshots, plus the
        identity / pixel-size / cohort metadata the manifest carries.
        The cilium-instance mask is the primary mask passed to the
        manifest under its own field; the dict carries only the
        companions.
        """

        # Flush the object masks to the deterministic lowest-id-wins
        # projection before the companion layers are read, so the
        # serialized integer projection matches the carried masks even
        # if a deferred edit-time derive has not yet run.
        if synchronize_for_export:
            _sync_overlap_records_for_export(self.state)

        companion_masks: dict[str, tuple[np.ndarray, str]] | None = None
        imported_prediction_sources = {}
        for role in list_companion_roles():
            if not role.allows("mask"):
                continue
            layer = self._resolve_mask_layer_for_role(role.role_id)
            if layer is None:
                continue
            if companion_masks is None:
                companion_masks = {}
            companion_masks[role.role_id] = (
                np.asarray(layer.data),
                role.schema_id,
            )
        if self.state.prediction.predicted_nucleus_mask is not None:
            if companion_masks is None:
                companion_masks = {}
            companion_masks["nucleus_predicted"] = (
                np.asarray(self.state.prediction.predicted_nucleus_mask),
                NUCLEUS_INSTANCE.schema_id,
            )
        if self.state.prediction.predicted_cilium_mask is not None:
            if companion_masks is None:
                companion_masks = {}
            companion_masks["cilium_predicted"] = (
                np.asarray(self.state.prediction.predicted_cilium_mask),
                CILIUM_INSTANCE.schema_id,
            )
        if self.state.prediction.nucleus_imported_from_prediction_mask is not None and np.any(
            self.state.prediction.nucleus_imported_from_prediction_mask != 0
        ):
            if companion_masks is None:
                companion_masks = {}
            companion_masks["nucleus_imported_from_prediction"] = (
                self._aligned_imported_mask_for_export("nucleus"),
                NUCLEUS_INSTANCE.schema_id,
            )
            source = self.state.prediction.nucleus_imported_from_prediction_source
            if source is not None:
                imported_prediction_sources["nucleus_imported_from_prediction"] = source
        if (
            self.state.prediction.cilium_imported_from_prediction_preserves_on_rerun
            and self.state.prediction.cilium_imported_from_prediction_mask is not None
            and np.any(self.state.prediction.cilium_imported_from_prediction_mask != 0)
        ):
            if companion_masks is None:
                companion_masks = {}
            companion_masks["cilium_imported_from_prediction"] = (
                self._aligned_imported_mask_for_export("cilium"),
                CILIUM_INSTANCE.schema_id,
            )
            source = self.state.prediction.cilium_imported_from_prediction_source
            if source is not None:
                imported_prediction_sources["cilium_imported_from_prediction"] = source

        # Eligibility filters: the completeness gate rejects samples
        # that depend on ephemeral records; the export site enforces
        # the same contract directly so a future gate bypass cannot
        # leak ephemeral state into a manifest.
        parent_links = tuple(
            self.state.link.links[cilium_id]
            for cilium_id in sorted(self.state.link.links)
            if is_finalization_eligible_parent_link(self.state.link.links[cilium_id])
        )
        basal_body_annotations = tuple(
            self.state.basal_body.annotations[cilium_id]
            for cilium_id in sorted(self.state.basal_body.annotations)
            if is_finalization_eligible_basal_body(self.state.basal_body.annotations[cilium_id])
        )
        nucleus_objects = tuple(
            self.state.nucleus_objects[nucleus_id]
            for nucleus_id in sorted(self.state.nucleus_objects)
        )
        cilium_objects = tuple(
            self.state.cilium_objects[cilium_id]
            for cilium_id in sorted(self.state.cilium_objects)
        )
        cilium_object_masks = (
            {
                int(cilium_id): mask
                for cilium_id, mask in self.state.cilium_object_masks.items()
            }
            if self.state.cilium_object_masks
            else None
        )
        nucleus_object_masks = (
            {
                int(nucleus_id): mask
                for nucleus_id, mask in self.state.nucleus_object_masks.items()
            }
            if self.state.nucleus_object_masks
            else None
        )

        channel_layers = self._resolve_channel_layers()
        channel_snapshots = tuple(
            ChannelLayerSnapshot(data=np.asarray(layer.data)) for layer in channel_layers
        )

        cross_checked_sources = self.state.pixel_size.cross_checked_sources
        drift_warning = self.state.pixel_size.drift_warning_um_per_px

        # The length-bound record of the prediction the cilia came from, and
        # whether the cilia on the canvas were edited by hand since it.
        length_bounds, objects_edited = self.state.prediction.cilium_length_bounds_for_save(
            np.asarray(self.state.layers.mask_layer.data)
        )
        return SectionState(
            sample_id=self._current_sample_id(),
            slide_id=self._current_slide_id(),
            annotator=self._current_annotator(),
            pixel_size_um=pixel_size_exact,
            pixel_size_um_source=self._current_pixel_size_um_source(),
            pixel_size_um_cross_checked_sources=cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(drift_warning),
            pixel_size_um_cross_checked_stated_um_per_px=(
                self.state.pixel_size.cross_checked_stated_um_per_px
            ),
            pixel_size_um_stated_by_channel=self.state.pixel_size.stated_by_channel,
            source_fingerprint=source_fingerprint,
            plugin_version=_plugin_version(),
            mask_schema=self.state.schema.schema_id,
            channel_layers=channel_snapshots,
            cilium_mask_data=np.asarray(self.state.layers.mask_layer.data),
            companion_masks=companion_masks,
            parent_links=parent_links,
            cilium_polylines=(),
            cilium_objects=cilium_objects,
            cilium_object_masks=cilium_object_masks,
            nucleus_objects=nucleus_objects,
            nucleus_object_masks=nucleus_object_masks,
            basal_body_annotations=basal_body_annotations,
            channels=self.state.channels,
            spec_overrides=getattr(self.state, "spec_overrides", None),
            deferred_contested_indices=tuple(
                self._sample_loader_export.acknowledged_unidentified_channel_indices()
            ),
            overlay_derived=bool(getattr(self.state, "overlay_derived", False)),
            overlay_source_planes=(
                getattr(self.state, "overlay_source_plane_indices", None)
                if bool(getattr(self.state, "overlay_derived", False))
                else None
            ),
            overlay_source_plane_count=(
                getattr(self.state, "overlay_source_plane_count", None)
                if bool(getattr(self.state, "overlay_derived", False))
                else None
            ),
            confirmed_no_cilia=bool(getattr(self.state, "confirmed_no_cilia", False)),
            confirmed_no_nuclei=bool(getattr(self.state, "confirmed_no_nuclei", False)),
            object_cardinality=self._declared_object_cardinality(),
            carried_marker_entries=tuple(self.state.marker_entries),
            source_lab=self.state.source_lab,
            prediction_source_model_ids=self.state.prediction.prediction_source_model_ids,
            prediction_source_model_identities=(
                self.state.prediction.prediction_source_model_identities
            ),
            imported_prediction_sources=imported_prediction_sources,
            # A nucleus edited by hand since its circle was fitted is
            # exported without the fit, which no longer describes it.
            nucleus_instance_provenance=(
                ()
                if self.state.layers.nucleus_mask_layer is None
                else arc_fit_records_still_describing(
                    self.state.prediction.nucleus_instance_provenance or (),
                    np.asarray(self.state.layers.nucleus_mask_layer.data),
                )
            ),
            microscope=self._current_microscope(),
            protocol=self._current_protocol(),
            cell_line=self._current_cell_line(),
            experiment_id=self._current_experiment_id(),
            top_level_metadata_slots=self._current_top_level_metadata_slots(),
            cohort_metadata_slots=self._current_cohort_metadata_slots(),
            cilium_length_bounds=length_bounds,
            cilium_length_bounds_objects_edited_by_hand=objects_edited,
        )


    def _aligned_imported_mask_for_export(self, target: str) -> np.ndarray:
        if target == "nucleus":
            imported = self.state.prediction.nucleus_imported_from_prediction_mask
            layer = self.state.layers.nucleus_mask_layer
            if (
                layer is None
                and self.state.schema is not None
                and self.state.schema.schema_id == NUCLEUS_INSTANCE.schema_id
            ):
                layer = self.state.layers.mask_layer
        else:
            imported = self.state.prediction.cilium_imported_from_prediction_mask
            layer = self.state.layers.mask_layer
        role_id = f"{target}_imported_from_prediction"
        if imported is None:
            raise ValueError(f"{role_id} export requested with no workflow mask")
        if layer is None:
            raise ValueError(f"{role_id} cannot be exported without a live {target} mask layer")
        return align_imported_mask_to_target_shape(
            imported_mask=imported,
            current_mask=np.asarray(layer.data),
        )

    def _resolve_mask_layer_for_role(self, role_id: str):
        if role_id == "nucleus":
            return self.state.layers.nucleus_mask_layer
        return None

    def _collect_channel_stack(self) -> np.ndarray:
        # Channel order is the order the SampleLoader recorded it in
        # state.image_layers: the loader is responsible for ordering
        # channels canonically for its file layout. Reading from the
        # viewer's panel order instead would let an annotator invert the
        # channel identity by dragging rows in the layer list.
        channel_layers = self._resolve_channel_layers()
        if not channel_layers:
            raise ValueError("no image layers available; cannot build channel stack")
        snapshots = tuple(
            ChannelLayerSnapshot(data=np.asarray(layer.data)) for layer in channel_layers
        )
        return _assemble_channel_stack(snapshots)

    def _resolve_channel_layers(self) -> tuple[object, ...]:
        """Return the per-channel Image layers for the current sample."""
        if self.state.image_layers:
            return tuple(self.state.image_layers)
        if self.state.image_layer is not None:
            return (self.state.image_layer,)

        # Fallback for callers that populated the viewer directly
        # without going through a SampleLoader (the drag-drop path).
        from napari.layers import Image

        drag_drop: list[object] = []
        for layer in self.viewer.layers:
            if isinstance(layer, Image):
                drag_drop.append(layer)
        if drag_drop:
            return tuple(drag_drop)
        for layer in self.viewer.layers:
            data = getattr(layer, "data", None)
            if data is None:
                continue
            arr = np.asarray(data)
            if arr.ndim >= 2 and not np.issubdtype(arr.dtype, np.integer):
                drag_drop.append(layer)
        return tuple(drag_drop)
