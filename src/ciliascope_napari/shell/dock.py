"""Published napari dock widget that composes the annotation sections."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ciliascope import provenance_version
from ciliascope.batch.field_plan import packed_channel_binding_issue, sample_id_for
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.runtime.devices import start_background_device_probe
from ciliascope.cohort import scope as cohort_scope
from ciliascope.cohort.session import CohortSession, preflight_for
from ciliascope.cohort.working_store import (
    CohortFieldStatus,
    FolderPixelSizeGiven,
    FolderPixelSizeReach,
)
from ciliascope.cohort.experiment_identity import cohort_output_dir_for
from ciliascope.cohort.run_trash import TRASH_RETENTION, purge_expired_trash, trash_dir
from ciliascope.cohort.workspace_runs import RunAlreadyExists, recent_runs_path
from ciliascope.io.workspace.working_annotations import FolderPackageMasks
from ciliascope.io.folder_channel_stains import folder_channel_stains_from_positions
from ciliascope.io.field_settings import FieldSettings
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.io.calibration.pixel_size_probes import FolderChosenSources, FolderPixelSize
from ciliascope.cohort.working_copy_and_folder import (
    CanvasMasks,
    autosave_would_bury_working_copy,
    canvas_is_saved_in_the_folder,
    canvas_masks,
    held_only_in_working_copy,
    masks_erased_from_folder,
    working_copy_covers_unread_package,
)
from ciliascope.contracts.sample_package import (
    ObjectCardinality,
    object_cardinality_for_multiciliated,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
)
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.io.source.folder_survey import OME_MULTICHANNELS, field_source_folder
from ciliascope.io.source.loaders import (
    packed_channel_signature,
    packed_source_plane_bindings,
)
from ciliascope.io.workspace.recovery_store import recovery_fingerprint_for_package_manifest
from ciliascope.io.workspace.root_file_recovery import recover_workspace_root
from ciliascope.io.workspace.ciliaml_workspace import (
    CiliaMLWriteRefused,
    is_unconverted_ciliaml_workspace,
)
from ciliascope.measurement.output_files import (
    MeasurementOutputDirectoryError,
    measurement_output_directory_issue,
    prepare_empty_measurement_output_directory,
)
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope.errors import InputRefusal
from ciliascope.knowledge.declared_markers import CarriedMarkerDefinitionRefused
from ciliascope_napari.shared.chrome.disclosure_group import DisclosureGroup
from ciliascope_napari.shared.chrome.dock_geometry import CILIASCOPE_DOCK_MIN_WIDTH_PX
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    apply_dock_stylesheet,
    set_button_role,
)
from ciliascope_napari.shared.chrome.theme_colors import ThemeColorBroker
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.editing_tools.boundary_fit_apply_adapter import (
    BoundaryFitApplyAdapter,
)
from ciliascope_napari.shared.editing_tools.brush_recorder import BrushEditRecorder
from ciliascope_napari.shared.editing_tools.livewire import LivewireToolCoordinator
from ciliascope_napari.shared.interaction.controller import InteractionController
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer as _set_active_layer,
)
from ciliascope_napari.shared.overlays.mask_layer_styling import apply_cilium_label_layer_style
from ciliascope_napari.shared.overlays.nucleus_object_overlay import (
    NucleusObjectOverlayManager,
)
from ciliascope_napari.shared.overlays.object_overlap.target_spec import cilium_target_spec
from ciliascope_napari.shared.overlays.overlap_region_overlay import (
    OverlapRegionOverlayManager,
)
from ciliascope_napari.shared.overlays.selection_overlay import SelectionOverlayManager
from ciliascope_napari.shared.viewer.viewer_layer_controller import ViewerLayerController
from ciliascope_napari.shared.viewer.viewer_registry import (
    PerSampleCiliumRunPort,
    PerSampleDockPort,
    register_per_sample_dock_port,
    register_per_sample_widget,
)
from ciliascope.state.annotation_state import (
    AnnotationState,
    image_layer_for_marker,
)
from ciliascope.state.corpus_selection import CorpusSelection
from ciliascope.preferences import workspace_choice
from ciliascope.preferences.preferences_io import (
    PreferencesCorruptedError,
    PreferenceStore,
    load_user_preferences,
    reset_corrupt_preferences_at_startup,
    resolve_startup_workspace,
)
from ciliascope.state.session import CiliaSCOPESession
from ciliascope_napari.shared.ports.workflow_tabs import (
    WorkflowTab,
)
from ciliascope_napari.shared.ports.workflow_tabs import (
    WorkflowTabIndexMap as _WorkflowTabIndexMap,
)
from ciliascope.state.workspace_history import WorkspaceEditHistory
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure, user_facing_failure, worker_failure_text
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.shared.status.footer import StatusAggregator
from ciliascope_napari.shared.status.footer import (
    StatusFooterClickLabel as _StatusFooterClickLabel,
)
from ciliascope_napari.shared.status.footer_popover import RecentErrorsLog
from ciliascope_napari.shared.status.update_banner import UpdateBanner
from ciliascope_napari.shell.cohort import CohortSwitchPersistence
from ciliascope_napari.shell.cohort.field_persistence import (
    CohortFieldPersistence,
    CohortFieldPersistencePorts,
    WRITE_REFUSED_OPENING,
    left_out_of_folder,
)
from ciliascope_napari.shell.folder_header import FolderHeader
from ciliascope_napari.shell.image_list import ImageList
from ciliascope_napari.surfaces.load.run_routing import RunRouting
from ciliascope_napari.surfaces.load.pixel_size import (
    FolderPixelSizePorts,
    OpenImagePixelSize,
)
from ciliascope_napari.surfaces.load.channels import (
    FolderChannelReach,
    FolderChannelStainsPorts,
    ImagesLeftAsTheyWere,
)
from ciliascope_napari.shared.status.run_status_panel import RunStatusPanel
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.shell.ciliaml_workspace_refusal import CiliamlWorkspaceRefusal
from ciliascope_napari.shell.disconnected_pieces import DisconnectedPiecesCoordinator
from ciliascope_napari.shell.mask_coordination import MaskEventCoordinator
from ciliascope_napari.shell.preference_routing import (
    WorkspacePreferenceRoutingController,
)
from ciliascope_napari.shell.registry import (
    SURFACE_REGISTRY,
    scope_band_captions,
    scope_band_starts,
    sub_band_captions,
    workflow_tab_name_to_key,
)
from ciliascope_napari.shell.sample.change_coordination import (
    SampleChangeCoordinator,
    sample_change_ports_for_widget,
)
from ciliascope_napari.shell.sample.layer_lifecycle import (
    SampleLayerLifecycleCoordinator,
    SampleLayerRemovalSnapshot,
)
from ciliascope_napari.shell.sample.lifecycle import (
    SampleLifecycleCoordinator,
)
from ciliascope_napari.shell.sample_context_routing import SampleContextRoutingController
from ciliascope_napari.shell.sample_context_strip import SampleContextStrip
from ciliascope_napari.shell.save_blocker_routing import (
    SaveBlockerRoutingCoordinator,
    SaveBlockerRoutingPorts,
)
from ciliascope_napari.shell.signal_routing import SignalRoutingController
from ciliascope_napari.shell.status_footer_routing import (
    RoutedStatusSources,
    StatusFooterRoutingController,
)
from ciliascope_napari.shell.dock_lifecycle import (
    DockGeometryPort,
    OverlayCleanupPort,
    PreferenceStorePort,
    ViewerLayerEventsPort,
    WidgetLifecycleCoordinator,
    WorkerRunPort,
)
from ciliascope_napari.shell.shutdown_guard import (
    PERSISTENCE_SHUTDOWN_TIMEOUT_MS,
    install_application_shutdown_guard,
)
from ciliascope_napari.shell.workflow_footer import WorkflowFooterControls
from ciliascope_napari.shell.workflow_tab_composition import add_workflow_tab
from ciliascope_napari.shell.working_copy.coordinator import WorkingCopyCoordinator
from ciliascope_napari.shell.workspace_undo_coordinator import WorkspaceUndoCoordinator
from ciliascope_napari.shell.annotation_mutation import (
    AnnotationMutationCoordinator,
)
from ciliascope_napari.surfaces.annotate.boundary_tools.cilium_trace_section import CiliumTraceSection
from ciliascope_napari.surfaces.annotate.boundary_tools.closed_contour_section import ClosedContourSection
from ciliascope_napari.surfaces.annotate.edit_session.coordinator import EditSessionCoordinator
from ciliascope_napari.surfaces.annotate.instance_ops.instance_edit import InstanceEditSection
from ciliascope_napari.surfaces.annotate.boundary_tools.livewire_tool import LivewireToolSection
from ciliascope_napari.surfaces.annotate.mask_schema_section import (
    MaskSchemaSection,
)
from ciliascope_napari.surfaces.annotate.instance_ops.nucleus_object_editor import (
    NucleusObjectEditor,
)
from ciliascope_napari.surfaces.annotate.edit_session.pan_filter import EditSessionPanFilter
from ciliascope_napari.surfaces.annotate.section import (
    AnnotateSection,
    AnnotateSectionPorts,
    PaletteStretchSync,
)
from ciliascope_napari.surfaces.annotate.selection_owner import AnnotateSelectionOwner
from ciliascope_napari.surfaces.annotate.click_add.smart_add import (
    SmartAddSection,
)
from ciliascope_napari.surfaces.annotate.click_add.smart_add_click import SmartAddClickCoordinator
from ciliascope_napari.surfaces.annotate.target_routing import AnnotateTargetRouter
from ciliascope_napari.surfaces.annotate.palette.tool_palette import ToolPalette
from ciliascope_napari.surfaces.annotate.palette.tool_palette_composition import (
    build_tool_palette_composition,
)
from ciliascope_napari.shell.sidebar import WorkflowSidebarStrip as _WorkflowSidebarStrip
from ciliascope_napari.surfaces.annotate.workflow_controller import (
    AnnotateMode,
    AnnotateWorkflowController,
)
from ciliascope_napari.surfaces.annotate.workflow_coordination import (
    AnnotateWorkflowCoordinator,
)
from ciliascope_napari.surfaces.annotate.basal.section import BasalBodySection
from ciliascope_napari.shell.cohort.scope_controller import (
    CohortScopeController,
)
from ciliascope_napari.surfaces.compare.tab import CompareTabSection
from ciliascope_napari.surfaces.corpus.batch_coordinator import (
    CorpusBatchCoordinator,
)
from ciliascope_napari.surfaces.corpus.corpus_batch_ops import (
    build_corpus_batch_ops,
)
from ciliascope_napari.surfaces.corpus.corpus_counts import (
    count_finalized_packages,
    count_registered_packages,
    count_complete_packages,
)
from ciliascope_napari.surfaces.corpus.corpus_tab import CorpusTabSection
from ciliascope_napari.surfaces.corpus.header_badge import TrainingHeaderBadge
from ciliascope_napari.surfaces.annotate.link.section import LinkingSection
from ciliascope_napari.surfaces.load import (
    SampleLoaderSection,
)
from ciliascope_napari.surfaces.load.metadata_errors import (
    EXPERIMENT_METADATA_ERROR_TYPES,
)
from ciliascope_napari.surfaces.load.ports import (
    sample_load_application_port_from_sample_loader,
    sample_loader_export_port_from_sample_loader,
)
from ciliascope_napari.surfaces.load.sample_metadata import BatchMetadataSection
from ciliascope_napari.surfaces.load.spec_overrides_editor import SpecOverridesEditor
from ciliascope_napari.surfaces.measure import (
    MeasureSection,
    default_measurement_output_root,
)
from ciliascope_napari.shared.ports.save_blockers import BlockerEntry
from ciliascope_napari.surfaces.annotate.save.export_section import ExportSection
from ciliascope_napari.surfaces.annotate.save.save_tab import SaveTabSection
from ciliascope_napari.surfaces.annotate.save.working_copy_section import (
    WorkingCopySection,
)
from ciliascope_napari.surfaces.run.section import RunSection
from ciliascope_napari.surfaces.settings import SettingsSection
from ciliascope_napari.surfaces.train.core import TrainingCore
from ciliascope_napari.surfaces.train.tab import TrainTab

ChannelSiblingDragDropChoice = Literal["load_all", "single_file"]
ChannelSiblingDragDropChooser = Callable[
    [Path, tuple[Path, ...]],
    ChannelSiblingDragDropChoice,
]
DirtySampleChangeDecision = Literal["save", "discard", "cancel"]

CILIUM_OVERLAP_REGION_LAYER_NAME = "CiliaSCOPE cilium overlap regions (not saved)"
_RELATIONSHIP_REFRESH_DEBOUNCE_MS = 75
# Said when the open image's queued edits could not be written to the folder
# before a folder measure and nothing else has said why: measuring then would
# read an older package than the canvas shows.
_UNSAVED_EDITS_HOLD_FOLDER_MEASURE = (
    "The run was not measured because the open image's latest edits are "
    "not saved to the run yet; finish any open edit and measure again."
)
def missing_model_refusal(cilium_id: str | None, nucleus_id: str | None) -> str | None:
    """Why a folder find cannot start for want of a model, naming only the missing one.

    ``None`` when both a cilium model and a nucleus model are chosen.
    """

    if cilium_id and nucleus_id:
        return None
    if not cilium_id and not nucleus_id:
        missing = "a cilium model and a nucleus model"
    else:
        missing = "a nucleus model" if cilium_id else "a cilium model"
    return f"Choose {missing} before finding objects in every image."


_LOGGER = logging.getLogger(__name__)


def _basal_workflow_tab_enabled(state) -> bool:
    """Whether basal-body review applies to the current sample.

    True on every image whose channels are bound, whatever its stains, unless
    its per-image override turns basal bodies off. Basal-body annotation is
    optional and a person's records are their own attestation, so no stain is
    required to open it.
    """

    return state.basal_body.review_applies_to_current_sample(
        getattr(state, "channels", None),
        spec_overrides=getattr(state, "spec_overrides", None),
    )


class CiliaScopeWidget(QWidget):
    """Dock widget composing sample loading, annotation, review, and export.

    The Train tab is always built; without the training packages it is locked
    with the reason, and the Training band of the sidebar is hidden.
    ``training_core`` stands in for the headless training calls in tests.
    """

    def __init__(
        self,
        napari_viewer,
        workspace_root: str | Path | None = None,
        *,
        training_core: TrainingCore | None = None,
        channel_sibling_drag_drop_chooser: ChannelSiblingDragDropChooser | None = None,
        parent=None,
    ):
        super().__init__(parent)
        _log = session_log.get_session_logger()
        _log.info("dock-construction begin")
        # Which accelerators PyTorch sees is answered by a child process that
        # imports torch, which on a fresh install can take minutes. Start it
        # on a worker thread before any tab asks, so building the dock never
        # waits for it; Find objects updates its model pickers when it ends.
        start_background_device_probe()
        self._annotate_workflow_coord = AnnotateWorkflowCoordinator(self)
        self._sample_change_coord = SampleChangeCoordinator(
            ports=sample_change_ports_for_widget(self)
        )
        self._widget_lifecycle_coord = None
        # Built late in construction; earlier readers see None.
        self._cohort_scope_controller: CohortScopeController | None = None
        self._cohort_session_survey = None
        # The open folder's plan is made off the UI thread
        # (_plan_folder_in_background). Each start takes the next number;
        # a result whose number is not the latest belongs to a folder, or
        # to decisions, that have since been replaced and is dropped.
        self._folder_plan_generation = 0
        self._folder_plan_progress_timer: QTimer | None = None
        # The refusal of the loaded folder's record, while that record is
        # one CiliaML wrote; see _current_cohort_session.
        self._folder_record_refusal: str | None = None
        # Collaborators built after code that can already read them: the Save
        # and Measure surfaces, the workflow tab strip, its footer and hosted
        # Links / Basal groups, the brush options and overlap banner that the
        # Masks tab creates, the nucleus object editor the tool palette asks
        # about, and the edit session. Each is None until built, and every
        # reader that can run during construction checks for None explicitly.
        self.export_section: ExportSection | None = None
        self.measure_section: MeasureSection | None = None
        self.save_tab_body: SaveTabSection | None = None
        self.workflow_tabs: _WorkflowSidebarStrip | None = None
        self.workflow_footer_controls: WorkflowFooterControls | None = None
        self.links_group: DisclosureGroup | None = None
        self.basal_group: DisclosureGroup | None = None
        self.brush_options_pane = None
        self.overlap_banner_manager = None
        self.nucleus_object_editor: NucleusObjectEditor | None = None
        self._edit_session_coord: EditSessionCoordinator | None = None
        # The run status panel a folder run's events go to, and the one the
        # header's run line reads; None until the scope controller is wired,
        # when Find objects' panel stands for both.
        self._folder_run_panel: RunStatusPanel | None = None
        self._header_run_panel: RunStatusPanel | None = None
        self._init_widget_context(
            napari_viewer=napari_viewer,
            workspace_root=workspace_root,
            channel_sibling_drag_drop_chooser=channel_sibling_drag_drop_chooser,
        )
        _log.info("dock-construction after widget-context")
        self._init_annotation_overlays()
        _log.info("dock-construction before surface-factory")
        self._init_section_composition(training_core=training_core)
        _log.info("dock-construction after surface-factory")
        self._init_workspace_and_runtime_state()
        self._init_pre_runtime_ui_controls()
        self._init_runtime_coordinators()
        self._install_undo_shortcuts()
        self._wire_workspace_history()
        self._widget_lifecycle_coord.install_global_pan_filter()
        self._init_coord_dependent_sections()
        _log.info("dock-construction before signal-wiring")
        self._wire_signals()
        _log.info("dock-construction after signal-wiring")
        self._install_application_shutdown_hook()
        self._mask_coordinator.refresh_workflow_summary()
        _log.info("dock-construction before tab-assembly")
        self._build_ui()
        _log.info("dock-construction after tab-assembly")
        self._init_edit_session_surface()
        self._init_review_owners_and_layer_events()
        self._apply_theme_aware_dock_stylesheet()
        self.theme_broker.theme_changed.connect(
            lambda _theme: self._apply_theme_aware_dock_stylesheet()
        )
        session_log.install_click_filter(self)
        session_log.install_notification_capture()
        _log.info("dock-construction end")

    def _apply_theme_aware_dock_stylesheet(self) -> None:
        apply_dock_stylesheet(self, theme_name=self.theme_broker.current_theme)

    def _init_widget_context(
        self,
        *,
        napari_viewer,
        workspace_root: str | Path | None,
        channel_sibling_drag_drop_chooser: ChannelSiblingDragDropChooser | None,
    ) -> None:
        self.viewer = napari_viewer
        # The window carries the name of the workbench it holds rather than
        # napari's own; ``Viewer.title`` is napari's public route to it.
        self.viewer.title = "CiliaSCOPE"
        register_per_sample_widget(self.viewer, self)
        self.theme_broker = ThemeColorBroker(self.viewer, parent=self)
        # A corrupt annotator.yaml is recovered in place: the broken file is
        # renamed to annotator.yaml.broken-<utc> (preserved for manual
        # inspection), defaults are returned, and a runtime-error status is
        # surfaced once the footer wiring is live so the annotator knows
        # their preferences were reset.
        self._preferences_recovered_from_corruption = False
        self._preferences_reset_notice: str | None = None
        try:
            _prefs = load_user_preferences()
        except PreferencesCorruptedError:
            _reset = reset_corrupt_preferences_at_startup(workspace_root)
            _prefs = _reset.preferences
            self._preferences_recovered_from_corruption = True
            self._preferences_reset_notice = _reset.notice()
        # Until the person has chosen the workspace folder, the Load images
        # tab asks for it and no image opens; the default folder offered is
        # not created until it is taken.
        self._workspace_choice_pending = workspace_choice.workspace_choice_pending(
            _prefs, explicit_workspace_root=workspace_root
        )
        startup_workspace = resolve_startup_workspace(
            explicit_workspace_root=workspace_root,
            preferences=_prefs,
            create_default_workspace=not self._workspace_choice_pending,
        )
        _prefs = startup_workspace.preferences
        # A workspace folder that cannot be reached is said in a banner on the
        # Load images tab, which stays until dismissed: the sentence names two
        # folders and what to do, more than the footer's one line holds.
        unreachable = startup_workspace.unreachable_workspace_root is not None
        # While the workspace folder is still to be chosen, a recorded folder
        # out of reach is the folder the Load images tab offers, said there
        # to be out of reach, and the banner below would repeat it.
        self._unreachable_workspace_offered = (
            startup_workspace.unreachable_workspace_root
            if self._workspace_choice_pending
            else None
        )
        self._workspace_unreachable_notice = (
            startup_workspace.startup_notice
            if unreachable and not self._workspace_choice_pending
            else None
        )
        self._workspace_startup_notice = (
            None if unreachable else startup_workspace.startup_notice
        )
        self.session = CiliaSCOPESession(
            workspace_root=startup_workspace.workspace_root,
            package_export_root_override=startup_workspace.package_export_root_override,
        )
        self.preference_store = PreferenceStore(
            _prefs,
            signals=self.session.signals,
        )
        # Self-heal a workspace root left torn by an interrupted close: any
        # workspace-root file that no longer reads is moved aside to
        # <name>.broken-<utc> (preserved, never deleted) before the sample
        # switcher and the rest of the launch read it, so a corrupt file
        # recovers automatically instead of bricking the launch. The note is
        # surfaced once the status footer is live (see _wire_signals).
        # A workspace folder written by CiliaML is refused and left exactly as
        # found: the sweep below would set its records aside as unreadable.
        self._workspace_recovery_note = None
        if not is_unconverted_ciliaml_workspace(self.session.workspace_root):
            self._repair_workspace_on_open()
        # Set during an app-level quit (the main-window X-out) so the
        # working-copy autosave cannot fire a snapshot write that overlaps
        # Qt/Python teardown. See _on_application_about_to_quit.
        self._shutting_down = False
        self.state = AnnotationState()
        # Seed the nucleus-inference defaults and cilium-filter regimes
        # from persisted user preferences so an imaging protocol's
        # typical values survive a fresh widget construction. Each
        # field falls through to the AnnotationState default when the
        # preference is unset. Preferences may have just been reset
        # above; in that case the defaults are exactly what _prefs
        # already carries.
        self.state.filter_params.hydrate_from_preferences(_prefs)
        if os.environ.get("CILIASCOPE_DEBUG_INSTRUMENTATION") == "1":
            try:
                from ciliascope_napari.shared.debug.instrument import (
                    install_debug_instrumentation,
                )

                install_debug_instrumentation(self.viewer, self.state)
            except Exception:
                session_log.get_session_logger().exception("debug-instrumentation-install-failed")
        self.annotate_workflow_controller = AnnotateWorkflowController(parent=self)
        self._channel_sibling_drag_drop_chooser = (
            channel_sibling_drag_drop_chooser or self._prompt_for_channel_sibling_drag_drop_choice
        )
        # ``id(layer) -> (layer, adapter)`` for the click-to-select
        # callbacks installed on the cilium and nucleus mask layers.
        # The widget reinstalls these whenever the active mask layers
        # change so a sample-reload swaps the bindings cleanly.
        self._click_to_select_bindings: dict[int, tuple[Any, Any]] = {}
        self._fov_dirty: bool = False
        # The stored pixel sizes, stored channel decisions and unsaved
        # Load images choices the open folder was last planned with.
        self._planned_stored_pixel_size_decisions: dict | None = None
        self._planned_folder_chosen_sources: FolderChosenSources | None = None
        self._planned_channel_decisions: tuple | None = None
        self._planned_plane_choices: tuple[dict[int, str] | None, int | None] | None = None
        self._planned_image_channel_decisions: dict[str, FieldSettings] = {}
        self._packed_signature_cache: tuple[tuple, str | None] | None = None
        self._last_workflow_tab_index: int = 0
        self._reverting_workflow_tab: bool = False
        self._sample_layer_removal_snapshots: dict[int, SampleLayerRemovalSnapshot] = {}
        # Mask layers a pending recovery made read-only, with the editable
        # flag each had before, so lifting the lock restores it exactly.
        self._recovery_editable_layers: tuple[tuple[Any, bool], ...] = ()

    def _follow_result_folders(self, *_changed: object) -> None:
        """Point Measure and Compare at the folders Settings names now.

        Both are built with the workspace folder of the start. Without this a
        measurement made after the workspace folder was changed would be
        written into the earlier workspace, and Compare would list and save
        there.
        """

        self.measure_section.set_automatic_measurement_output_root(
            default_measurement_output_root(
                stored=self.preference_store.current().measurement_output_dir,
                workspace_root=self.session.workspace_root,
            )
        )
        self.compare_tab_section.set_workspace_root(self.session.workspace_root)

    def _workspace_change_refusal(self) -> str | None:
        """Why the workspace folder cannot be changed now, or ``None`` when it can.

        An open image keeps its working copy, and an open folder of images
        its saved masks and measurement records, in the workspace they were
        opened in, while everything opened or measured afterwards would go
        to the new one. So the folder is changed only while nothing is open.
        The dock has no way to close what is open, which is why the sentence
        says to start napari again.

        A workspace folder that is refused (one CiliaML wrote) is the
        exception: nothing was written into it, so what is open belongs to no
        workspace yet and follows the folder chosen next.
        """

        if self._workspace_write_block_reason() is not None:
            return None
        folder_open = getattr(self.sample_loader_section, "_folder_survey", None) is not None
        image_open = bool(
            self.state.image_layers
            or self.state.image_layer is not None
            or self.state.identity.source_paths
        )
        if not (folder_open or image_open):
            return None
        return (
            f"The workspace folder was not changed: {'a run' if folder_open else 'an image'} "
            "is open, and what is saved for it belongs to the workspace it was opened in. "
            "To use another workspace folder, close napari, start it again, and choose the "
            "folder here before opening any image."
        )

    def _on_workspace_refusal_lifted(self) -> None:
        """Let what was opened while the workspace folder was refused follow the folder chosen instead.

        Nothing was written for it while the folder was refused. A folder of
        images gets its record derived again, in the workspace chosen now; an
        open image gets its working copy there when saving resumes; and the
        working-copy line is drawn again, which takes down its sentence about
        saving being paused. When the workspace chosen holds something that
        still keeps the open image from being saved (a working copy of it
        that is not read), the footer says that, after the "Settings saved"
        line the change itself leaves there.
        """

        self._cohort_session_survey = None
        # A plan being made belongs to the record in the workspace left behind.
        self._stop_folder_plan()
        # The folder chosen instead was never swept at start (the refused one
        # was not swept either, and is left as found), so a record in it torn
        # by an interrupted close is set aside now, before anything reads it.
        self._repair_workspace_on_open(when="On opening this workspace folder")
        recovery_note = self._workspace_recovery_note
        if recovery_note:
            QTimer.singleShot(
                0, lambda: self.set_status_source("runtime_error", recovery_note)
            )
        self._working_copy_coord.resume_autosave()
        self.working_copy_section.refresh_state()
        still_blocked = self._working_copy_coord.recovery_ownership_block_reason()
        if still_blocked is not None:
            QTimer.singleShot(0, lambda: self.set_transient_status(still_blocked))

    def _workspace_write_block_reason(self) -> str | None:
        refusal = getattr(self, "ciliaml_workspace_refusal", None)
        return None if refusal is None else refusal.write_block_reason()

    def _cleanup_refusal(self) -> str | None:
        """Why superseded copies cannot be removed now, or ``None`` when they can."""

        blocked = self._workspace_write_block_reason()
        if blocked is not None:
            return blocked
        controller = getattr(self, "_cohort_scope_controller", None)
        if controller is not None and controller.is_busy():
            return "Wait for objects to be found or measured in every image to remove copies."
        compare = getattr(getattr(self, "compare_tab_section", None), "_window", None)
        if compare is not None and compare.isVisible():
            # A comparison open there may use a measurement that is not saved
            # in any comparison file yet.
            return "Close the Compare window to remove copies."
        return None

    def _pages_that_write_to_workspace(self):
        """Every workflow page except Load images and Settings.

        While the workspace folder is refused these are disabled: between them
        they export and finalize samples, run and measure folders, train, and
        compare, all of which write into the workspace. Images only reads (its
        source controls are disabled separately) and Settings is where another
        folder is chosen.
        """

        tabs = self.workflow_tabs
        if tabs is None:
            return ()
        keep = {self.workflow_tab_indices.get(key) for key in ("Load", "Settings")}
        return tuple(tabs.widget(index) for index in range(tabs.count()) if index not in keep)

    def _repair_workspace_on_open(self, *, when: str = "On start") -> None:
        """Self-heal the workspace root.

        Keeps the recovery note, which the status footer shows: at start once
        the footer is wired, and for a folder chosen later by the caller.
        ``when`` says in the note when the sweep ran.
        """

        self._workspace_recovery_note = recover_workspace_root(
            self.session.workspace_root
        ).status_note(when=when)

    def _init_annotation_overlays(self) -> None:
        # AnnotationMutationCoordinator owns the per-layer mask event
        # subscriptions, so this hook only initializes the overlay managers that depend on
        # the napari viewer and the section state.
        self.selection_overlay = SelectionOverlayManager(
            viewer=self.viewer, state=self.state, qt_parent=self
        )
        self.nucleus_object_overlay = NucleusObjectOverlayManager(
            viewer=self.viewer, state=self.state
        )
        self.cilium_overlap_overlay = OverlapRegionOverlayManager(
            viewer=self.viewer,
            state=self.state,
            spec=cilium_target_spec(),
            layer_name=CILIUM_OVERLAP_REGION_LAYER_NAME,
            layer_role="cilium-overlap-regions",
        )

    def _init_section_composition(self, *, training_core: TrainingCore | None) -> None:
        self._training_core = training_core or TrainingCore()
        self._training_unavailable_reason = self._training_core.unavailable_reason()
        self.sample_loader_section = SampleLoaderSection(
            viewer=self.viewer,
            state=self.state,
            theme_broker=self.theme_broker,
            preference_signals=self.session.signals,
            load_preferences=self.preference_store.current,
            update_preferences=self.preference_store.update,
            mutate_preferences=self.preference_store.mutate,
        )
        self.sample_loader_section.set_stored_pixel_size_decisions_provider(
            self._stored_pixel_size_decisions
        )
        self.sample_loader_section.set_field_settings_provider(
            self._recorded_field_settings
        )
        self.sample_loader_section.set_folder_channel_stains_ports(
            FolderChannelStainsPorts(
                of_image=self._folder_channel_stains_of_image,
                cilium_model_channel_of_image=self._folder_cilium_model_channel_of_image,
                carried_markers=self._carried_markers_of_image,
                reach=self._folder_channel_reach,
                record=self._record_folder_channel_stains,
                taken_by_others=self._stains_other_images_take,
                cilium_model_channel_taken_by_others=(
                    self._cilium_model_channel_other_images_take
                ),
                files_of_packaged_image=self._files_of_open_packaged_image,
                folder_run_busy=lambda: (
                    self._cohort_scope_controller is not None
                    and self._cohort_scope_controller.is_busy()
                ),
            )
        )
        self.sample_loader_section.set_folder_pixel_size_ports(
            FolderPixelSizePorts(
                read=self._folder_pixel_size,
                record=self._record_folder_pixel_size,
                reach=self._folder_pixel_size_reach,
                # A folder run writes every image's package and record, so
                # the folder's pixel size is not given to them while it goes.
                folder_run_busy=lambda: (
                    self._cohort_scope_controller is not None
                    and self._cohort_scope_controller.is_busy()
                ),
                read_chosen_sources=self._folder_chosen_sources,
                record_chosen_sources=self._record_folder_chosen_sources,
            )
        )
        self.sample_loader_section.set_folder_reading_pending_provider(
            self._folder_still_being_read
        )
        self._run_routing = RunRouting(
            loader=self.sample_loader_section,
            dialog_parent=self,
            workspace_root=lambda: Path(self.session.workspace_root),
            open_refusal=self._workspace_write_block_reason,
            say=self.set_transient_status,
            open_run_dir=self._open_run_slot,
            measurement_roots=lambda: (
                default_measurement_output_root(
                    stored=self.preference_store.current().measurement_output_dir,
                    workspace_root=self.session.workspace_root,
                ),
            ),
            parent=self,
        )
        self.sample_loader_export_port = sample_loader_export_port_from_sample_loader(
            self.sample_loader_section
        )
        self.sample_load_application_port = sample_load_application_port_from_sample_loader(
            self.sample_loader_section
        )
        self.run_section = RunSection(
            viewer=self.viewer,
            state=self.state,
            sample_loader_export_port=self.sample_loader_export_port,
            preference_signals=self.session.signals,
            load_preferences=self.preference_store.current,
            update_preferences=self.preference_store.update,
            # The scope controller is built after the surfaces; these close
            # over the attribute and are only called on click or refresh.
            folder_provider=lambda: self._current_cohort_session(),
            find_all=lambda scope: self._cohort_scope_controller.predict(scope=scope),
            find_all_availability=self._find_all_availability,
            find_all_scope_count=self._find_all_scope_count,
            folder_running=self._folder_run_is_running,
            stop_folder_run=lambda: self._cohort_scope_controller.cancel(),
            open_surface=self.activate_tab,
            current_field=self._current_field_key,
            no_folder_reason=self._folder_record_refusal_hint,
            open_image=self._open_folder_image,
        )
        self.mask_schema_section = MaskSchemaSection(
            viewer=self.viewer,
            state=self.state,
            cilium_label_style=self._style_cilium_label_layer,
        )
        self.instance_edit_section = InstanceEditSection(
            viewer=self.viewer,
            state=self.state,
            set_layer_data=(
                lambda layer, data: (
                    self._annotation_mutation_coord.set_layer_data_without_mask_event_refresh(
                        layer, data
                    )
                )
            ),
            preference_signals=self.session.signals,
        )
        self.smart_add_section = SmartAddSection(parent=self)
        self.livewire_section = LivewireToolSection(parent=self)
        self.livewire_section.hide()
        self.closed_contour_section = ClosedContourSection(
            viewer=self.viewer,
            state=self.state,
            selection_overlay=self.selection_overlay,
            capture_overlap=lambda pre, post, active, target: (
                self._mask_coordinator.capture_object_overlap_from_mask_delta(
                    target=target,
                    pre_edit=pre,
                    post_edit=post,
                    active_id=active,
                    save_records=True,
                )
            ),
        )
        self.cilium_trace_section = CiliumTraceSection(
            viewer=self.viewer,
            state=self.state,
            brush_width_um_getter=lambda: self._trace_width_source_um(),
            pixel_size_getter=lambda: self.state.pixel_size.value,
            session_instance_id_getter=lambda: (
                int(self._edit_session_coord.session.instance_id)
                if (
                    self._edit_session_coord is not None
                    and self._edit_session_coord.session.is_active
                )
                else None
            ),
        )
        self.linking_section = LinkingSection(
            viewer=self.viewer,
            state=self.state,
            get_annotator=(lambda: self.sample_loader_export_port.current_annotator()),
            theme_broker=self.theme_broker,
            allow_multiple_cilia_per_nucleus=self._allow_multiple_cilia_per_nucleus,
            load_preferences=self.preference_store.current,
        )
        self.linking_section.set_mask_paint_refresh_deferred(True)
        self.basal_body_section = BasalBodySection(
            viewer=self.viewer,
            state=self.state,
            get_annotator=(lambda: self.sample_loader_export_port.current_annotator()),
            theme_broker=self.theme_broker,
            sample_loader_section=self.sample_loader_section,
            load_preferences=self.preference_store.current,
        )
        self.metadata_section = BatchMetadataSection(session=self.session)
        self.session.signals.sample_package_dirs_changed.connect(self.metadata_section.refresh)
        self.compare_tab_section = CompareTabSection(
            session=self.session,
            viewer=self.viewer,
            workspace_root=self.session.workspace_root,
        )
        self.spec_overrides_editor = SpecOverridesEditor(parent=self)
        self.spec_overrides_editor.basal_body_skip_changed.connect(self._on_basal_body_skip_changed)
        self.settings_section = SettingsSection(
            session=self.session,
            preference_signals=self.session.signals,
            status=self.set_transient_status,
            load_preferences=self.preference_store.current,
            update_preferences=self.preference_store.update,
            dock_geometry=self.dock_geometry,
            training_hidden_reason=self._training_hidden_reason(),
            object_cardinality_changed=self._on_object_cardinality_preference_changed,
            workspace_change_refusal=self._workspace_change_refusal,
            cleanup_refusal=self._cleanup_refusal,
            open_sample_markers=lambda: self.state.marker_entries,
            parent=self,
        )
        # One store of the person's own markers feeds every marker list: a
        # marker made on either tab is offered on the other at once.
        self.settings_section.markers_section.user_markers_saved.connect(
            self.sample_loader_section.reload_marker_choices
        )
        self.sample_loader_section.user_markers_changed.connect(
            self.settings_section.markers_section.reload
        )
        # The cross-sample Corpus surface owns the shared corpus selection: the
        # registered packages narrowed by the corpus filters. Train reads the
        # same selection, so filtering the corpus scopes the training set. The
        # batch cilium-inference queue and the CSV export both reach the corpus
        # through this one section.
        self.corpus_selection = CorpusSelection(session=self.session)
        # What the loaded image is told apart from the corpus rows by: the
        # package it was opened from, or the key of its pixels, taken once
        # for the channel arrays it was taken from. Both follow each load.
        self._loaded_package_root: Path | None = None
        self._loaded_pixels_key: tuple[tuple[int, ...], str | None] | None = None
        self.corpus_tab_section = CorpusTabSection(
            session=self.session,
            selection=self.corpus_selection,
            batch_ops=build_corpus_batch_ops(
                parent=self,
                workspace_root_provider=lambda: self.session.workspace_root,
                inference_runner=lambda dirs: self._corpus_batch.run(dirs),
            ),
            current_image_key=self._current_corpus_image_key,
            annotator_identity=lambda: self.preference_store.current().annotator_identity,
            parent=self,
        )
        self.corpus_header_badge = TrainingHeaderBadge(
            registered_provider=lambda: count_registered_packages(self.session),
            complete_provider=lambda: count_complete_packages(self.session),
            finalized_provider=lambda: count_finalized_packages(self.session),
        )
        # The Train tab trains on the Corpus filter's packages; the close guard,
        # the sample-lifecycle coordinator and the edit session read its run.
        self.train_tab_section = TrainTab(
            session=self.session,
            sample_dirs_provider=self.corpus_selection.filtered_package_dirs,
            core=self._training_core,
        )

    def _init_pre_runtime_ui_controls(self) -> None:
        self.status_label = _StatusFooterClickLabel(self)
        self.status_label.setWordWrap(False)
        allow_narrow_width(self.status_label)
        self.recent_errors_log = RecentErrorsLog()
        self._status_aggregator = StatusAggregator(self.status_label, parent=self)
        self.status_label.clicked.connect(self._on_status_footer_clicked)
        # The batch cilium-inference queue drives predictions across corpus rows
        # one package at a time through this Workbench's own per-sample surface;
        # it needs the footer to exist, so it is built here rather than at
        # section-composition time. Its progress and stop reasons route through
        # the footer.
        self._corpus_batch = CorpusBatchCoordinator(
            viewer=self.viewer,
            status=self._status_aggregator,
        )
        self.sample_context_strip = SampleContextStrip(
            theme_broker=self.theme_broker,
            parent=self,
        )
        self.sample_context_strip.sample_chosen.connect(self._on_sample_chosen)
        # The folder header and image list sit above the rail; every state
        # change is visible there without visiting another surface.
        self.folder_header = FolderHeader(parent=self)
        self.folder_header.name_changed.connect(self._rename_folder)
        # The same stop as the Find objects panel's own button: it goes through
        # the panel, so the panel and the strip both read "Stopping…" and stay
        # disabled until the run ends.
        self.folder_header.stop_requested.connect(self._on_header_stop_requested)
        self.image_list = ImageList(parent=self)
        self.image_list.row_activated.connect(self._on_image_row_activated)
        self.image_list.shared_calibration_changed.connect(
            self.folder_header.set_folder_calibration
        )
        self.sample_context_strip.sample_switcher.populate_from_workspace(
            self.session.workspace_root
        )
        self.annotate_workflow_controller.mode_changed.connect(
            lambda *_: self._annotate_workflow_coord._refresh_annotate_entry_panel()
        )
        self._annotate_tab_content = self._build_annotate_tab_content()

    def _wire_corpus_surface(self) -> None:
        """Connect the folded Corpus surface to the shared session and footer.

        Opening a corpus row loads it into this Workbench's own per-sample view;
        the section's status messages reach the shared footer; registering
        packages (announced by the session) or re-tagging them (announced by
        the section) refreshes the readiness badge, once for each. The corpus
        selection narrows the Train set, so a filter change refreshes the Train
        surface.
        """

        self.corpus_tab_section.sample_open_requested.connect(self._open_corpus_sample)
        self.corpus_tab_section.status_event.connect(self._on_corpus_status_event)
        self.corpus_tab_section.packages_changed.connect(self.corpus_header_badge.refresh)
        self.corpus_selection.changed.connect(self._on_corpus_selection_changed)
        # The Corpus tab follows the session's registered packages by itself;
        # the badge follows them here, so a workspace change or a refused
        # registration that empties the corpus is counted too.
        self.session.signals.sample_package_dirs_changed.connect(self.corpus_header_badge.refresh)
        # A batch that finds cilia across corpus rows shows its progress and
        # its Stop on the Corpus tab, where it was started.
        self._corpus_batch.set_progress_listener(self.corpus_tab_section.show_batch_progress)
        self.corpus_tab_section.batch_stop_requested.connect(self._corpus_batch.request_stop)

    def _current_corpus_image_key(self) -> str | None:
        """The key of the loaded image, by which its corpus row is told; ``None`` when there is none.

        Asked on every table refresh and selection toggle, so it reads as
        little as it can. A sample opened from a package is told by that
        package's key, which is read only when the package is new or has
        changed since its key was taken. A sample loaded from image files is
        told by the key of its pixels, in the channel order export writes,
        taken once for the channel arrays loaded. An image whose key cannot
        be taken (it holds a value that is not finite) matches no row.
        """

        if not self.state.image_layers and self.state.image_layer is None:
            return None
        from ciliascope.io.package.image_key import image_key_of, package_image_key

        if self._loaded_package_root is not None:
            try:
                return package_image_key(self._loaded_package_root)
            except (OSError, ValueError, KeyError):
                # The package is gone or no longer reads; the pixels on the
                # canvas still say which image is loaded.
                pass
        arrays = tuple(
            id(getattr(layer, "data", None))
            for layer in self.export_section._resolve_channel_layers()
        )
        if self._loaded_pixels_key is not None and self._loaded_pixels_key[0] == arrays:
            return self._loaded_pixels_key[1]
        try:
            key: str | None = image_key_of(self.export_section._collect_channel_stack())
        except ValueError:
            key = None
        self._loaded_pixels_key = (arrays, key)
        return key

    def _on_loaded_image_source_changed(self, package_root: Path | None) -> None:
        """Forget what told the previous image apart; ``package_root`` is the new one's package."""

        self._loaded_package_root = None if package_root is None else Path(package_root)
        self._loaded_pixels_key = None

    def _open_corpus_sample(self, package_dir) -> None:
        """Load a corpus row into this Workbench's per-sample view.

        The Workbench is the per-sample surface, so opening a corpus row is a
        guarded package load into itself, not a cross-dock request. The guard
        runs the edit-session save prompt before switching samples.
        """

        self.sample_loader_section.load_package(Path(package_dir), guard=True)

    def _on_corpus_status_event(self, source: str, message: str) -> None:
        """Route a corpus status event into the shared footer."""

        self.clear_status_source("training_event")
        self.clear_status_source("runtime_error")
        if message:
            self.set_status_source(source, message)

    def _on_corpus_selection_changed(self) -> None:
        """Re-scope the Train surface to the corpus filter.

        The Train tab trains on the corpus-filtered set, so a filter change
        has it work out its plan again and re-evaluates the gated sidebar
        preconditions. Filtering the corpus down to nothing locks the Train
        tab, and clearing the filter unlocks it; without the precondition
        refresh the tab's state lags the filter.
        """

        self.train_tab_section.mark_packages_changed()
        self.refresh_section_preconditions()

    def _init_workspace_and_runtime_state(self) -> None:
        self.workspace_history = WorkspaceEditHistory(
            on_record=lambda: self._workspace_undo_coord.remember_mask_layers(),
            on_clear=lambda: self._workspace_undo_coord.clear_mask_layers(),
            on_change=lambda: self._workspace_undo_coord.refresh_undo_button(),
        )
        self._brush_recorder = BrushEditRecorder(
            state=self.state,
            workspace_history=self.workspace_history,
            get_target_layer=lambda t: self._target_router.target_layer_for(t),
            on_annotation_mutated=(
                lambda: self._annotation_mutation_coord.on_user_annotation_mutated()
            ),
            set_status=self.set_transient_status,
            refresh_linking=self._refresh_linking_after_mask_restore,
            refresh_basal_body=lambda: self.basal_body_section.refresh_controls(),
            snapshot_mask=lambda t: self._mask_coordinator.snapshot_mask(t),
            on_workspace_edit_recorded=lambda: self.smart_add_section.set_rejectable(
                self._smart_add_coordinator.can_reject_latest_smart_add()
            ),
        )
        # Save once resizing settles. Host shutdown can bypass closeEvent.
        self._persist_width_timer = QTimer(self)
        self._persist_width_timer.setSingleShot(True)
        self._persist_width_timer.setInterval(500)
        self._persist_width_timer.timeout.connect(
            lambda: self._widget_lifecycle_coord.persist_dock_width()
        )
        self._parent_link_prediction_timer = QTimer(self)
        self._parent_link_prediction_timer.setSingleShot(True)
        self._parent_link_prediction_timer.setInterval(0)
        self._relationship_refresh_timer = QTimer(self)
        self._relationship_refresh_timer.setSingleShot(True)
        self._relationship_refresh_timer.setInterval(_RELATIONSHIP_REFRESH_DEBOUNCE_MS)
        self._summary_refresh_timer = QTimer(self)
        self._summary_refresh_timer.setSingleShot(True)
        self._summary_refresh_timer.setInterval(200)
        self._cohort_persistence = self._make_cohort_field_persistence()
        # Coalesces a nucleus paint burst into a single re-derive of the
        # integer projection and overlap overlay once the stroke settles.
        self._overlap_derive_timer = QTimer(self)
        self._overlap_derive_timer.setSingleShot(True)
        self._overlap_derive_timer.setInterval(0)
        self._working_autosave_timer = QTimer(self)
        self._working_autosave_timer.setSingleShot(True)
        self._working_autosave_timer.setInterval(750)
        self._working_autosave_timer.timeout.connect(
            lambda: self._working_copy_coord.autosave_current_snapshot()
        )
        self._persistence_shutdown_timeout_ms: int = PERSISTENCE_SHUTDOWN_TIMEOUT_MS
        # The canvas retains installed event filters. Parent this one to the
        # canvas at installation so a missed close event cannot retain the dock.
        self._global_pan_filter = EditSessionPanFilter(viewer=self.viewer)

    def _init_runtime_coordinators(self) -> None:
        self._compose_mask_event_pipeline()
        self._compose_smart_add()
        self._compose_boundary_fit_apply_adapter()
        self._compose_annotation_mutation()
        self._compose_working_copy_and_undo()
        self._compose_sample_layer_lifecycle()
        self._register_per_sample_dock_port()
        self._widget_lifecycle_coord = self._make_widget_lifecycle_coordinator()
        self._compose_annotate_workflow_and_lifecycle()

    def _compose_mask_event_pipeline(self) -> None:
        self._compose_mask_events()
        self._compose_sample_lifecycle()
        self._compose_target_routing()

    def _compose_mask_events(self) -> None:
        self.nucleus_object_editor = NucleusObjectEditor(
            viewer=self.viewer,
            state=self.state,
            overlay=self.nucleus_object_overlay,
            set_status=self.set_transient_status,
            on_saved=(
                lambda nucleus_id, geometry_changed: (
                    self._annotation_mutation_coord.on_nucleus_object_saved(
                        nucleus_id,
                        geometry_changed,
                    )
                )
            ),
            on_selection_changed=(
                lambda: self._annotate_workflow_coord._on_nucleus_object_selection_changed()
            ),
            on_edit_ended=(
                lambda _nucleus_id: self.selection_overlay.thaw_and_refresh()
            ),
            suppress_mask_events=(lambda: self._annotation_mutation_coord.suppress_mask_events()),
            parent=self,
        )
        self._mask_coordinator = MaskEventCoordinator(
            state=self.state,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            get_export_section=lambda: self.export_section,
            tool_palette=self.tool_palette,
            sample_context_strip=self.sample_context_strip,
            refresh_hosted_sections=self._refresh_hosted_sections,
            relationship_timer=self._relationship_refresh_timer,
            summary_timer=self._summary_refresh_timer,
            prediction_timer=self._parent_link_prediction_timer,
            record_brush_edit=self._brush_recorder.record_brush_edit,
            snapshot_brush_object_state=self._brush_recorder.snapshot_object_state,
            link_run_folds=self._brush_recorder.take_link_run_fold,
            links_proposed_by_folded_run=self._brush_recorder.links_proposed_by_folded_run,
            capture_brush_snapshot=self._brush_recorder.capture_brush_snapshot,
            is_cilium_running=self.run_section.is_cilium_running,
            set_status=self.set_transient_status,
            update_footer_pixel_size=self.set_footer_pixel_size_badge,
            overlap_derive_timer=self._overlap_derive_timer,
            is_shutting_down=lambda: self._shutting_down,
        )
        self._status_footer_routing = StatusFooterRoutingController(
            aggregator=self._status_aggregator,
            status_label=self.status_label,
            recent_errors_log=self.recent_errors_log,
            save_tab_is_active=self._save_workflow_tab_is_active,
            refresh_workflow_summary=(lambda: self._mask_coordinator.refresh_workflow_summary()),
            popover_parent=self,
            export_section_getter=lambda: self.export_section,
        )

    # ------------------------------------------------------------------
    # Cohort workflow: the loaded folder is the working unit
    # ------------------------------------------------------------------

    def _current_cohort_session(self) -> CohortSession | None:
        """The session for the loaded cohort, or ``None`` for a lone sample.

        Derived from the loaded folder survey rather than cached eagerly, so it
        follows every load path (folder, single file, package reopen, a
        convention change that re-groups fields) without a notify hook on each.
        A cohort whose fields would collide on disk is refused once, reported,
        and treated as no cohort so the base workflow still runs. So is a
        folder whose record in the workspace CiliaML wrote: that refusal
        stays on the Load images tab for as long as the folder is loaded, because
        the person has to move the record folder before the folder can be
        used here.
        """

        survey = getattr(self.sample_loader_section, "_folder_survey", None)
        if survey is None:
            self._cohort_session = None
            self._cohort_session_survey = None
            self._stop_folder_plan()
            self._show_folder_record_refusal(None)
            return None
        if self._workspace_write_block_reason() is not None:
            # The workspace folder is refused and nothing is written into it,
            # so no record is derived there. The survey is not remembered:
            # the record is derived in the workspace chosen instead, the
            # first time it is asked for after the refusal lifts.
            self._cohort_session = None
            self._cohort_session_survey = None
            self._stop_folder_plan()
            return None
        if self._cohort_session_survey is survey:
            return self._cohort_session
        self._cohort_session_survey = survey
        self._stop_folder_plan()
        self._show_folder_record_refusal(None)
        # A newly loaded cohort's fields have not been flagged yet.
        self._cohort_persistence.reset_for_new_cohort()
        # The last folder's run rows and tally do not follow the user.
        self.run_section.run_status_panel.reset()
        self.measure_section.run_status_panel.reset()
        try:
            self._cohort_session = self._open_cohort_session(
                survey, new_run_name=self._run_routing.take_new_run_name(survey.folder)
            )
            self._planned_stored_pixel_size_decisions = (
                self._cohort_session.store.pixel_size_decisions()
            )
            self._planned_folder_chosen_sources = (
                self._cohort_session.store.folder_chosen_sources()
            )
            self._planned_plane_choices = None
            self._planned_image_channel_decisions = {}
            if cohort_scope.uses_declared_plane_bindings(self._cohort_session):
                # The record opens before the first image's channels are applied.
                # Take its choices after that load has returned, even if applying
                # the image failed: the worker will report the unreadable files.
                QTimer.singleShot(0, lambda: self._plan_loaded_multichannel_folder(survey))
            else:
                self._plan_folder_in_background(self._cohort_session)
        except CiliaMLWriteRefused as refusal:
            self._cohort_session = None
            self._show_folder_record_refusal(refusal_or_failure("Recording the folder", refusal))
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._cohort_session = None
            self.set_transient_status(
                user_facing_failure("Reading folder metadata", err)
            )
        return self._cohort_session

    def _open_cohort_session(self, survey, *, new_run_name: str | None) -> CohortSession:
        """The record of the loaded folder; a new run is started under ``new_run_name``.

        A folder that turns out to have a run already (made since New run
        looked) opens as that run, under its own name, and the footer says
        so: its edits never go on under a second name.
        """

        # The plan reads every image file, so it is made off the UI thread
        # once the record is open (_plan_folder_in_background).
        try:
            return CohortSession.for_folder(
                workspace_root=self.session.workspace_root,
                source_folder=survey.folder,
                survey=survey,
                new_run_name=new_run_name,
                plan=False,
            )
        except RunAlreadyExists as existing:
            self.set_transient_status(
                f"This folder already has a run, “{existing.run.name}”; it was opened."
            )
            return CohortSession.for_folder(
                workspace_root=self.session.workspace_root,
                source_folder=survey.folder,
                survey=survey,
                plan=False,
            )

    def _show_folder_record_refusal(self, sentence: str | None) -> None:
        """Show, or with ``None`` take away, why the loaded folder has no record here."""

        self._folder_record_refusal = sentence
        banner = getattr(self, "folder_record_refusal_banner", None)
        if banner is None:
            return
        # Set on the label itself: the sentence names a folder location,
        # which is one word to a label and longer than a banner's brief text.
        banner.message_label.setText("" if sentence is None else breakable(sentence))
        banner.setVisible(sentence is not None)

    def _folder_record_refusal_hint(self) -> str | None:
        """Why Find objects and Measure offer no folder-wide action for the loaded folder.

        Said on those tabs, beside the action that is off, while the
        folder's record in the workspace is one CiliaML wrote: the folder's
        images are then open one at a time. The Load images tab carries the whole
        sentence with the record folder's location. ``None`` otherwise.
        """

        if self._folder_record_refusal is None:
            return None
        return (
            "CiliaML wrote the workspace's record of this image folder, and CiliaSCOPE "
            "does not write into it, so its images are open one at a time. Move that "
            "record folder out of the workspace (the Load images tab names it), then "
            "start a new run on the image folder."
        )

    def _present_current_experiment_metadata(self) -> None:
        """Show the canonical metadata row for the selected folder image."""

        session = self._current_cohort_session()
        if session is None:
            self.sample_loader_section.present_experiment_metadata(None, None)
            return
        index = self.sample_loader_section._current_fov_index()
        if index < 0 or index >= session.field_count:
            self.sample_loader_section.present_experiment_metadata(None, None)
            return
        sample_id = session.sample_id_at(index)
        try:
            manifest = session.metadata_store.read()
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self.sample_loader_section.present_experiment_metadata(None, None)
            self.set_transient_status(
                user_facing_failure("Reading folder metadata", err)
            )
            return
        self.sample_loader_section.present_experiment_metadata(
            manifest,
            sample_id,
            session.metadata_store,
            session.survey.fov_groups[index].prefix,
        )

    def _declared_object_cardinality(self) -> ObjectCardinality:
        """Return the loaded package declaration or the raw-authoring default."""

        loaded = self.state.object_cardinality
        if loaded is not None:
            return loaded
        return object_cardinality_for_multiciliated(
            self._default_allow_multiple_cilia_per_nucleus()
        )

    def _default_allow_multiple_cilia_per_nucleus(self) -> bool:
        """Return the saved default applied when a raw field first becomes a package."""

        return bool(self.preference_store.current().allow_multiple_cilia_per_nucleus)

    def _allow_multiple_cilia_per_nucleus(self) -> bool:
        return self._declared_object_cardinality() == "multiple_per_nucleus"

    def _on_object_cardinality_preference_changed(self, enabled: bool) -> None:
        """Apply an explicit Settings change to a loaded package declaration.

        On an image whose working copy holds masks or a declaration that are
        not on the canvas, the setting takes effect and is remembered, and
        nothing is written: an autosave of the canvas would replace that
        working copy, and a folder write would stamp the package as newer
        than it. The restore action then brings the masks back with the
        setting chosen here, and the image is written with both.
        """

        declared = object_cardinality_for_multiciliated(bool(enabled))
        if self._unrestored_work_would_be_buried():
            self._cardinality_chosen_before_restore = (self._current_field_key(), declared)
            if self.state.object_cardinality is not None:
                self.state.object_cardinality = declared
            self.export_section.refresh_enabled()
            return
        if self.state.object_cardinality is None:
            # Raw authoring reads the preference directly; there is no package
            # declaration to rewrite yet.
            return
        if declared == self.state.object_cardinality:
            return
        self.state.object_cardinality = declared
        self._mask_coordinator.mark_export_affecting_mutation()
        self._cohort_persistence.persist_declaration()
        self._working_copy_coord.schedule_autosave()
        self.export_section.refresh_enabled()

    def _measure_current_folder(self, result_dir: Path) -> None:
        """Flush the current hand edit, then start the all-images measure.

        A folder that cannot take the run is refused before the edit is
        written; the run directory is made only once the edit is in the
        folder, so a measure that cannot start leaves no empty one behind.
        """

        output_issue = measurement_output_directory_issue(result_dir)
        if output_issue is not None:
            self.set_transient_status(output_issue)
            self.measure_section._refresh_run_state()
            return
        if not self._prepare_folder_measurement():
            return
        try:
            prepare_empty_measurement_output_directory(result_dir)
        except MeasurementOutputDirectoryError as error:
            self.set_transient_status(refusal_or_failure("Preparing the results folder", error))
            self.measure_section._refresh_run_state()
            return
        self._cohort_scope_controller.measure(
            scope="all",
            profile_path=self.measure_section._measurement_profile_path(),
            minimum_nucleus_diameter_um=(
                self.measure_section.stated_minimum_nucleus_diameter_for_run()
            ),
            confluence_area=self.measure_section.confluence_area_for_run(),
            excluded_edges=self.measure_section.excluded_edges_for_run(),
            minimum_cilium_length_um=self.measure_section.minimum_cilium_length_for_run(),
            result_dir=result_dir,
        )

    def _prepare_folder_measurement(self) -> bool:
        """Write the open image's queued edit before a folder measure reads the folder.

        False when it could not be written. A refused or failed write has
        already said why in the footer; otherwise (an edit still open, no
        folder image on the canvas) the footer says the folder was not
        measured and why.
        """

        if self._cohort_persistence.prepare_folder_measurement():
            return True
        if not self._cohort_persistence.write_refused():
            self.set_transient_status(_UNSAVED_EDITS_HOLD_FOLDER_MEASURE)
        return False

    def _make_cohort_field_persistence(self) -> CohortFieldPersistence:
        return CohortFieldPersistence(
            ports=CohortFieldPersistencePorts(
                current_session=self._current_cohort_session,
                current_field_index=lambda: self.sample_loader_section._current_fov_index(),
                state=self.state,
                build_snapshot=lambda: self._working_copy_coord.build_snapshot(),
                current_source_fingerprint=(
                    lambda: self._working_copy_coord.current_source_fingerprint()
                ),
                sample_loader_export_port=self.sample_loader_export_port,
                plugin_version=provenance_version,
                present_object_cardinality=(
                    lambda cardinality: self.settings_section.present_object_cardinality(
                        cardinality
                    )
                ),
                measure_section=lambda: self.measure_section,
                compare_section=lambda: self.compare_tab_section,
                image_list=lambda: self.image_list,
                set_transient_status=self.set_transient_status,
                confirm_transient_status=self.confirm_transient_status,
                transient_status_text=(
                    lambda: self._status_aggregator.message_for("transient_action")
                ),
                show_stored_masks_notice=(
                    lambda text: self.annotate_section.show_stored_masks_notice(text)
                ),
                refresh_folder_views=self._refresh_folder_views,
                refresh_mask_gates=self.refresh_section_preconditions,
                field_written=lambda sample_id: self._on_folder_field_written(sample_id),
                ask_about_masks_not_in_folder=(
                    lambda reason: self._ask_about_masks_not_in_folder(reason)
                ),
                masks_present=lambda: self._masks_present(),
                masks_erased=lambda: self._masks_erased_from_folder(),
                unsaved_edit_open=lambda: bool(self._fov_dirty),
                settle_open_edit=lambda reason: self._sample_change_coord.settle_open_edit(
                    reason
                ),
                edit_open=lambda: bool(
                    getattr(self, "_edit_session_coord", None) is not None
                    and (
                        self._edit_session_coord.session.is_active
                        or self._edit_session_coord.object_edit_is_active
                    )
                ),
                cohort_mutation_suppressed=(
                    lambda: self._lifecycle.cohort_mutation_suppressed
                ),
                suppress_cohort_mutations=lambda: self._lifecycle.suppress_cohort_mutations(),
                inference_running=(
                    lambda: (
                        self.run_section.is_nucleus_running()
                        or self.run_section.is_cilium_running()
                    )
                ),
                folder_run_busy=(
                    lambda: (
                        self._cohort_scope_controller is not None
                        and self._cohort_scope_controller.is_busy()
                    )
                ),
                apply_restored_payload=(
                    self.sample_loader_section.apply_restored_package_payload
                ),
                channel_stains_of_image_alone=(
                    self.sample_loader_section.channel_stains_named_for_this_image
                ),
                channels_not_measured_of_image_alone=(
                    self.sample_loader_section.channels_not_measured_for_this_image
                ),
                cilium_model_channel_of_image_alone=(
                    self.sample_loader_section.cilium_model_channel_for_this_image
                ),
            ),
            timer=QTimer(self),
        )

    def _compose_sample_lifecycle(self) -> None:
        self._cohort_switch_persistence = CohortSwitchPersistence(
            # Persisting a field on the way out re-asserts its edited flag when
            # the user edited it while this cohort was loaded: a background
            # predict that reached a hand-edited-but-not-yet-materialized field
            # can have overwritten its record to "predicted", and materializing
            # here as edited=False would leave the correction unprotected
            # against a later pass.
            materialize_current=self._cohort_persistence.materialize_before_switch,
            has_package=self._cohort_persistence.has_package,
            restore_from_store=self._cohort_persistence.restore_field,
            shown_without_its_package=self._keep_identity_of_unread_package,
        )
        self._lifecycle = SampleLifecycleCoordinator(
            state=self.state,
            session=self.session,
            cohort_session_provider=self._current_cohort_session,
            switch_persistence=self._cohort_switch_persistence,
            current_fov_index=lambda: self.sample_loader_section._current_fov_index(),
            sample_loader_export_port=self.sample_loader_export_port,
            sample_load_application_port=self.sample_load_application_port,
            mask_schema_section=self.mask_schema_section,
            instance_edit_section=self.instance_edit_section,
            closed_contour_section=self.closed_contour_section,
            cilium_trace_section=self.cilium_trace_section,
            get_export_section=lambda: self.export_section,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            run_section=self.run_section,
            metadata_section=self.metadata_section,
            smart_add_section=self.smart_add_section,
            target_radio=self.target_radio,
            tool_palette=self.tool_palette,
            train_tab=self.train_tab_section,
            mask_coordinator=self._mask_coordinator,
            workspace_history=self.workspace_history,
            selection_overlay=self.selection_overlay,
            set_status=self.set_transient_status,
            on_annotation_mutated=lambda: self._annotation_mutation_coord.on_annotation_mutated(),
            notify_cohort_edit=self._cohort_persistence.mark_current_field_edited,
            connect_mask_content_events=(
                lambda: self._annotation_mutation_coord.connect_mask_content_events()
            ),
            refresh_save_empty_state=self._refresh_save_empty_state_visibility,
            refresh_annotate_target_hint=lambda: (
                self._target_router.refresh_annotate_target_hint()
            ),
            refresh_workflow_summary=lambda: self._mask_coordinator.refresh_workflow_summary(),
            refresh_basal_tab_availability=self._refresh_basal_tab_availability,
            schedule_parent_link_prediction=(
                lambda: self._mask_coordinator.schedule_parent_link_prediction()
            ),
            refresh_palette_action_state=lambda: (
                self._target_router.refresh_palette_action_state()
            ),
            refresh_tool_palette_enablement=(
                lambda: self._mask_coordinator.refresh_tool_palette_enablement()
            ),
            clear_edit_session_history=(
                lambda: (
                    self._edit_session_coord.session.clear_history()
                    if self._edit_session_coord is not None
                    else None
                )
            ),
            cancel_smart_add_run=lambda: self._smart_add_coordinator.cancel_smart_add_run(),
            uninstall_smart_add_callbacks=(
                lambda: self._smart_add_coordinator.uninstall_smart_add_callbacks()
            ),
            clear_smart_add_preview=lambda: self._smart_add_coordinator.clear_smart_add_preview(),
            disconnect_mask_events=lambda: self._annotation_mutation_coord.disconnect_mask_events(),
            stop_timers=lambda: (
                self._relationship_refresh_timer.stop(),
                self._summary_refresh_timer.stop(),
                self._parent_link_prediction_timer.stop(),
                self._working_autosave_timer.stop(),
            ),
            clear_smart_add_histories=(
                lambda: (
                    self._smart_add_coordinator.clear_histories(),
                    self._livewire_tool.clear_history(),
                )
            ),
            set_smart_add_overlap_context=(
                lambda _v: self._smart_add_coordinator.clear_overlap_context()
            ),
            set_filtered_nucleus_context=(
                lambda _v: self._smart_add_coordinator.clear_filtered_nucleus_context()
            ),
            set_fov_dirty=lambda v: setattr(self, "_fov_dirty", v),
            prepare_sample_change=(
                lambda reason, **kwargs: self._sample_change_coord.prepare_sample_change(
                    reason,
                    **kwargs,
                )
            ),
            clear_brush_snapshots=lambda: (
                self._brush_recorder.clear_snapshot("cilium"),
                self._brush_recorder.clear_snapshot("nucleus"),
            ),
            clear_brush_histories=lambda: self._brush_recorder.clear_all_histories(),
            persistence_source_changed=(
                lambda: (
                    self._sample_change_coord.on_source_changed(),
                    self._working_copy_coord.on_source_changed(),
                    self._on_loaded_image_source_changed(None),
                )
            ),
            keep_mask_author=lambda package: self._working_copy_coord.keep_package_mask_author(
                package
            ),
            persistence_package_source_changed=(
                lambda package_root: (
                    self._sample_change_coord.on_source_changed(),
                    self._working_copy_coord.on_source_changed(
                        package_root=package_root,
                    ),
                    self._on_loaded_image_source_changed(package_root),
                )
            ),
        )

    def _compose_target_routing(self) -> None:
        self.sample_lifecycle = self._lifecycle
        self._target_router = AnnotateTargetRouter(
            state=self.state,
            viewer=self.viewer,
            mask_schema_section=self.mask_schema_section,
            instance_edit_section=self.instance_edit_section,
            closed_contour_section=self.closed_contour_section,
            selection_overlay=self.selection_overlay,
            smart_add_section=self.smart_add_section,
            livewire_section=self.livewire_section,
            tool_palette=self.tool_palette,
            target_radio=self.target_radio,
            nucleus_object_editor=self.nucleus_object_editor,
            click_to_select_bindings=self._click_to_select_bindings,
            get_hint_label=lambda: self.annotate_target_hint_label,
            get_workflow_tabs=lambda: self.workflow_tabs,
            get_workflow_tab_indices=lambda: self.workflow_tab_indices,
            get_active_sub_section=lambda: self.annotate_section.active_sub_section(),
            get_target_tool_handlers=lambda: self._target_tool_handlers,
            get_tool_hooks_by_name=lambda: self._tool_hooks_by_name,
            cancel_smart_add_run=lambda: self._smart_add_coordinator.cancel_smart_add_run(),
            uninstall_smart_add_callbacks=(
                lambda: self._smart_add_coordinator.uninstall_smart_add_callbacks()
            ),
            clear_smart_add_preview=lambda: self._smart_add_coordinator.clear_smart_add_preview(),
            set_status=self.set_transient_status,
            set_smart_add_overlap_context=(
                lambda _v: self._smart_add_coordinator.clear_overlap_context()
            ),
            cancel_livewire_outline=lambda: self._livewire_tool.cancel_livewire_outline(),
            capture_brush_snapshot=lambda t: self._brush_recorder.capture_brush_snapshot(t),
            mask_coordinator_refresh_tool_palette_enablement=(
                lambda: self._mask_coordinator.refresh_tool_palette_enablement()
            ),
            can_reject_latest_smart_add=(
                lambda: self._smart_add_coordinator.can_reject_latest_smart_add()
            ),
            set_filtered_nucleus_context=(
                lambda _v: self._smart_add_coordinator.clear_filtered_nucleus_context()
            ),
        )
        self._annotate_selection_owner = AnnotateSelectionOwner(
            router=self._target_router,
        )
        self.interaction_controller = InteractionController(
            self._annotate_selection_owner,
            parent=self,
            state=self.state,
            viewer=self.viewer,
        )
        self.viewer_layer_controller = ViewerLayerController(
            self.viewer,
            interaction_controller=self.interaction_controller,
        )
        self.sample_loader_section.viewer_layer_controller = self.viewer_layer_controller
        self.linking_section.viewer_layer_controller = self.viewer_layer_controller
        self.basal_body_section.viewer_layer_controller = self.viewer_layer_controller
        self.nucleus_object_overlay._controller = self.viewer_layer_controller
        self.interaction_controller.ownership_changed.connect(
            self._annotate_workflow_coord._on_ownership_changed
        )
        self.selection_overlay._interaction_controller = self.interaction_controller
        self._target_router._interaction_controller = self.interaction_controller
        self.instance_edit_section._interaction_controller = self.interaction_controller
        self.basal_body_section.set_selection_click_handler(
            lambda layer, row, col: self._target_router.handle_mask_click(
                layer,
                row=row,
                col=col,
                modifiers=(),
                source_tab="basal",
            )
        )

    def _register_per_sample_dock_port(self) -> None:
        def prepare_sample_transition(
            reason: str,
            continuation: Callable[[], None] | None = None,
            cancellation: Callable[[], None] | None = None,
        ) -> object:
            if continuation is None and cancellation is None:
                return self._sample_change_coord.prepare_sample_change(reason)
            return self._sample_change_coord.prepare_sample_change(
                reason,
                continuation=continuation,
                cancellation=cancellation,
            )

        self._per_sample_dock_port = PerSampleDockPort(
            viewer_layers=self.viewer_layer_controller,
            session=self.session,
            active_state=lambda: self.state,
            active_sample_id=lambda: self.state.identity.sample_id,
            open_package=(
                lambda package_dir, *, guard=True: bool(
                    self.sample_loader_section.load_package(
                        package_dir,
                        guard=guard,
                    )
                )
            ),
            prepare_sample_transition=prepare_sample_transition,
            layer_removal_cancelled=(
                lambda layer: bool(
                    self._layer_lifecycle_coord.sample_layer_removal_cancelled(layer)
                )
            ),
            sample_layer_retirement_active=(
                lambda: bool(
                    self._layer_lifecycle_coord.sample_layer_retirement_active()
                )
            ),
            cilium_run=PerSampleCiliumRunPort(
                is_cilium_running=lambda: self.run_section.is_cilium_running(),
                is_nucleus_running=lambda: self.run_section.is_nucleus_running(),
                refresh_cilium_button=(lambda: self.run_section._refresh_cilium_button()),
                can_run_cilium=(lambda: self.run_section.run_cilium_button.isEnabled()),
                cilium_run_blocker_text=(lambda: self.run_section.run_cilium_button.toolTip()),
                run_cilium=lambda: self.run_section.run_cilium(),
                current_cilium_thread=lambda: self.run_section.current_cilium_thread(),
            ),
            preference_store=self.preference_store,
        )
        register_per_sample_dock_port(self.viewer, self._per_sample_dock_port)

    def _make_widget_lifecycle_coordinator(self) -> WidgetLifecycleCoordinator:
        def prepare_sample_change(reason: str) -> bool:
            outcome = self._sample_change_coord.prepare_sample_change(reason)
            return outcome == "proceed"

        return WidgetLifecycleCoordinator(
            dock_geometry=DockGeometryPort(
                widget=self,
                persist_width_timer=self._persist_width_timer,
                stop_widget_owned_timers=self._stop_widget_owned_timers,
                global_pan_filter=self._global_pan_filter,
                application_shutdown_guard=(
                    lambda: getattr(self, "_application_shutdown_guard", None)
                ),
            ),
            worker_runs=WorkerRunPort(
                # A write the folder refuses is put to the person, who may
                # supply what is missing, leave with the masks kept in the
                # working copy, or stay.
                flush_cohort_persistence=(
                    lambda: self._cohort_persistence.flush_pending()
                    or self._cohort_persistence.resolve_refused_write_on_leaving(
                        "close the widget"
                    )
                ),
                close_went_ahead=lambda: self._cohort_persistence.confirm_left(),
                close_refused=lambda: self._cohort_persistence.leave_cancelled(),
                prepare_sample_change=prepare_sample_change,
                set_status_source=self.set_status_source,
                get_train_tab=lambda: self.train_tab_section,
                run_section=self.run_section,
                basal_body_section=self.basal_body_section,
                smart_add_coordinator=self._smart_add_coordinator,
                active_measurement_thread=(
                    lambda: self.measure_section.active_measurement_thread()
                ),
                active_export_thread=(
                    lambda: (
                        self.save_tab_body.return_export_section.active_export_thread()
                        if self.save_tab_body is not None
                        else None
                    )
                ),
                folder_run_is_running=self._folder_run_is_running,
                cancel_folder_run=(
                    lambda: (
                        self._cohort_scope_controller.cancel()
                        if self._cohort_scope_controller is not None
                        else None
                    )
                ),
                active_folder_run_thread=(
                    lambda: (
                        self._cohort_scope_controller.active_thread()
                        if self._cohort_scope_controller is not None
                        else None
                    )
                ),
                shutdown_thumbnails=lambda: self.image_list.shutdown_thumbnails(),
            ),
            viewer_layer_events=ViewerLayerEventsPort(
                viewer=self.viewer,
                layer_lifecycle_coord=self._layer_lifecycle_coord,
                layer_removed_callback_sections=(
                    self.linking_section,
                    self.basal_body_section,
                    self.instance_edit_section,
                    self.closed_contour_section.session,
                    self.closed_contour_section,
                    self.run_section,
                ),
                uninstall_debug_instrumentation=self._uninstall_debug_instrumentation,
            ),
            overlay_cleanup=OverlayCleanupPort(
                selection_overlay=self.selection_overlay,
                sample_loader_section=self.sample_loader_section,
                nucleus_object_editor=self.nucleus_object_editor,
                nucleus_object_overlay=self.nucleus_object_overlay,
                cilium_overlap_overlay=self.cilium_overlap_overlay,
            ),
            preferences=PreferenceStorePort(
                load_user_preferences=self.preference_store.current,
                update_and_save_preferences=self.preference_store.update,
            ),
        )

    def _compose_smart_add(self) -> None:
        self._smart_add_coordinator = SmartAddClickCoordinator(
            state=self.state,
            viewer=self.viewer,
            smart_add_section=self.smart_add_section,
            run_section=self.run_section,
            tool_palette=self.tool_palette,
            target_router=self._target_router,
            mask_coordinator=self._mask_coordinator,
            workspace_history=self.workspace_history,
            set_layer_data_without_mask_event_refresh=(
                lambda layer, data: (
                    self._annotation_mutation_coord.set_layer_data_without_mask_event_refresh(
                        layer, data
                    )
                )
            ),
            set_status=self.set_transient_status,
            record_workspace_edit=(
                lambda section_id, *, token=None: self._workspace_undo_coord.record_edit(
                    section_id, token=token
                )
            ),
            record_selection_seed=(lambda **kw: self._target_router.record_selection_seed(**kw)),
            record_selection_seed_for_result=(
                lambda **kw: self._target_router.record_selection_seed_for_result(**kw)
            ),
            restore_selection_seeds_from_layer=(
                lambda **kw: self._target_router.restore_selection_seeds_from_layer(**kw)
            ),
            refresh_after_smart_add_mutation=(
                lambda: self._annotation_mutation_coord.refresh_after_smart_add_mutation()
            ),
            refresh_tool_palette_enablement=(
                lambda: self._mask_coordinator.refresh_tool_palette_enablement()
            ),
            refresh_palette_action_state=(
                lambda: self._target_router.refresh_palette_action_state()
            ),
            refresh_annotate_target_hint=(
                lambda: self._target_router.refresh_annotate_target_hint()
            ),
            schedule_working_autosave=(lambda: self._working_copy_coord.schedule_autosave()),
            get_session_workspace_root=lambda: self.session.workspace_root,
            workspace_write_block=self._workspace_write_block_reason,
            get_active_add_session=(
                lambda target: self._annotate_workflow_coord.active_add_session_for(target)
            ),
            show_pending_add_candidate=(
                lambda target, instance_id: (
                    self._annotate_workflow_coord.show_pending_add_candidate(
                        target,
                        instance_id,
                    )
                )
            ),
        )
        self._livewire_tool = LivewireToolCoordinator(
            state=self.state,
            viewer=self.viewer,
            livewire_section=self.livewire_section,
            tool_palette=self.tool_palette,
            target_layer_for=self._target_router.target_layer_for,
            find_image_layer_for_marker=partial(image_layer_for_marker, self.state),
            mask_coordinator=self._mask_coordinator,
            record_workspace_edit=(
                lambda section_id: self._workspace_undo_coord.record_edit(section_id)
            ),
            set_status=self.set_transient_status,
            refresh_palette_action_state=(
                lambda: self._target_router.refresh_palette_action_state()
            ),
            get_editable_nucleus_layer=(
                lambda: self._annotate_workflow_coord._editable_nucleus_layer_for_geometry_tool()
            ),
            get_editable_nucleus_instance_id=(
                lambda: (
                    self._annotate_workflow_coord._editable_nucleus_instance_id_for_geometry_tool()
                )
            ),
        )

    def _compose_boundary_fit_apply_adapter(self) -> None:
        self._boundary_fit_apply_adapter = BoundaryFitApplyAdapter(
            closed_contour_section=self.closed_contour_section,
            cilium_trace_section=self.cilium_trace_section,
        )

    def _trace_width_source_um(self) -> float:
        pane = self.brush_options_pane
        if pane is not None:
            return float(pane.size_um)
        from ciliascope.instance_edit import default_brush_size_um

        return default_brush_size_um("cilium")

    def _compose_annotation_mutation(self) -> None:
        self._annotation_mutation_coord = AnnotationMutationCoordinator(
            state=self.state,
            target_router=self._target_router,
            brush_recorder=self._brush_recorder,
            selection_overlay=self.selection_overlay,
            instance_edit_section=self.instance_edit_section,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            get_export_section=lambda: self.export_section,
            mask_coordinator=self._mask_coordinator,
            smart_add_coordinator=self._smart_add_coordinator,
            edit_session_coordinator=lambda: getattr(
                self,
                "_edit_session_coord",
                None,
            ),
            working_copy_section=lambda: getattr(
                self,
                "working_copy_section",
                None,
            ),
            set_fov_dirty=lambda value: setattr(self, "_fov_dirty", value),
            schedule_working_autosave=(
                lambda **change: self._working_copy_coord.schedule_autosave(**change)
            ),
            notify_cohort_edit=self._cohort_persistence.mark_current_field_edited,
            unrestored_work_would_be_buried=lambda: self._unrestored_work_would_be_buried(),
            notify_cohort_relabel=self._cohort_persistence.channel_labels_changed,
        )
        self._disconnected_pieces = DisconnectedPiecesCoordinator(
            state=self.state,
            loader_section=self.sample_loader_section,
            mask_coordinator=self._mask_coordinator,
            instance_edit_section=self.instance_edit_section,
            activate_cilium_target=lambda: self.target_radio.activate("cilium"),
            store_split=self._store_split_made_on_reading,
            current_field_id=lambda: (self._current_field_key() or (None,))[0],
            show_masks_note=lambda text, labels, target: (
                self.annotate_section.show_split_fragments_note(text, labels, target)
            ),
            set_status=self.set_transient_status,
            defer=lambda callback: QTimer.singleShot(0, callback),
            edit_is_open=lambda: self._edit_session_coord.session.is_active,
        )
        self.sample_loader_section.load_time_splits_applied.connect(
            self._disconnected_pieces.on_load_time_splits
        )
        self._mask_coordinator.set_stroke_not_kept_notice(
            lambda text: self.annotate_section.show_stroke_not_kept_notice(text)
        )

    def _compose_working_copy_and_undo(self) -> None:
        self._working_copy_coord = WorkingCopyCoordinator(
            state=self.state,
            session=self.session,
            viewer=self.viewer,
            working_autosave_timer=self._working_autosave_timer,
            sample_loader_section=self.sample_loader_section,
            sample_loader_export_port=self.sample_loader_export_port,
            sample_load_application_port=self.sample_load_application_port,
            viewer_layer_controller=self.viewer_layer_controller,
            instance_edit_section=self.instance_edit_section,
            closed_contour_section=self.closed_contour_section,
            get_export_section=lambda: self.export_section,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            run_section=self.run_section,
            nucleus_object_overlay=self.nucleus_object_overlay,
            cilium_overlap_overlay=self.cilium_overlap_overlay,
            nucleus_object_editor=self.nucleus_object_editor,
            lifecycle=self._lifecycle,
            mask_coordinator=self._mask_coordinator,
            selection_overlay=self.selection_overlay,
            status=self.set_transient_status,
            confirm_status=self.confirm_transient_status,
            withdraw_confirmation=self.withdraw_transient_confirmation,
            workspace_write_block=self._workspace_write_block_reason,
            show_save_refusal=lambda reason: self.image_list.set_working_copy_refusal(reason),
            prepare_sample_change=(
                lambda reason, **kwargs: self._sample_change_coord.prepare_sample_change(
                    reason,
                    **kwargs,
                )
            ),
            exit_annotate_workflow_to_neutral=(
                self._annotate_workflow_coord._exit_annotate_workflow_to_neutral
            ),
            connect_mask_content_events=(
                self._annotation_mutation_coord.connect_mask_content_events
            ),
            disconnect_mask_content_events=(self._annotation_mutation_coord.disconnect_mask_events),
            refresh_annotate_entry_panel=self._annotate_workflow_coord._refresh_annotate_entry_panel,
            refresh_save_empty_state=self._set_save_empty_state_visibility,
            active_edit_session_is_running=(
                lambda: bool(
                    self._edit_session_coord is not None
                    and (
                        self._edit_session_coord.session.is_active
                        or self._edit_session_coord.object_edit_is_active
                    )
                )
            ),
            edit_session_coordinator=lambda: getattr(
                self,
                "_edit_session_coord",
                None,
            ),
            working_copy_section=lambda: getattr(
                self,
                "working_copy_section",
                None,
            ),
            set_fov_dirty=self._working_copy_caught_up_or_not,
            transient_input_issue=self._active_trace_transient_input_issue,
            is_shutting_down=lambda: self._shutting_down,
            cilium_label_style=self._style_cilium_label_layer,
            confirm_different_host_takeover=self._confirm_different_host_recovery_takeover,
            set_recovery_editable=self._set_recovery_editable,
            object_cardinality_provider=self._declared_object_cardinality,
        )
        self._workspace_undo_coord = WorkspaceUndoCoordinator(
            history=self.workspace_history,
            state=self.state,
            instance_edit_section=self.instance_edit_section,
            closed_contour_section=self.closed_contour_section,
            cilium_trace_section=self.cilium_trace_section,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            smart_add_section=self.smart_add_section,
            brush_recorder=self._brush_recorder,
            smart_add_coordinator=self._smart_add_coordinator,
            livewire_tool=self._livewire_tool,
            mask_coordinator=self._mask_coordinator,
            selection_overlay=self.selection_overlay,
            target_router=self._target_router,
            workspace_undo_button=lambda: getattr(
                self,
                "workspace_undo_button",
                None,
            ),
            show_run_tab=self._show_run_tab,
            on_instance_edit_applied=(self._annotate_workflow_coord._on_instance_edit_applied),
            on_split_state_changed=self._annotate_workflow_coord._on_split_state_changed,
            on_closed_contour_edit_recorded=(
                self._annotate_workflow_coord._on_closed_contour_edit_recorded
            ),
            on_annotation_mutated=(self._annotation_mutation_coord.on_user_annotation_mutated),
        )

    def _compose_sample_layer_lifecycle(self) -> None:
        self._layer_lifecycle_coord = SampleLayerLifecycleCoordinator(
            state=self.state,
            viewer=self.viewer,
            viewer_layer_controller=self.viewer_layer_controller,
            sample_loader_section=self.sample_loader_section,
            sample_load_application_port=self.sample_load_application_port,
            instance_edit_section=self.instance_edit_section,
            linking_section=self.linking_section,
            basal_body_section=self.basal_body_section,
            closed_contour_section=self.closed_contour_section,
            get_export_section=lambda: self.export_section,
            run_section=self.run_section,
            lifecycle=self._lifecycle,
            smart_add_coordinator=self._smart_add_coordinator,
            livewire_tool=self._livewire_tool,
            brush_recorder=self._brush_recorder,
            workspace_undo_coordinator=self._workspace_undo_coord,
            mask_coordinator=self._mask_coordinator,
            selection_overlay=self.selection_overlay,
            nucleus_object_editor=self.nucleus_object_editor,
            nucleus_object_overlay=self.nucleus_object_overlay,
            cilium_overlap_overlay=self.cilium_overlap_overlay,
            edit_session_coordinator=lambda: getattr(
                self,
                "_edit_session_coord",
                None,
            ),
            channel_sibling_drag_drop_chooser=(
                lambda path, siblings: self._channel_sibling_drag_drop_chooser(
                    path,
                    siblings,
                )
            ),
            prepare_sample_change=(
                lambda reason, **kwargs: self._sample_change_coord.prepare_sample_change(
                    reason,
                    **kwargs,
                )
            ),
            set_transient_status=self.set_transient_status,
            hold_until_workspace_chosen=self._hold_until_workspace_chosen,
            reader_layers_changed=self._show_images_waiting,
            connect_mask_content_events=(
                self._annotation_mutation_coord.connect_mask_content_events
            ),
            disconnect_mask_events=lambda: self._annotation_mutation_coord.disconnect_mask_events(),
            disconnect_nucleus_mask_events=lambda: (
                self._annotation_mutation_coord.disconnect_nucleus_mask_events()
            ),
            suppress_mask_events=self._annotation_mutation_coord.suppress_mask_events,
            on_annotation_mutated=(self._annotation_mutation_coord.on_user_annotation_mutated),
            refresh_save_empty_state=self._refresh_save_empty_state_visibility,
            refresh_workspace_undo_button=self._workspace_undo_coord.refresh_undo_button,
            removal_snapshots=self._sample_layer_removal_snapshots,
        )

    def _compose_annotate_workflow_and_lifecycle(self) -> None:
        self.livewire_section.trace_saved.connect(self._livewire_tool.on_livewire_trace_saved)
        self.livewire_section.trace_cancelled.connect(self._livewire_tool.on_livewire_cancelled)
        self.livewire_section.anchor_removed.connect(self._livewire_tool.on_livewire_anchor_removed)
        self._annotate_workflow_coord._register_palette_owners()

    def _init_coord_dependent_sections(self) -> None:
        self.working_copy_section = WorkingCopySection(
            working_copy_coord=self._working_copy_coord,
        )
        self.export_section = ExportSection(
            viewer=self.viewer,
            state=self.state,
            export_root=self.session.package_export_root,
            workspace_root=self.session.workspace_root,
            sample_loader_export_port=self.sample_loader_export_port,
            mask_coordinator=self._mask_coordinator,
            working_copy_coord=self._working_copy_coord,
            working_copy_pending=self.working_copy_section.is_pending,
            pre_finalize_snapshot_provider=self._working_copy_coord.build_snapshot,
            create_cilium_mask=(lambda: self._start_mask_creation_from_save("cilium")),
            transient_input_issue=self._export_transient_input_issue,
            activate_workflow_tab=self.activate_workflow_tab,
            activate_blocker_entry=self.activate_save_blocker_entry,
            can_activate_workflow_tab=self.can_activate_workflow_tab,
            set_export_blocker_status=(
                lambda message, full_text=None: self.set_status_source(
                    "export_blocker", message, full_text
                )
            ),
            load_preferences=self.preference_store.current,
            declaration_changed=self._cohort_persistence.persist_declaration,
        )
        self._workspace_preference_routing = WorkspacePreferenceRoutingController(
            session=self.session,
            export_section_getter=lambda: self.export_section,
            metadata_section_getter=lambda: self.metadata_section,
            settings_section_getter=lambda: self.settings_section,
            sync_header_sample_switcher=self._sync_header_sample_switcher,
            sync_export_annotations_roots=lambda: (
                self.save_tab_body is not None
                and self.save_tab_body.sync_export_roots()
            ),
        )
        self.export_section.set_mask_paint_refresh_deferred(True)
        # Measure reads the same live state, identity/calibration port, and
        # measurement-output preference the Save surface receives, but runs on
        # the current masks with no finalized package on disk.
        stored_measurement_output = (
            self.preference_store.current().measurement_output_dir
        )
        self.measure_section = MeasureSection(
            state=self.state,
            sample_loader_export_port=self.sample_loader_export_port,
            viewer=self.viewer,
            automatic_measurement_output_root=default_measurement_output_root(
                stored=stored_measurement_output,
                workspace_root=self.session.workspace_root,
            ),
            measurement_freshness_revision=(lambda: self._mask_coordinator.current_export_revision),
            measurement_mask_signature=(
                lambda: self._mask_coordinator.current_measurement_mask_signature()
            ),
            note_measurement_recorded=self._mask_coordinator.note_measurement_succeeded,
            folder_provider=lambda: self._current_cohort_session(),
            measure_folder=self._measure_current_folder,
            # The scope controller is built after this section; until then a
            # folder measure cannot start, and the refresh that runs during
            # construction must say so rather than fail.
            measure_folder_availability=(
                lambda: (
                    self._cohort_scope_controller.measure_availability()
                    if self._cohort_scope_controller is not None
                    else (False, "Start or load a run to measure every image.")
                )
            ),
            folder_run_is_running=(
                lambda: (
                    self._cohort_scope_controller.is_busy()
                    if self._cohort_scope_controller is not None
                    else False
                )
            ),
            open_surface=self.activate_tab,
            stop_folder_run=lambda: self._cohort_scope_controller.cancel(),
            open_image=self._open_folder_image,
        )
        self.run_section.nucleus_min_diameter_spin.valueChanged.connect(
            lambda _value: self.measure_section.refresh_find_settings()
        )
        # A settled run refreshes the workflow summary so dependent surfaces
        # reflect the run that just completed without waiting for the next
        # mask edit to trigger a summary refresh.
        self.measure_section.measurement_finished.connect(
            self._mask_coordinator.refresh_workflow_summary
        )
        # A live measurement claims the canonical output directory while it
        # runs; re-run the folder gates on the busy transition so Measure all
        # disables (and says why) without waiting for the next mask edit.
        self.measure_section.measurement_busy_changed.connect(
            lambda _busy: self.refresh_section_preconditions()
        )
        # A results-row anchor redraws the selection overlay, the same way the
        # review and instance-edit sections drive it from their selections.
        self.measure_section.selection_changed.connect(self.selection_overlay.refresh)
        # A live prediction lands the current field in the cohort store so the
        # image list and a later batch pass read one canonical store. This is not
        # a hand edit, so the field is not flagged edited -- a background predict
        # pass is still free to refine an un-reviewed live prediction.
        # Connected before ``run_applied`` is emitted, which writes the open
        # image to the folder: a cilium run that found the whole cilium mask
        # makes that write record the image's cilia as found again.
        self.run_section.cilium_mask_found_whole.connect(
            self._cohort_persistence.cilium_mask_found_whole
        )
        self.run_section.run_applied.connect(self._cohort_persistence.materialize_current_field)

        # The loaded folder is the working unit: the scope controller reads the
        # working store's per-field state and runs the folder-wide predict and
        # measure actions behind Find in all images and Measure all on a
        # worker thread.
        self._cohort_scope_controller = CohortScopeController(
            owner=self,
            session_provider=self._current_cohort_session,
            pairing_provider=self._resolve_cohort_pairing,
            pairing_key_provider=lambda: (
                self.run_section.selected_cilium_profile_id(),
                self.run_section.selected_nucleus_runner_id(),
                os.environ.get("CILIASCOPE_MODEL_ROOT"),
                self.run_section.model_profiles_revision,
            ),
            pairing_readiness_provider=self._check_cohort_pairing_readiness,
            annotator_provider=(lambda: self.sample_loader_export_port.current_annotator()),
            plugin_version=provenance_version,
            status=RoutedStatusSources(self._status_footer_routing),
            is_inference_running=(
                lambda: (
                    self.run_section.is_nucleus_running() or self.run_section.is_cilium_running()
                )
            ),
            allow_multiple_cilia_per_nucleus=(self._default_allow_multiple_cilia_per_nucleus),
            packed_channel_bindings_provider=(self._current_packed_channel_bindings),
            packed_cilium_model_plane_provider=self._current_packed_cilium_model_plane,
            image_channel_decisions_provider=self._current_image_channel_decisions,
            open_image_channel_requirement=self._incomplete_channel_requirement,
            cilium_runner_kwargs_provider=(
                self.run_section.cilium_filter_overrides_for_run
            ),
            cilium_length_bounds_provider=(
                self.run_section.cilium_length_bounds_for_run
            ),
            nucleus_settings_provider=lambda: (
                self.state.filter_params.nucleus_filter,
                self.state.filter_params.nucleus_inference,
            ),
            is_live_measurement_running=self.measure_section.is_measurement_running,
            prepare_measurement_dispatch=self._prepare_folder_measurement,
            pixel_size_decisions_provider=(
                self.sample_loader_section.pixel_size_decisions
            ),
            no_session_reason=self._folder_record_refusal_hint,
            open_image_pixel_size_requirement=(
                self._open_image_masks_pixel_size_requirement
            ),
        )
        # Applying the result happens before QThread.finished clears the live
        # prediction's busy state. Re-run every external availability gate on
        # the actual busy transition so folder actions and downstream stages do
        # not retain the in-flight answer after the thread has settled.
        self.run_section.prediction_busy_changed.connect(
            self._on_live_prediction_busy_changed
        )
        # A background scope makes the predict/measure actions unavailable while
        # it runs; refresh on start and finish so their enablement tracks the run
        # rather than lagging until the next load or tab reopen.
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.run_section.refresh_controls()
        )
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.refresh_section_preconditions()
        )
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.settings_section.workspace_space.refresh_enabled()
        )
        # A folder run writes every image's package and record, so the
        # folder's channel stains are not given to the images while it goes.
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.sample_loader_section.refresh_folder_channel_stains_controls()
        )
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.sample_loader_section.refresh_folder_pixel_size_controls()
        )
        # A channel stain named on an image with masks while the run went is
        # written into the package the run left once it ends.
        self._cohort_scope_controller.busy_changed.connect(
            lambda busy: None if busy else self._cohort_persistence.apply_held_channel_labels()
        )
        # A folder run lists its images on the surface of its verb: a find on
        # Find objects, a measurement on Measure. The run's events go to the
        # panel its start chose.
        self._folder_run_panel = self.run_section.run_status_panel
        self._header_run_panel = self.run_section.run_status_panel
        self._cohort_scope_controller.run_started.connect(self._on_folder_run_started)
        # Bound methods, so Qt drops the connections with the dock.
        self._cohort_scope_controller.run_event.connect(self._on_folder_run_progress)
        self._cohort_scope_controller.run_failed.connect(self._on_folder_run_failed)
        self._cohort_scope_controller.folder_measurement_terminal.connect(
            self._on_folder_measurement_terminal
        )
        self._cohort_scope_controller.run_finished.connect(self._on_folder_run_finished)
        self._cohort_scope_controller.folder_measured.connect(
            self.measure_section.show_folder_results
        )
        self._cohort_scope_controller.folder_measured.connect(
            lambda _run_dir: self.compare_tab_section.refresh()
        )
        self._cohort_scope_controller.measurements_invalidated.connect(
            self.compare_tab_section.refresh
        )
        # The header mirrors the run status panel's header line and refreshes
        # the folder views on the same triggers as the locked landings: a
        # live run applied, a background run starting or finishing, a
        # measurement settling.
        for run_panel in (self.run_section.run_status_panel, self.measure_section.run_status_panel):
            run_panel.changed.connect(
                lambda run_panel=run_panel: self._on_run_panel_changed(run_panel)
            )
        self._folder_views_timer = QTimer(self)
        self._folder_views_timer.setSingleShot(True)
        self._folder_views_timer.setInterval(300)
        self._folder_views_timer.timeout.connect(self._refresh_folder_views)
        self._cohort_scope_controller.prediction_scope_changed.connect(self._folder_views_timer.start)
        self._cohort_scope_controller.run_event.connect(self._on_folder_run_event)
        # A folder run and a live run take turns on the status panel.
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self.run_section._refresh_find_block()
        )
        self._cohort_scope_controller.busy_changed.connect(
            lambda _busy: self._refresh_folder_views()
        )
        self.run_section.run_applied.connect(self._refresh_folder_views)
        self.measure_section.measurement_finished.connect(self._refresh_folder_views)
        self.sample_loader_section.sample_loaded.connect(
            lambda *_args: self.image_list.set_current_index(
                self.sample_loader_section._current_fov_index()
            )
        )
        # Establish (or clear) the cohort session the moment a folder, file, or
        # package loads, so the image list and scope controls find the loaded
        # cohort without waiting for some other code path to resolve it first.
        self.sample_loader_section.sample_loaded.connect(self._refresh_cohort_after_load)
        self.sample_loader_section.package_loaded.connect(self._refresh_cohort_after_load)
        self.save_tab_content = self._build_save_tab_content()

    def _on_live_prediction_busy_changed(self, busy: bool) -> None:
        """Refresh only the gates whose answer depends on live prediction."""

        if not busy:
            # The result was already applied and materialized before the worker
            # thread settled. Refresh downstream stages once, at that terminal
            # boundary, instead of repeating the broad pass at run start.
            self.refresh_section_preconditions()
            # A channel stain named while the model ran is written now.
            self._cohort_persistence.apply_held_channel_labels()

    def _plan_loaded_multichannel_folder(self, survey) -> None:
        current = self._cohort_session
        if (
            current is not None and current.survey is survey
            and self._planned_plane_choices is None
        ):
            self._plan_folder_in_background(current)

    def _refresh_cohort_after_load(self, *_args) -> None:
        session = self._current_cohort_session()
        if session is not None and cohort_scope.uses_declared_plane_bindings(session):
            self._plan_loaded_multichannel_folder(session.survey)
            session = self._cohort_session
        if session is not None and self._workspace_write_block_reason() is None:
            self._recent_folders().record_open(
                source_folder=session.source_folder,
                name=session.name,
                store_dir=session.output_dir,
            )
        # The refresh below only reads, and runs no event loop.
        with self._open_folder_statuses_read_once():
            self._present_current_experiment_metadata()
            self._refresh_skip_report(session)
            self._refresh_folder_views()
            self.refresh_section_preconditions()

    def _open_image_masks_pixel_size_requirement(self) -> str | None:
        """The pixel-size step the open image's masks are waiting on, if any.

        ``Set the pixel size`` while
        the image on the canvas has masks and no pixel size: such masks are
        not written to the folder, so a folder action that finds no stored
        masks names this step, not the drawing of masks. ``None`` when the
        image has a pixel size or no masks.
        """

        if self.state.pixel_size.value is not None:
            return None
        has_masks = any(
            self._mask_layer_has_objects(layer)
            for layer in (
                self.state.layers.mask_layer,
                self.state.layers.nucleus_mask_layer,
            )
            if layer is not None
        )
        if not has_masks:
            return None
        return pixel_size_requirement()

    def _on_stored_pixel_size_refused(self) -> None:
        """Bring the actions that wait on a pixel size up to date.

        The open image's saved sample recorded a pixel size outside the
        accepted range, so the image now has none: Find objects and Measure
        say so on their buttons.
        """

        self.run_section.refresh_controls()
        self.refresh_section_preconditions()

    def _stored_pixel_size_decisions(self) -> dict:
        """The pixel-size decisions the open folder's stored packages record, by image.

        Empty while no folder record is open. Read for the load form, whose
        own decisions for the folder's images start from these.
        """

        session = self._current_cohort_session()
        if session is None:
            return {}
        return session.store.pixel_size_decisions()

    def _recorded_field_settings(self, source_paths):
        """What the open folder records for an image it holds no package of, by its files.

        ``None`` while no folder record is open, and for files that are not
        an image of it.
        """

        session = self._current_cohort_session() if source_paths else None
        if session is None:
            return None
        try:
            return session.store.field_settings_of_image(source_paths[0])
        except CarriedMarkerDefinitionRefused as refusal:
            # The record is not used: read without the marker definitions it
            # carries, its stains would mean something else.
            self.set_transient_status(
                "This image's saved settings could not be read.", full_text=refusal_or_failure("Reading the saved settings", refusal)
            )
            return None

    def _carried_markers_of_image(self, source_paths):
        """The marker definitions the open folder's records of an image carry, by its files.

        A lab's own markers, with which the folder's channel stains, the
        image's saved settings or its package name a channel; this machine's
        marker library may lack them. Empty while no folder record is open
        and for files that are not an image of it. ``None`` when a record's
        definitions cannot be read, or give a marker another category or
        bindability than this machine's; the footer says why.
        """

        # The folder's record is derived here when the folder's first image
        # opens, before anything else has asked for it.
        session = self._current_cohort_session()
        if session is None or not source_paths:
            return ()
        sample_id = session.store.sample_id_of_image(source_paths[0])
        if sample_id is None:
            return ()
        try:
            return session.store.carried_marker_entries_of(sample_id)
        except CarriedMarkerDefinitionRefused as refusal:
            self.set_transient_status(
                "This folder's marker definitions could not be used.", full_text=refusal_or_failure("Reading the marker definitions", refusal)
            )
            return None

    def _folder_channel_stains_of_image(
        self, channel_paths: tuple[Path, ...]
    ) -> tuple[dict[int, str], tuple[int, ...]]:
        """The open folder's channel assignment for the image with these channel files, by position.

        Empty while no folder record is open, for files that are not an
        image of it, for an image with a package, and when the folder
        records no assignment for the image's channel layout.
        """

        session = self._current_cohort_session()
        if session is None or not channel_paths:
            return {}, ()
        try:
            assignment = session.store.folder_channel_stains_of_image(
                sorted(channel_paths)[0], file_reads=session.file_reads
            )
        except CarriedMarkerDefinitionRefused as refusal:
            self.set_transient_status(
                "The folder's channel stains could not be read.", full_text=refusal_or_failure("Reading the channel stains", refusal)
            )
            return {}, ()
        if assignment is None:
            return {}, ()
        return assignment.by_position(
            channel_paths, session.survey.convention, file_reads=session.file_reads
        )

    def _folder_cilium_model_channel_of_image(self, channel_paths: tuple[Path, ...]) -> int | None:
        """The position the open folder's channel assignment names as the one the cilium model reads.

        ``None`` under the same conditions as
        :meth:`_folder_channel_stains_of_image` gives no assignment, and when
        the assignment names no such channel.
        """

        session = self._current_cohort_session()
        if session is None or not channel_paths:
            return None
        try:
            assignment = session.store.folder_channel_stains_of_image(
                sorted(channel_paths)[0], file_reads=session.file_reads
            )
        except CarriedMarkerDefinitionRefused:
            # The stains themselves are refused with the footer's sentence by
            # the read of the assignment; the name goes with them.
            return None
        if assignment is None:
            return None
        return assignment.cilium_model_channel_position(
            channel_paths, session.survey.convention, file_reads=session.file_reads
        )

    def _stains_other_images_take(
        self, channel_paths: tuple[Path, ...]
    ) -> tuple[dict[int, str], tuple[int, ...]] | None:
        """The stains the open folder's other images with these channel files take, by position.

        The answer is the folder's: what a folder run plans for an image of
        the layout with nothing recorded for it alone
        (:meth:`~ciliascope.cohort.CohortWorkingStore.stains_taken_by_images_like`),
        given the plane declaration a run over a folder of OME-TIFFs is
        given. ``None`` while no folder record is open, for files that are
        not an image of it, for an image without a channel layout, and when
        the image's file or the folder's channel stains cannot be read.
        """

        session = self._current_cohort_session()
        if session is None or not channel_paths:
            return None
        try:
            return session.store.stains_taken_by_images_like(
                channel_paths, plane_bindings=self._folder_plane_bindings(session),
                file_reads=session.file_reads,
            )
        except CarriedMarkerDefinitionRefused as refusal:
            self.set_transient_status(
                "The folder's channel stains could not be read.", full_text=refusal_or_failure("Reading the channel stains", refusal)
            )
            return None
        except (OSError, ValueError):
            return None

    def _cilium_model_channel_other_images_take(
        self, channel_paths: tuple[Path, ...]
    ) -> int | None:
        """The position the open folder's other images with these channel files read cilia on by its record.

        The channel the folder's assignment for the layout names, whether
        or not the open image has saved masks (its package names its own).
        ``None`` while no folder record is open, for files that are not an
        image of it, and when the assignment names no channel.
        """

        session = self._current_cohort_session()
        if session is None or not channel_paths:
            return None
        try:
            assignment = session.store.folder_channel_stains_of_layout(
                sorted(channel_paths)[0], file_reads=session.file_reads
            )
        except CarriedMarkerDefinitionRefused:
            return None
        if assignment is None:
            return None
        return assignment.cilium_model_channel_position(
            channel_paths, session.survey.convention, file_reads=session.file_reads
        )

    def _folder_channel_reach(self, channel_paths: tuple[Path, ...]) -> FolderChannelReach | None:
        """Which other images of the open folder share the channel layout of these files.

        ``None`` while no folder record is open, for files that are not an
        image of it, and for an image without a channel layout.
        """

        session = self._current_cohort_session()
        if session is None or not channel_paths:
            return None
        first = sorted(channel_paths)[0]
        layout = session.store.channel_layout_of_image(first, file_reads=session.file_reads)
        if layout is None:
            return None
        images = session.store.images_of_channel_layout(layout, file_reads=session.file_reads)
        current = session.store.sample_id_of_image(first)
        return FolderChannelReach(
            others_taking=sum(1 for sample_id in images.taking if sample_id != current),
            others_with_own=sum(
                1 for sample_id in images.with_own_stains if sample_id != current
            ),
        )

    def _files_of_open_packaged_image(self) -> tuple[Path, ...] | None:
        """The open folder image's files, when it was opened from its saved masks.

        A package opened in the dock names its channels after the sample,
        not after the files they came from, so the folder's channel layout
        is read from the image's own files. Given only when the package
        holds each channel of that layout at its file position
        (:meth:`~ciliascope.cohort.CohortWorkingStore.package_holds_every_channel`);
        ``None`` while no folder is open, for an image opened from its
        files, and for a package that does not, whose channels cannot be
        named by their position in the files.
        """

        current = self._cohort_persistence.current_field()
        if current is None:
            return None
        session, sample_id = current
        files = session.store.image_files(sample_id)
        opened = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        if not files or opened == files:
            return None
        layout = session.store.channel_layout_of_image(sorted(files)[0], file_reads=session.file_reads)
        if layout is None or not session.store.package_holds_every_channel(
            sample_id, len(layout.channel_texts)
        ):
            return None
        return files

    def _folder_plane_bindings(self, session) -> dict[int, str] | None:
        """The plane declaration a folder run over the open folder of OME-TIFFs is given."""

        if session.survey.convention is OME_MULTICHANNELS:
            return self._current_packed_channel_bindings()
        return None

    def _record_folder_channel_stains(
        self,
        channel_paths: tuple[Path, ...],
        markers: dict[int, str],
        not_measured: tuple[int, ...],
        *,
        cilium_model_channel: int | None = None,
    ) -> ImagesLeftAsTheyWere:
        """Keep the open image's channel assignment for every image of the folder with its layout.

        ``cilium_model_channel`` is the position of the channel named as the
        one the cilium model reads, kept with the stains. The images with
        saved masks take it in their packages
        (:meth:`~ciliascope.cohort.CohortWorkingStore.record_folder_channel_stains`);
        once one was rewritten the folder's measurements describe packages
        that are no longer there, so they are withdrawn from Compare and the
        image list is read again. Images whose saved masks could not be
        read or written are counted in the footer at once. Returns the other
        images with saved masks
        that were left as they were: those whose saved channels cannot be
        told by their files and were never edited, which the next Find
        objects finds again; those saved before every channel was kept and
        edited by hand; those holding basal bodies suggested from a
        centrosome stain the folder's stains drop; and those that could not
        be written.
        """

        session = self._current_cohort_session()
        if session is None:
            raise ValueError("no folder is open to give the channel stains to")
        stains = folder_channel_stains_from_positions(
            channel_paths,
            session.survey.convention,
            markers,
            not_measured,
            cilium_model_channel=cilium_model_channel,
            file_reads=session.file_reads,
        )
        current = session.store.sample_id_of_image(sorted(channel_paths)[0])
        given = session.store.record_folder_channel_stains(
            stains,
            plane_bindings=self._folder_plane_bindings(session),
            file_reads=session.file_reads,
            # The open image's package is copied aside before it is written
            # while it holds an edit that may still be discarded.
            hold_before_write=(
                (current,)
                if current is not None
                and self._cohort_persistence.hold_before_writing(current)
                else ()
            ),
        )
        if given.relabelled:
            self.measure_section.invalidate_live_results()
            self._cohort_persistence.invalidate_measurements()
        if given.relabelled or given.predicted_again:
            # Images whose packages could not take the stains read "masks to
            # find again" on their rows.
            self._refresh_folder_views()
        # The stains decide which channel a folder run reads the cilia from,
        # and whether it can start at all, also while no image has saved
        # masks to rewrite; the folder is planned with them at once, so
        # Find in all images says what the stains still need before a click.
        self._replan_when_stored_decisions_changed(self._cohort_session or session)
        if given.failed:
            count = len(given.failed)
            self.set_transient_status(
                f"{count} image{'s' if count != 1 else ''} kept "
                f"{'its' if count == 1 else 'their'} stains: saved masks not writable.",
                full_text=some_names(
                    (f"{sample_id}: {reason}" for sample_id, reason in given.failed),
                    shown=TOOLTIP_NAMES_SHOWN,
                    separator="; ",
                ),
            )

        def others(sample_ids: tuple[str, ...]) -> int:
            return sum(1 for sample_id in sample_ids if sample_id != current)

        return ImagesLeftAsTheyWere(
            found_again=others(given.predicted_again),
            edited=others(given.kept_edited),
            basal_bodies=others(given.kept_for_basal_bodies),
            failed=tuple(reason for sample_id, reason in given.failed if sample_id != current),
        )

    def _folder_pixel_size(self) -> FolderPixelSize | None:
        """The pixel size entered for every image of the open folder, with the text it was typed as."""

        session = self._current_cohort_session()
        return None if session is None else session.store.folder_pixel_size_entered()

    def _folder_chosen_sources(self) -> FolderChosenSources | None:
        """The sources chosen, in order, for the open folder's pixel-size conflicts."""

        session = self._current_cohort_session()
        return None if session is None else session.store.folder_chosen_sources()

    def _record_folder_chosen_sources(self, chosen: FolderChosenSources | None) -> None:
        """Record the sources chosen for the open folder's conflicts, or remove them with ``None``.

        Saved packages keep the source they were saved with
        (:meth:`~ciliascope.cohort.CohortWorkingStore.record_folder_chosen_sources`);
        the Load images tab plans the folder again once it is recorded.
        """

        session = self._current_cohort_session()
        if session is None:
            raise ValueError("no folder is open to choose a pixel-size source for")
        session.store.record_folder_chosen_sources(chosen)

    def _record_folder_pixel_size(
        self, folder: FolderPixelSize | None, open_image: OpenImagePixelSize | None
    ) -> FolderPixelSizeGiven:
        """Enter the open folder's pixel size, or take it back with ``None``.

        The images with saved masks take it in their packages
        (:meth:`~ciliascope.cohort.CohortWorkingStore.record_folder_pixel_size`),
        except the open image while a value of its own is in use on it,
        which its record may not hold yet. Once one was rewritten the
        folder's measurements describe packages that are no longer there,
        and were made at another pixel size, so they are withdrawn from
        Compare and the image list is read again, as when the folder's
        channel stains are changed. Images whose saved masks could not be
        written are counted in the footer.
        """

        session = self._current_cohort_session()
        if session is None:
            raise ValueError("no folder is open to enter a pixel size for")
        current = (
            None
            if open_image is None
            else session.store.sample_id_of_image(open_image.first_file)
        )
        given = session.store.record_folder_pixel_size(
            folder,
            channel_conventions=(session.survey.convention,),
            file_reads=session.file_reads,
            # The open image's package is copied aside before it is written
            # while it holds an edit that may still be discarded.
            hold_before_write=(
                (current,)
                if current is not None
                and self._cohort_persistence.hold_before_writing(current)
                else ()
            ),
            own_value_images=(
                (open_image.first_file,)
                if open_image is not None and open_image.own_value
                else ()
            ),
        )
        if given.rewritten:
            self.measure_section.invalidate_live_results()
            self._cohort_persistence.invalidate_measurements()
            self._refresh_folder_views()
        if given.failed:
            count = len(given.failed)
            self.set_transient_status(
                f"{count} image{'s' if count != 1 else ''} kept "
                f"{'its' if count == 1 else 'their'} pixel size: saved masks not writable.",
                full_text=some_names(
                    (f"{sample_id}: {reason}" for sample_id, reason in given.failed),
                    shown=TOOLTIP_NAMES_SHOWN,
                    separator="; ",
                ),
            )
        return given

    def _folder_pixel_size_reach(
        self, folder: FolderPixelSize | None, open_image: OpenImagePixelSize | None
    ) -> FolderPixelSizeReach:
        """What ``folder`` entered for the open folder does to its images, with the open image as it is now."""

        session = self._cohort_session
        if session is None:
            return FolderPixelSizeReach(
                pixel_size_um=None if folder is None else float(folder.pixel_size_um)
            )
        return session.store.folder_pixel_size_reach(
            folder,
            channel_conventions=(session.survey.convention,),
            file_reads=session.file_reads,
            own_value_images=(
                (open_image.first_file,)
                if open_image is not None and open_image.own_value
                else ()
            ),
        )

    def _replan_when_stored_decisions_changed(self, session) -> None:
        """Plan the folder again when what it records about its images changed what a run leaves out.

        The skip report counts the images a folder run will leave out
        because their files state no pixel size or state two that
        conflict, and those whose own channel decisions put their cilia on
        another stain than the rest. An image stops being one of the first
        when its package is written with a value entered by hand or with
        the source chosen in the conflict, and becomes or stops being one
        of the last when a stain or cilium channel is named for it, or the
        folder's channel assignment changes. The plan is made again when
        the pixel-size decisions the packages record, or the channel
        decisions the folder records
        (:meth:`~ciliascope.cohort.CohortWorkingStore.channel_decisions`),
        differ from those the last plan was made with. The physical-plane
        bindings and named cilium plane that Find takes from Load images
        are compared too, including choices not yet written into a package.
        """

        if self._multichannel_choices_incomplete(session):
            return
        if session.preflight_pending:
            # The plan being made reads the decisions afresh when it lands
            # (_on_folder_planned refreshes the folder views, which come
            # back here).
            return
        if not self._stored_decisions_match_plan(session):
            self._plan_folder_in_background(session)

    def _folder_plane_choices(
        self, session: CohortSession
    ) -> tuple[dict[int, str] | None, int | None]:
        """Copy the physical-plane choices a folder Find would receive at this moment."""

        if not cohort_scope.uses_declared_plane_bindings(session):
            return None, None
        return (
            dict(self._current_packed_channel_bindings()),
            self._current_packed_cilium_model_plane(),
        )

    def _multichannel_choices_incomplete(self, session: CohortSession) -> bool:
        """Whether an undeclared layout still has stains left to choose."""

        if not cohort_scope.uses_declared_plane_bindings(session):
            return False
        if self._current_packed_channel_bindings():
            return False
        channels = self.state.channels
        # A channel declared not measured is settled: it carries no stain
        # by the person's choice, not for want of one.
        declared = set(self.sample_loader_section.acknowledged_unidentified_channel_indices())
        return channels is None or any(
            (not assignment.marker_id or assignment.marker_id == UNKNOWN_STAIN_MARKER_ID)
            and not assignment.deferred_contested
            and assignment.index not in declared
            for assignment in channels.assignments
        )

    def _displayed_channel_planes(self) -> tuple[int, ...]:
        """The file plane behind each displayed channel of the open image, in order.

        Packed RGB loading can omit empty colour planes, so the planes are
        those the load recorded. A file read whole, such as a single grey
        plane, records none of its own: its displayed channels are its
        planes in order.
        """

        return tuple(
            self.state.overlay_source_plane_indices
            or range(len(self.state.image_layers or ()))
        )

    def _incomplete_channel_requirement(self) -> str | None:
        """The choice still missing while the open image's stains are being named.

        A partial declaration cannot replace the folder's remembered mapping,
        but its known stains already narrow the reason Find is unavailable.
        """

        session = self._cohort_session
        if session is None or not self._multichannel_choices_incomplete(session):
            return None
        missing_input = packed_channel_binding_issue(
            packed_source_plane_bindings(
                {}, live_source_planes=self._displayed_channel_planes(),
                channels=self.state.channels,
            ),
            marker_library=self.state.marker_library(),
        )
        # Nuclei and cilia are named; what remains is a channel with no
        # stain, and the folder's layout is recorded once every one has one.
        return missing_input or "Name every channel on the Load images tab."

    def _current_image_channel_decisions(self) -> dict[str, FieldSettings]:
        """The open image's visible decisions, with their existing per-image meaning."""

        session = self._cohort_session
        paths = tuple(self.state.identity.source_paths or ())
        if (
            session is None or not paths
            or not cohort_scope.uses_declared_plane_bindings(session)
        ):
            return {}
        sample_id = session.store.sample_id_of_image(paths[0])
        if sample_id is None:
            return {}
        if self._multichannel_choices_incomplete(session):
            return {sample_id: FieldSettings()}
        try:
            settings = self._cohort_persistence._settings_on_canvas()
        except (OSError, ValueError):
            # A file that disappeared or became unreadable is described by
            # the folder's worker; collecting choices must not fail a Qt slot.
            return {sample_id: FieldSettings()}
        if cohort_scope.is_packed_cohort(session):
            # The planner addresses every source plane, while the saved
            # settings address the displayed channels of this image.
            planes = self._displayed_channel_planes()
            settings = replace(
                settings,
                channel_marker_ids={
                    str(planes[int(index)]): marker
                    for index, marker in settings.channel_marker_ids.items()
                },
                channel_marker_sources={
                    str(planes[int(index)]): source
                    for index, source in settings.channel_marker_sources.items()
                },
                channels_not_measured=tuple(
                    str(planes[int(index)]) for index in settings.channels_not_measured
                ),
                cilium_model_channel=(
                    None if settings.cilium_model_channel is None
                    else str(planes[int(settings.cilium_model_channel)])
                ),
            )
        # Pixel sizes have their own comparison. A Details choice does not
        # alter the source-image plan's channel selection.
        return {sample_id: FieldSettings(
            channel_marker_ids=dict(settings.channel_marker_ids),
            channel_marker_sources=dict(settings.channel_marker_sources),
            channels_not_measured=settings.channels_not_measured,
            marker_entries=local_declared_markers().with_package_entries(
                self.state.marker_entries, package="the open image"
            ).entries_to_carry(settings.channel_marker_ids.values()),
            cilium_model_channel=settings.cilium_model_channel,
        )}

    def _channel_decisions_for_plan(self, session: CohortSession) -> tuple:
        """Stored channel choices with the open image's visible choices over them."""

        stored = session.store.channel_decisions()
        visible = self._current_image_channel_decisions()
        return (stored[0], *(  # The first entry identifies the folder assignment.
            (sample_id, visible[sample_id].named_for_the_image())
            if sample_id in visible else (sample_id, named)
            for sample_id, named in stored[1:]
        ))

    def _on_folder_plane_choices_changed(self, *_args) -> None:
        """Plan again once a different, usable Load images choice is visible."""

        session = self._cohort_session
        if session is None or not cohort_scope.uses_declared_plane_bindings(session):
            return
        if self._multichannel_choices_incomplete(session):
            return
        if (
            self._folder_plane_choices(session) == self._planned_plane_choices
            and self._current_image_channel_decisions() == self._planned_image_channel_decisions
        ):
            return
        self._replan_when_stored_decisions_changed(session)

    def _stored_decisions_match_plan(self, session: CohortSession) -> bool:
        """Whether stored choices and unsaved Load images choices still match the plan."""

        return (
            self._folder_plane_choices(session) == self._planned_plane_choices
            and self._current_image_channel_decisions() == self._planned_image_channel_decisions
            and session.store.pixel_size_decisions() == self._planned_stored_pixel_size_decisions
            and session.store.folder_chosen_sources() == self._planned_folder_chosen_sources
            and self._channel_decisions_for_plan(session) == self._planned_channel_decisions
        )

    def _on_pixel_size_decisions_changed(self) -> None:
        """Plan the open folder again after a pixel size was entered for it or taken back.

        The images that take the folder's value are fields a folder run
        takes or leaves out with it, so the skip report and the folder
        views are refreshed from a new plan.
        """

        session = self._current_cohort_session()
        if session is None:
            return
        # Planned again on a worker, as when the folder opened: checking the
        # folder's files is a round trip each on a network share. A plan
        # still being made under the earlier decisions is superseded; files
        # it has read already are not read again.
        self._plan_folder_in_background(session)
        self.refresh_section_preconditions()

    def _plan_folder_in_background(self, session: CohortSession) -> None:
        """Plan the open folder off the UI thread.

        The plan reads every image file of the folder, which takes seconds for a
        few hundred images and minutes on a slow network share. The decisions
        it is made under are taken now, on the UI thread; the files are
        read on a worker thread through the session's shared readings, which
        the image list's rows read too. The footer says how many of the
        folder's files have been read. :meth:`_on_folder_planned` applies
        the result on the UI thread, unless another folder was opened or
        another plan started since.
        """

        self._folder_plan_generation += 1
        generation = self._folder_plan_generation
        survey = session.survey
        stored = session.store.pixel_size_decisions()
        self._planned_stored_pixel_size_decisions = stored
        self._planned_folder_chosen_sources = session.store.folder_chosen_sources()
        self._planned_channel_decisions = self._channel_decisions_for_plan(session)
        bindings, cilium_plane = self._folder_plane_choices(session)
        self._planned_plane_choices = (bindings, cilium_plane)
        image_choices = self._current_image_channel_decisions()
        self._planned_image_channel_decisions = image_choices
        session = session.with_channel_choices(
            packed_channel_bindings=bindings,
            packed_cilium_model_channel=cilium_plane,
            image_channel_decisions=image_choices,
        )
        if self._cohort_session is not None and self._cohort_session.survey is survey:
            self._cohort_session = session
        decisions = dict(stored)
        fields = session.field_paths
        file_reads = session.file_reads
        if not session.preflight_reads_files and survey.single_fov:
            # Nothing is read for this one image's plan; it is taken at once,
            # and no worker is left running that a close of the dock would
            # wait on. A folder of several images is planned on the worker
            # even when its plan reads no file, so that its views are brought
            # up to date when the plan lands (_on_folder_planned).
            self._end_folder_plan_progress()
            if session is self._cohort_session:
                self._cohort_session = session.with_preflight(
                    preflight_for(
                        session, decisions, packed_channel_bindings=bindings,
                        packed_cilium_model_channel=cilium_plane,
                        image_channel_decisions=image_choices,
                    )
                )
                self._refresh_skip_report(self._cohort_session)
                self.run_section.refresh_find_availability()
            return
        if session is self._cohort_session and not session.preflight_pending:
            self._cohort_session = replace(session, preflight_pending=True)
        self.run_section.refresh_find_availability()

        def plan():
            # A failure is returned rather than raised so that it reaches the
            # UI thread with the number of the plan it belongs to.
            try:
                planned = preflight_for(
                    session, decisions, packed_channel_bindings=bindings,
                    packed_cilium_model_channel=cilium_plane,
                    image_channel_decisions=image_choices,
                )
            except Exception as err:
                return generation, survey, None, err
            return generation, survey, planned, None

        if session.preflight_reads_files:
            file_count = len({path for _name, paths in fields for path in paths})
            self._show_folder_plan_progress(session.name, file_reads, file_count)
        else:
            self._end_folder_plan_progress()
        run_in_background(plan, self._on_folder_planned)

    def _folder_still_being_read(self, survey) -> bool:
        """Whether ``survey``'s image files are still to be read off the UI thread.

        True from the moment the folder is the loaded one until its plan
        lands (:meth:`_on_folder_planned`), including the moment before its
        record is opened. False once the plan has landed or failed, and for
        a folder whose record is refused or not written here, which is
        never planned off the UI thread.
        """

        if survey is not getattr(self.sample_loader_section, "_folder_survey", None):
            return False
        if self._workspace_write_block_reason() is not None:
            return False
        if self._cohort_session_survey is not survey:
            return True
        session = self._cohort_session
        return session is not None and session.preflight_pending

    def _show_folder_plan_progress(self, name: str, file_reads, file_count: int) -> None:
        """Say in the footer how many of the folder's image files have been read."""

        timer = self._folder_plan_progress_timer
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(250)
            self._folder_plan_progress_timer = timer
        try:
            timer.timeout.disconnect()
        except (RuntimeError, TypeError):
            pass

        def show() -> None:
            read = min(file_reads.files_read, file_count)
            self._status_aggregator.set_source(
                "folder_reading",
                f"Reading the pixel size of each image in {name}: "
                f"{read} of {file_count} files",
            )

        timer.timeout.connect(show)
        show()
        timer.start()

    def _stop_folder_plan(self) -> None:
        """Drop the plan being made, if any: its folder is no longer the open one."""

        self._folder_plan_generation += 1
        self._end_folder_plan_progress()

    def _end_folder_plan_progress(self) -> None:
        if self._folder_plan_progress_timer is not None:
            self._folder_plan_progress_timer.stop()
        # The footer is built partway through the dock's construction.
        aggregator = getattr(self, "_status_aggregator", None)
        if aggregator is not None:
            aggregator.clear_source("folder_reading")

    def _on_folder_planned(self, result) -> None:
        generation, survey, planned, failure = result
        if generation != self._folder_plan_generation:
            # A later plan, or the end of this folder, replaced it; whatever
            # replaced it shows its own progress or none.
            return
        self._end_folder_plan_progress()
        session = self._cohort_session
        if session is None or session.survey is not survey:
            return
        if not self._stored_decisions_match_plan(session):
            # Keep the last applicable refusal until a plan made with the
            # stored decisions lands; an older clean plan cannot resolve it.
            self._plan_folder_in_background(session)
            return
        had_plan_refusal = session.preflight_refusal_text is not None
        if failure is not None:
            # Nothing is known of which images a run would leave out, so the
            # skip report says why and folder Find stays off with it.
            # Measure reads saved packages rather than this source plan.
            planned = (None, worker_failure_text(failure))
        self._cohort_session = session = session.with_preflight(
            planned, failed_unexpectedly=failure is not None
        )
        panel = self.run_section.run_status_panel
        if (
            had_plan_refusal
            and session.preflight_refusal_text is None
            and self._stored_decisions_match_plan(session)
            and panel.failed_before_any_image_started()
        ):
            panel.reset()
        with session.store.statuses_read_once():
            self._refresh_skip_report(session)
            self._refresh_folder_views()
            self.sample_loader_section.refresh_folder_pixel_size_controls()
            self.sample_loader_section.refresh_folder_channel_stains_controls()
            self.refresh_section_preconditions()
            self.run_section.refresh_find_availability()

    def _refresh_skip_report(self, session) -> None:
        """Hand the folder plan's skip report to the Load images tab.

        With it goes what the same plan says about the folder's pixel sizes:
        the distinct sizes its images will be measured at, which the Pixel
        size row marks when there is more than one.
        """

        self.sample_loader_section.set_folder_pixel_sizes(
            () if session is None else session.distinct_pixel_sizes()
        )
        if session is None:
            self.sample_loader_section.set_skip_report("", [])
            return
        reason = session.preflight_refusal_text
        if reason is not None:
            self.sample_loader_section.set_skip_report(reason, [])
            return
        self.sample_loader_section.set_skip_report(
            session.preflight_summary(), session.preflight_lines()
        )

    def _recent_folders(self):
        from ciliascope.cohort.recent_folders import RecentFolders

        return RecentFolders(recent_runs_path(self.session.workspace_root))

    def _on_folder_run_event(self, event) -> None:
        """A field settling changes what is on disk; a field starting does
        not. Settled events coalesce into one rescan a moment later, so a
        run over many images does not re-read the folder on every tick."""

        if getattr(event, "outcome", None) == "predicted":
            # A field-level prediction event is the first durable indication
            # that at least one cohort package changed. Invalidate the shared
            # measurement ledger and any visible cohort result immediately,
            # even when this consumer is called directly rather than through
            # the scope controller.
            self._cohort_persistence.invalidate_measurements()
            self.measure_section.invalidate_live_results()
            current = self._cohort_persistence.current_field()
            if current is not None and current[1] == getattr(event, "sample_id", None):
                # Replacing the visible field's package also replaces the
                # masks its live Measure table described. Remove those
                # numbers before rehydrating the new prediction.
                self._cohort_persistence.restore_field(event.sample_id)
        if getattr(event, "phase", None) in ("done", "failed", "skipped", "reused"):
            self._folder_views_timer.start()

    def _refresh_folder_views(self, *_args) -> None:
        """Re-read the folder's per-image state into the header and the list."""

        header = self.folder_header
        image_list = self.image_list
        session = self._current_cohort_session()
        loader = self.sample_loader_section
        header.set_name_editable(True)
        listed = () if session is not None else self._images_of_folder_without_a_record()
        if listed:
            # The folder has no record this version writes (CiliaML wrote
            # the one in the workspace), so nothing is read from it or
            # written into it: every image is listed by name alone, with
            # no word on masks or measurement (none is known), without
            # thumbnails (they are kept in the record folder), and the
            # folder's name cannot be changed here.
            survey = loader._folder_survey
            header.set_folder(survey.folder.name, listed, states_known=False)
            header.set_name_editable(
                False,
                "This run's record was written by CiliaML, so its name is not changed here.",
            )
            image_list.set_pixel_size_decisions({})
            image_list.set_folder(
                listed,
                groups=survey.fov_groups,
                current_index=loader._current_fov_index(),
                cache_root=None,
                states_known=False,
            )
            image_list.set_navigation_block(None)
            loader.set_navigator_row_visible(False)
            self.sample_context_strip.setVisible(False)
            return
        if session is None:
            header.set_folder(None, ())
            image_list.set_folder((), groups=(), current_index=None, cache_root=None)
            image_list.set_navigation_block(None)
            loader.set_navigator_row_visible(True)
            self.sample_context_strip.setVisible(True)
            return
        self._replan_when_stored_decisions_changed(session)
        session = self._cohort_session or session
        controller = self._cohort_scope_controller
        statuses = controller.prediction_statuses() if controller is not None else session.store.statuses()
        header.set_folder(session.name, statuses)
        image_list.set_pixel_size_decisions(
            loader.pixel_size_decisions(), session.store.folder_chosen_sources()
        )
        image_list.set_folder(
            statuses,
            groups=session.survey.fov_groups,
            current_index=loader._current_fov_index(),
            cache_root=session.output_dir / "thumbnails",
            channel_conventions=(session.survey.convention,),
            file_reads=session.file_reads,
        )
        # The list is the one way to move between images while a folder is
        # open; the prev/next row and the sample switcher step aside.
        loader.set_navigator_row_visible(not statuses)
        self.sample_context_strip.setVisible(not statuses)

    def _images_of_folder_without_a_record(self) -> tuple[CohortFieldStatus, ...]:
        """The images of a loaded folder that has no record this version writes, one row each.

        Empty unless a folder is loaded and its record in the workspace was
        refused. Each image is given as the folder survey found it: no
        masks, no counts, no measurement, since none is read from the record
        CiliaML wrote. An image of such a folder opens without masks, which
        is what its row says.
        """

        survey = getattr(self.sample_loader_section, "_folder_survey", None)
        if survey is None or self._folder_record_refusal is None:
            return ()
        return tuple(
            CohortFieldStatus(
                sample_id=sample_id_for(
                    field_source_folder(group), group.prefix, root=survey.folder
                ),
                prefix=group.prefix,
                source_folder=str(field_source_folder(group)),
                phase=None,
                edited=False,
                has_package=False,
            )
            for group in survey.fov_groups
        )

    def _rename_folder(self, name: str) -> None:
        session = self._current_cohort_session()
        if session is None:
            return
        try:
            session.metadata_store.set_label(name)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self.set_transient_status(user_facing_failure("Rename", err))
            return
        self._cohort_session = replace(session, display_name=name)
        self._recent_folders().rename(session.source_folder, name)
        # The next measurement's output folder carries the new name.
        self.measure_section.on_run_renamed()
        self._refresh_folder_views()

    def _on_image_row_activated(self, index: int) -> None:
        if index != self.sample_loader_section._current_fov_index():
            self._lifecycle.switch_fov(index)
        self.image_list.set_current_index(self.sample_loader_section._current_fov_index())
        self._present_current_experiment_metadata()

    def _on_folder_run_started(self, verb: str, ids, labels) -> None:
        panel = (
            self.measure_section.run_status_panel
            if verb.lower().startswith("measur")
            else self.run_section.run_status_panel
        )
        self._folder_run_panel = panel
        panel.begin(
            total=len(ids),
            sample_ids=ids,
            verb=verb,
            labels={sid: self.image_list.label_for(sid, labels.get(sid, sid)) for sid in ids},
        )

    def _on_folder_run_progress(self, event) -> None:
        self._folder_run_panel.on_event(event)

    def _on_folder_run_failed(self, message: str) -> None:
        self._folder_run_panel.fail(message)

    def _on_folder_measurement_terminal(self, status: str) -> None:
        self._folder_run_panel.set_terminal_status(status)

    def _on_folder_run_finished(self) -> None:
        self._folder_run_panel.finish()

    def _on_run_panel_changed(self, panel) -> None:
        """Let the panel that last started or reported speak in the header.

        A live find and a folder measurement each have their own panel; the
        header's run line follows the one in use, and keeps the last one's
        ending once neither runs.
        """

        current = self._header_run_panel
        if current is None or panel.is_running() or not current.is_running():
            self._header_run_panel = panel
        self._sync_header_run_line()

    def _on_header_stop_requested(self) -> None:
        panel = self._header_run_panel or self.run_section.run_status_panel
        if panel.stop_button.isEnabled():
            panel.stop_button.click()
        self._sync_header_run_line()

    def _sync_header_run_line(self) -> None:
        panel = self._header_run_panel or self.run_section.run_status_panel
        running = panel.is_running()
        self.folder_header.set_run_text(
            panel.header_text(),
            running=running,
            stop_text=panel.stop_button.text(),
            stop_tooltip=panel.stop_button.toolTip(),
            stopping=running and not panel.stop_button.isEnabled(),
        )
        # With the folder strip showing, its run line is the one place the
        # progress and the stop button appear, on every surface, and the
        # panel on Find objects keeps only its per-image rows. Without the
        # strip the panel carries both, so the strip offers no stop button
        # while Find objects is in front.
        strip_shows_run = self.folder_header.isVisibleTo(self) and bool(panel.header_text())
        panel.set_head_visible(not strip_shows_run)
        panel_key = "Measure" if panel is self.measure_section.run_status_panel else "Run"
        on_panel_surface = self.workflow_tabs.current_key() == panel_key
        self.folder_header.stop_button.setVisible(
            panel.is_running() and (strip_shows_run or not on_panel_surface)
        )

    def _find_all_availability(
        self, scope: str = "all"
    ) -> tuple[bool, str | None]:
        controller = self._cohort_scope_controller
        if controller is None:
            return False, "Start or load a run to find objects in every image."
        return controller.predict_availability(scope=scope)

    def _find_all_scope_count(self, scope: str) -> int | None:
        controller = self._cohort_scope_controller
        if controller is None:
            return None
        return controller.predict_scope_count(scope)

    def _current_packed_binding_signature(self) -> str | None:
        """The open image's remembered layout key, without rereading its TIFF."""

        paths = tuple(self.state.identity.source_paths or ())
        count = self.state.overlay_source_plane_count
        session = self._cohort_session
        if not paths or count is None or (
            session is not None and session.store.sample_id_of_image(paths[0]) is None
        ):
            return None
        key = (paths[0], int(count))
        cached = self._packed_signature_cache
        if cached is None or cached[0] != key:
            try:
                signature = packed_channel_signature(Path(paths[0]), int(count))
            except (OSError, ValueError):
                signature = None
            self._packed_signature_cache = (key, signature)
        return self._packed_signature_cache[1]

    def _current_packed_cilium_model_plane(self) -> int | None:
        """The cilium plane declared for the whole multichannel layout.

        A Role choice made only for the open image travels separately with
        that image's decisions, so it cannot change another image's channel.
        """

        signature = self._current_packed_binding_signature()
        if signature is None:
            return None
        return self.preference_store.current().packed_cilium_model_plane_for_signature(signature)

    def _current_packed_channel_bindings(self) -> dict[int, str]:
        """The physical-plane stains declared for the whole multichannel layout."""

        signature = self._current_packed_binding_signature()
        if signature is None:
            return {}
        return packed_source_plane_bindings(
            self.preference_store.current().packed_channel_binding_for_signature(signature)
        )

    def _folder_run_is_running(self) -> bool:
        controller = self._cohort_scope_controller
        return controller is not None and controller.is_busy()

    def _resolve_cohort_pairing(self):
        """Resolve the model pairing a background cohort predict would use.

        The pair resolves through the same profile store the Run pickers
        read, so whatever those pickers offer -- a model pack the release
        install carries or a user-installed model -- is what the batch runs. Raises when the
        selection does not resolve; the scope controller turns that into a
        disabled action with the reason shown before the user clicks.
        """

        from ciliascope.batch.model_pairing import resolve_model_pairing

        cilium_id = self.run_section.selected_cilium_profile_id()
        nucleus_id = self.run_section.selected_nucleus_runner_id()
        refusal = missing_model_refusal(cilium_id, nucleus_id)
        if refusal is not None:
            raise InputRefusal(refusal)
        return resolve_model_pairing(
            cilium_profile_id=cilium_id,
            nucleus_profile_id=nucleus_id,
        )

    def _check_cohort_pairing_readiness(self) -> None:
        """Check selected model ids without reading or hashing model weights.

        Full artifact verification remains in ``_resolve_cohort_pairing`` and
        runs once when prediction starts. Availability refreshes run during
        image navigation, so they inspect only the loaded picker selections.
        """

        cilium_id = self.run_section.selected_cilium_profile_id()
        nucleus_id = self.run_section.selected_nucleus_runner_id()
        refusal = missing_model_refusal(cilium_id, nucleus_id)
        if refusal is not None:
            raise InputRefusal(refusal)

    def _active_trace_transient_input_issue(self) -> str | None:
        if self.cilium_trace_section.has_transient_input():
            return "Save or Discard active trace before finalizing this FOV."
        return None

    def _export_transient_input_issue(self) -> str | None:
        return (
            self._active_trace_transient_input_issue()
            or self._working_copy_coord.transient_block_reason()
        )

    def _init_edit_session_surface(self) -> None:
        self._create_edit_session_coordinator()
        self._wire_edit_session_signals()
        self._attach_edit_session_owner()
        self._place_edit_session_widgets()
        self._wire_edit_session_refresh_callbacks()
        self._annotate_workflow_coord._refresh_annotate_entry_panel()

    def _create_edit_session_coordinator(self) -> None:
        self._edit_session_coord = EditSessionCoordinator(
            state=self.state,
            viewer=self.viewer,
            selection_overlay=self.selection_overlay,
            workspace_history=self.workspace_history,
            mask_coordinator=self._mask_coordinator,
            target_router=self._target_router,
            brush_recorder=self._brush_recorder,
            get_suppress_count=(
                lambda: self._annotation_mutation_coord.suppress_mask_event_handlers
            ),
            set_suppress_count=lambda v: setattr(
                self._annotation_mutation_coord,
                "suppress_mask_event_handlers",
                v,
            ),
            set_status=self.set_transient_status,
            set_status_source=self.set_status_source,
            connect_entry_signals=False,
            mark_annotation_mutated=(self._annotation_mutation_coord.on_user_annotation_mutated),
            theme_broker=self.theme_broker,
            brush_options_pane=self.brush_options_pane,
            train_tab=self.train_tab_section,
            nucleus_object_editor=self.nucleus_object_editor,
            nucleus_object_overlay=self.nucleus_object_overlay,
            cilium_overlap_overlay=self.cilium_overlap_overlay,
            prepare_session_save=(self._annotate_workflow_coord._prepare_boundary_fit_session_save),
            only_a_proposal_is_pending=(
                self._annotate_workflow_coord.only_a_click_add_proposal_is_pending
            ),
            leave_session_tool=self._annotate_workflow_coord._leave_active_session_tool,
            preference_signals=self.session.signals,
            load_preferences=self.preference_store.current,
            update_preferences=self.preference_store.update,
            show_masks_note=lambda text, labels, target: (
                self.annotate_section.show_split_fragments_note(text, labels, target)
            ),
        )

    def _wire_edit_session_signals(self) -> None:
        self.edit_context_bar = self._edit_session_coord.edit_context_bar
        self.edit_context_bar.add_new_requested.connect(
            self._annotate_workflow_coord._enter_annotate_add_new
        )
        # Explicit, named edit-session entry. The selection-driven tool
        # tiles still start a session as a shortcut; this is the visible
        # named affordance the bar offers in its selection state.
        self.edit_context_bar.edit_requested.connect(
            self._annotate_workflow_coord._enter_annotate_edit_selected
        )
        self.edit_context_bar.clear_requested.connect(
            lambda: self._annotate_selection_owner.clear_selection()
        )
        self.edit_context_bar.done_requested.connect(
            self._annotate_workflow_coord._exit_annotate_workflow_after_edit_session_done
        )
        self.edit_context_bar.cancel_requested.connect(
            self._annotate_workflow_coord._exit_annotate_workflow_after_edit_session_discard
        )

    def _attach_edit_session_owner(self) -> None:
        from ciliascope_napari.shared.interaction.canvas_owners import EditSessionOwner

        self._edit_session_owner = EditSessionOwner(
            coordinator=self._edit_session_coord,
        )
        self._edit_session_coord.attach_interaction_controller(
            self.interaction_controller, self._edit_session_owner
        )
        # The tool palette's Stop-tool footer button is suppressed for
        # the duration of an Edit session so Save / Discard are the only
        # exits the user can see; visibility is restored when the
        # session footer hides.
        self._edit_session_coord.attach_tool_palette(self.tool_palette)
        # The standing Split / Delete panel is suppressed for the same
        # session duration so the bar's Save / Discard is the only action
        # pair the annotator sees while editing.
        self._edit_session_coord.attach_multi_instance_actions_panel(
            self.multi_instance_actions_panel
        )
        # The target router gates the underlying clear_annotate_selection
        # action on whether an edit session is in flight. Wire the
        # predicate now that the coordinator exists.
        self._target_router._is_edit_session_active = lambda: (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        )

    def _place_edit_session_widgets(self) -> None:
        # One edit-context bar sits at the selection-bar position (index
        # 1, directly under the target group). It morphs across the
        # selection, idle, and active-session states, so those three
        # presentations share a single layout slot.
        self.edit_context_bar = self._edit_session_coord.edit_context_bar
        self.selection_panel = self.edit_context_bar
        target_index = self._annotate_tab_layout.indexOf(self.annotate_target_group)
        self._annotate_tab_layout.insertWidget(target_index + 1, self.edit_context_bar)
        self._annotate_tab_layout.insertWidget(target_index + 3, self.nucleus_object_editor)
        # Pin the bar to its preferred height so spare vertical space
        # accumulates on the palette (when active) or the trailing
        # stretch (when palette is hidden), not on the bar.
        self.edit_context_bar.setSizePolicy(
            self.edit_context_bar.sizePolicy().horizontalPolicy(),
            QSizePolicy.Maximum,
        )
        # Trailing stretch so the layout always has a designated
        # absorber; without it Qt distributes leftover height across
        # every child, growing the target row.
        self._annotate_tab_layout.addStretch(1)
        # While the palette is open, the mask tools claim the tab body's
        # spare height so the palette keeps its working room; while it is
        # folded away, the hosted sections below follow the tools directly
        # and the body's trailing stretch absorbs the rest.
        body_layout = self._annotate_tab_content.parent().layout()
        if body_layout is not None:
            self._palette_stretch_sync = PaletteStretchSync(
                self.tool_palette,
                lambda open_: body_layout.setStretchFactor(
                    self._annotate_tab_content, 1 if open_ else 0
                ),
                parent=self,
            )

    def _wire_edit_session_refresh_callbacks(self) -> None:
        self._target_router._selection_refresh_callback = (
            self._annotate_workflow_coord._refresh_annotate_entry_panel
        )
        self._mask_coordinator.set_edit_session_refresh_callback(
            self._annotate_workflow_coord._refresh_annotate_entry_panel
        )
        # Records are not judged against a mask that an open edit has half
        # changed and Cancel can take back.
        self._working_copy_coord.set_folder_refusal_probe(
            lambda: self._cohort_persistence.write_refused()
        )
        self._working_copy_coord.set_folder_package_probe(self._folder_package_now)
        self._mask_coordinator.set_edit_open_probe(
            lambda: bool(
                self._edit_session_coord is not None
                and (
                    self._edit_session_coord.session.is_active
                    or self._edit_session_coord.object_edit_is_active
                )
            )
        )
        if self.overlap_banner_manager is not None:
            self.overlap_banner_manager.set_edit_open_probe(
                lambda: bool(
                    self._edit_session_coord is not None
                    and (
                        self._edit_session_coord.session.is_active
                        or self._edit_session_coord.object_edit_is_active
                    )
                )
            )
        self._mask_coordinator.set_overlap_derive_callbacks(
            suppress_mask_events=self._annotation_mutation_coord.suppress_mask_events,
            refresh_object_overlay=self.nucleus_object_overlay.refresh,
            refresh_cilium_overlap_overlay=self.cilium_overlap_overlay.refresh,
        )

        # Clear the active palette tile and re-evaluate button
        # enablement when a session ends, so the palette never claims
        # a Brush / Erase / Fill mode after the layer is no longer
        # driven by the session. Cancel-by-owner-takeover bypasses the
        # workflow exit path that normally refreshes the palette.
        def _on_session_ended() -> None:
            self.tool_palette.clear_active_tool()
            self._mask_coordinator.refresh_tool_palette_enablement()
            # A folder write or an autosave that came due while the edit was
            # open was not made from the half-changed mask. Both are made
            # now if anything is still unwritten.
            self._cohort_persistence.edit_closed()
            self._working_copy_coord.edit_closed()
            # An edit that ends without the Masks tab changing mode (taken
            # over by another tool) still brings the pieces notice back.
            QTimer.singleShot(0, self.annotate_section.refresh_disconnected_pieces_notice)
            # The overlap banner's remedy offers Merge again once no edit is open.
            self.refresh_overlap_banner()

        self._edit_session_coord.set_on_session_ended(_on_session_ended)
        self.sample_loader_section.set_marker_colormaps_applied_callback(
            self._annotate_workflow_coord._repin_active_edit_session_after_channel_colormap_change
        )
        self.sample_loader_section.set_sample_change_guard(
            lambda reason, continuation: self._sample_change_coord.prepare_sample_change(
                reason,
                continuation=continuation,
            )
        )
        self.sample_loader_section.set_sample_retirement_callbacks(
            self._layer_lifecycle_coord.begin_sample_layer_retirement,
            self._layer_lifecycle_coord.end_sample_layer_retirement,
        )

    def _init_review_owners_and_layer_events(self) -> None:
        from ciliascope_napari.shared.interaction.canvas_owners import (
            BasalBodyReviewOwner,
            LinkReviewOwner,
        )

        self._link_review_owner = LinkReviewOwner(section=self.linking_section)
        self.linking_section.review_enabled_changed.connect(
            self._annotate_workflow_coord._on_link_review_toggled
        )
        self._basal_body_review_owner = BasalBodyReviewOwner(
            section=self.basal_body_section,
        )
        self._layer_lifecycle_coord.connect_sample_layer_removal_guard()
        # Images napari opened before the dock are taken up once the
        # workspace folder is chosen, not before; until then the Load images
        # tab says how many are waiting.
        if not self._workspace_choice_pending:
            self._layer_lifecycle_coord.adopt_existing_reader_loaded_layers()
        else:
            self._show_images_waiting()

    def _hold_until_workspace_chosen(self, layer: Any) -> bool:
        """Leave an image dropped on the canvas until the workspace folder is chosen.

        Held, not removed: it is taken up with any other image napari has
        open once the folder is chosen, as an image opened before the dock
        is. Returns False when the folder is chosen and the image opens now.
        """

        if not self.sample_loader_section.workspace_choice_pending():
            return False
        self._show_images_waiting()
        self.set_transient_status(
            f"{getattr(layer, 'name', 'The image')} opens once the workspace folder is "
            "chosen on the Load images tab."
        )
        return True

    def _show_images_waiting(self) -> None:
        """Say on the Load images tab how many open images wait for the workspace folder."""

        waiting = (
            self._layer_lifecycle_coord.reader_loaded_layer_count()
            if self.sample_loader_section.workspace_choice_pending()
            else 0
        )
        self.sample_loader_section.workspace_choice_panel.show_waiting_images(waiting)

    def _retry_unreachable_workspace(self) -> None:
        """Take the workspace folder set earlier if it can be reached now."""

        folder = self._unreachable_workspace_offered
        if folder is None:
            return
        panel = self.sample_loader_section.workspace_choice_panel
        if is_unconverted_ciliaml_workspace(folder):
            self.set_transient_status(
                "That folder was written by CiliaML and is not used as the workspace; "
                "choose another folder."
            )
            return
        if not workspace_choice.workspace_folder_reachable(folder):
            panel.say_still_unreachable()
            return
        try:
            self.preference_store.update(
                workspace_root=str(folder),
                workspace_chosen=True,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self.set_transient_status(
                f"{user_facing_failure('Saving the workspace choice', exc)} "
                "The folder is used now and asked for again at the next start."
            )
        # The setting already names this folder, so the update above may
        # announce no change; the session is moved onto it here either way.
        self._workspace_preference_routing.apply_workspace_root(folder)
        self._unreachable_workspace_offered = None
        banner = getattr(self, "workspace_unreachable_banner", None)
        if banner is not None:
            banner.hide()
        self._on_workspace_chosen()

    def _use_offered_workspace(self) -> None:
        """Take the workspace folder the Load images tab offered."""

        if self._unreachable_workspace_offered is not None:
            # The folder this run stands in with is never taken as the
            # person's workspace in place of the one they set.
            return
        refusal = self._workspace_write_block_reason()
        if refusal is not None:
            # A folder CiliaML wrote is not taken as the workspace.
            self.set_transient_status(refusal)
            return
        try:
            # The offered folder is created only now that it is taken.
            Path(self.session.workspace_root).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.set_transient_status(
                user_facing_failure("Creating the workspace folder", exc)
            )
            return
        try:
            self.preference_store.update(
                workspace_root=str(self.session.workspace_root),
                workspace_chosen=True,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            # The folder is used for this run all the same; only remembering
            # the choice failed, so the next start asks again.
            self.set_transient_status(
                f"{user_facing_failure('Saving the workspace choice', exc)} "
                "The folder is used now and asked for again at the next start."
            )
        self._on_workspace_chosen()

    def _on_workspace_chosen(self) -> None:
        """The workspace folder is chosen: images may open from now on."""

        if not self._workspace_choice_pending:
            return
        self._workspace_choice_pending = False
        self._unreachable_workspace_offered = None
        self.sample_loader_section.set_workspace_choice(None)
        self._layer_lifecycle_coord.adopt_existing_reader_loaded_layers()
        self._show_images_waiting()
        self._purge_expired_deleted_runs()

    def _open_run_slot(self) -> Path | None:
        """The working slot of the folder of images open now; ``None`` when none is."""

        survey = getattr(self.sample_loader_section, "_folder_survey", None)
        if survey is None:
            return None
        return cohort_output_dir_for(self.session.workspace_root, survey.folder)

    def _purge_expired_deleted_runs(self) -> None:
        """Remove for good the runs deleted from this workspace longer ago than the trash keeps them.

        Runs when the workspace is opened: at start, when it is chosen, and
        when Settings names another. Nothing is removed from a workspace not
        yet chosen or one CiliaML wrote. The removal runs off the UI thread
        and the footer says what went.
        """

        if (
            self._workspace_choice_pending
            or self._workspace_write_block_reason() is not None
            or getattr(self, "_purging_deleted_runs", False)
        ):
            return
        root = Path(self.session.workspace_root)
        if not trash_dir(root).is_dir():
            return
        self._purging_deleted_runs = True
        run_in_background(
            lambda: purge_expired_trash(root),
            self._deleted_runs_purged,
            self._deleted_runs_not_purged,
        )

    def _deleted_runs_purged(self, result: object) -> None:
        self._purging_deleted_runs = False
        removed = len(result.removed)
        if removed:
            runs = "run" if removed == 1 else "runs"
            # Housekeeping that went as it should is written to the log only.
            _LOGGER.info(
                "%d %s deleted more than %d days ago removed for good from the workspace's trash",
                removed,
                runs,
                TRASH_RETENTION.days,
            )
        if result.failed:
            count = len(result.failed)
            names = some_names((f"{t.run_name}: {reason}" for t, reason in result.failed), separator="; ")
            self.set_transient_status(
                f"{count} old deleted {'run' if count == 1 else 'runs'} could not be removed.",
                full_text=names,
            )

    def _deleted_runs_not_purged(self, message: str) -> None:
        self._purging_deleted_runs = False
        self.set_transient_status(
            f"The workspace's trash could not be emptied of old deleted runs: {message}"
        )

    def _install_undo_shortcuts(self) -> None:
        """Bind Ctrl+Z to the workspace history dispatcher.

        The dispatcher routes to whichever per-section ``EditHistory``
        recorded the most recent action, so a brush stroke followed by
        a polygon-fill confirm followed by another brush stroke walks
        back through the actual chronological order on three Ctrl+Z
        presses regardless of which tool the annotator is currently on.

        Ctrl+Y is not bound: the workspace history offers undo only.
        """
        self.undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self.undo_shortcut.activated.connect(self._workspace_undo_coord.undo_latest)
        self.escape_shortcut = QShortcut(QKeySequence("Esc"), self)
        self.escape_shortcut.activated.connect(
            self._annotate_workflow_coord._handle_escape_shortcut
        )
        self.link_next_shortcut = QShortcut(QKeySequence("N"), self)
        self.link_next_shortcut.activated.connect(self._activate_next_review_shortcut)
        self.cilium_fill_mode_shortcut = QShortcut(QKeySequence("F"), self)
        self.cilium_fill_mode_shortcut.activated.connect(self._toggle_cilium_mask_fill_mode)

    def _activate_next_review_shortcut(self) -> None:
        if self._sub_section_is_active("links"):
            if not self.linking_section.show_next_unlinked_button.isEnabled():
                return
            self.linking_section.next_unreviewed()
            return
        if self._sub_section_is_active("basal"):
            if not self.basal_body_section.show_next_unreviewed_button.isEnabled():
                return
            self.basal_body_section.next_unreviewed()

    def _style_cilium_label_layer(self, layer: object) -> None:
        apply_cilium_label_layer_style(
            layer, self.preference_store.current(), state=self.state
        )

    def _toggle_cilium_mask_fill_mode(self) -> None:
        """Flip the cilium mask between outline and translucent fill.

        The two render modes serve different annotation tasks: outline
        for boundary precision (does the mask edge land on the cilium
        edge?), filled translucent for coverage review (did the mask
        cover the structure?). The preference persists across
        sessions so the annotator's last mode survives a restart.

        Pressing the shortcut without a cilium mask loaded is a no-op
        with a status hint -- it does not silently flip the persisted
        preference, because that would make the next sample load up in
        the unexpected mode without the annotator having seen any
        feedback.
        """

        mask_layer = self.state.layers.mask_layer
        if (
            mask_layer is None
            or self.state.schema is None
            or self.state.schema.schema_id != CILIUM_INSTANCE.schema_id
        ):
            self.set_transient_status("No cilium mask to fill.")
            return

        new_mode = not bool(self.preference_store.current().cilium_mask_fill_mode)
        self.preference_store.update(cilium_mask_fill_mode=new_mode)
        self._style_cilium_label_layer(mask_layer)
        self.set_transient_status(
            "Cilium mask: filled"
            if new_mode
            else "Cilium mask: outlined"
        )

    def _on_cilium_mask_fill_mode_preference_changed(
        self,
        _old_value: object,
        new_value: object,
    ) -> None:
        mask_layer = self.state.layers.mask_layer
        if (
            mask_layer is None
            or self.state.schema is None
            or self.state.schema.schema_id != CILIUM_INSTANCE.schema_id
        ):
            return
        self._style_cilium_label_layer(mask_layer)

    def _wire_workspace_history(self) -> None:
        self._workspace_undo_coord.wire()

    def _show_run_tab(self) -> None:
        index = self.workflow_tab_indices.get("Run")
        if index is not None:
            self.workflow_tabs.setCurrentIndex(index)

    def _refresh_linking_after_mask_restore(self) -> None:
        self.linking_section.invalidate_centroid_cache()
        self.linking_section.refresh_controls()

    def _on_spec_overrides_changed(self, spec_overrides) -> None:
        """Hold the open image's new overrides and refresh the sections that read them.

        Reached from the Details checkbox that skips basal bodies and from
        the Role choice on the Load images channel rows, which names the
        channel the cilium model reads.
        """

        self.state.spec_overrides = spec_overrides
        # The shared choice comparison ignores Details-only changes.
        self._on_folder_plane_choices_changed()
        self.basal_body_section.refresh_controls()
        self.run_section.refresh_controls()
        # A named cilium channel decides which channel Measure reads and which
        # colour the cilium overlays contrast against.
        self.measure_section._refresh_run_state()
        self.sample_loader_section._apply_cilium_mask_palette_if_present()
        self._sync_inactive_sections_footer()

    def _on_basal_body_skip_changed(self, skip: bool) -> None:
        """Apply the Details choice to skip basal bodies on the open image, and keep it.

        The choice is the image's own and changes no mask, so it is kept as
        a stain named for the image is: in a package a folder run wrote, by
        rewriting its manifest without marking the image edited by hand.
        """

        self._on_spec_overrides_changed(
            replace(self.state.spec_overrides, basal_body_suggestion_disabled=bool(skip))
        )
        self._annotation_mutation_coord.on_user_channel_labels_mutated()

    def _sync_spec_overrides_editor(self) -> None:
        """Re-bind the editor to the current sample's channels and overrides."""

        self.spec_overrides_editor.update_for_sample(
            channels=self.state.channels,
            spec_overrides=getattr(self.state, "spec_overrides", None),
        )
        self._sync_inactive_sections_footer()

    def _sync_inactive_sections_footer(self) -> None:
        """Re-render the Masks footer for the current sample."""

        # Construction refreshes the masks before the footer exists.
        if getattr(self, "inactive_sections_footer", None) is None:
            return
        layers = self.state.layers
        self.inactive_sections_footer.update_for_sample(
            channels=self.state.channels,
            spec_overrides=getattr(self.state, "spec_overrides", None),
            has_cilium_objects=self._mask_layer_has_objects(layers.mask_layer),
        )

    def _wire_signals(self) -> None:
        self._signal_routing = SignalRoutingController(self)
        self._signal_routing.wire()
        # SignalRoutingController installs the sample/package lifecycle slots
        # first. These presentation slots therefore run after state has been
        # reset or rehydrated, keeping the Settings checkbox synchronized with the
        # active field rather than showing an unrelated machine default.
        self.sample_loader_section.sample_loaded.connect(self._sync_settings_object_cardinality)
        self.sample_loader_section.package_loaded.connect(self._sync_settings_object_cardinality)
        # Wired here, after the status-footer routing exists, so a corpus
        # status message can never reach _on_corpus_status_event before its
        # footer target is constructed.
        self._wire_corpus_surface()

    def _sync_settings_object_cardinality(self, *_args) -> None:
        self.settings_section.present_object_cardinality(self.state.object_cardinality)

    def _open_settings_annotator_identity(self) -> None:
        settings_index = self.workflow_tab_indices.get("Settings")
        if settings_index is None:
            return
        self.workflow_tabs.setCurrentIndex(settings_index)
        row = self.settings_section.annotator_identity_row
        row.line_edit.setFocus()
        row.line_edit.selectAll()

    def set_status_source(
        self, source: str, message: str | None, full_text: str | None = None
    ) -> None:
        self._status_footer_routing.set_status_source(source, message, full_text)

    def clear_status_source(self, source: str) -> None:
        self._status_footer_routing.clear_status_source(source)

    def _sync_export_blocker_footer_source(self) -> None:
        self._status_footer_routing.sync_export_blocker_footer_source()

    def _save_workflow_tab_is_active(self) -> bool:
        """Whether the save-for-training section is the one in front of the user."""

        return self._sub_section_is_active("save")

    def set_transient_status(
        self,
        message: str,
        clear_after_ms: int | None = None,
        full_text: str | None = None,
    ) -> None:
        self._status_footer_routing.set_transient_status(
            message,
            clear_after_ms=clear_after_ms,
            full_text=full_text,
        )

    def confirm_transient_status(
        self, message: str, *, after_action: str, full_text: str | None = None
    ) -> None:
        self._status_footer_routing.confirm_transient_status(
            message, after_action=after_action, full_text=full_text
        )

    def withdraw_transient_confirmation(self, full_text: str) -> None:
        self._status_footer_routing.withdraw_transient_confirmation(full_text)

    def _on_folder_field_written(self, sample_id: str) -> None:
        """Pass on that the folder wrote an image's package.

        The folder coordinator is built before the one that waits on its
        writes, and can write while the dock is still being assembled. The
        open image's package records the source its pixel size was taken
        from as the image's own, so an image the folder's choice of source
        settled stops following that choice, and the run's header says so.
        """

        waiting = getattr(self, "_disconnected_pieces", None)
        if waiting is not None:
            waiting.on_folder_write_succeeded(sample_id)
        loader = getattr(self, "sample_loader_section", None)
        field = self._current_field_key() if loader is not None else None
        if field is not None and field[0] == sample_id and loader.open_image_saved():
            self._mask_coordinator.refresh_workflow_summary()
        # A write can land after the run that produced it has finished (a
        # refused save is tried again on a timer), so "Find in N remaining
        # images" is counted again here rather than only when a run ends.
        run_section = getattr(self, "run_section", None)
        if run_section is not None:
            run_section._refresh_find_block()

    def _folder_package_now(self) -> tuple[bool, FolderPackageMasks | None]:
        """What the folder's package of the open image records now, for its working copy."""

        field = self._current_field_key()
        session = self._current_cohort_session()
        if field is None or session is None:
            return False, None
        return session.store.folder_package_for_working_copy(field[0])

    def _open_folder_image(self, sample_id: str) -> None:
        """Open the folder image with this store sample id, if it is in the open folder."""

        session = self._current_cohort_session()
        if session is None:
            return
        for index, group in enumerate(session.survey.fov_groups):
            if session.store.sample_id_for_group(group) == sample_id:
                self._on_image_row_activated(index)
                return

    def _current_field_key(self) -> tuple[str, str] | None:
        """The current image's store sample id and its short label, if a folder is open."""

        session = self._current_cohort_session()
        if session is None:
            return None
        index = self.sample_loader_section._current_fov_index()
        if index is None or index < 0 or index >= session.field_count:
            return None
        group = session.survey.fov_groups[index]
        return session.store.sample_id_for_group(group), group.prefix

    def _build_hosted_sections(self) -> None:
        """Wrap the sections that live inside Masks and Images in disclosures.

        Parent links, basal bodies, and save-for-training sit below the mask
        tools on the Masks tab; the per-image metadata editor sits under
        Details on the Load images tab. Each group is registered with the Masks
        section so opening one makes it the active sub-section.
        """

        self.links_group = DisclosureGroup(
            "Parent links",
            "Review which nucleus each cilium belongs to.",
            checked=False,
            parent=self,
        )
        self.links_group.content_layout.addWidget(self.linking_section)
        # Parent links applies only while the cilium mask carries objects,
        # which a dock with no image open never has; the hosted-section
        # refresh shows it once it does.
        self.links_group.setVisible(False)
        self.basal_group = DisclosureGroup(
            "Basal bodies",
            "Review the basal body of each cilium.",
            checked=False,
            parent=self,
        )
        self.basal_group.content_layout.addWidget(self.basal_body_section)
        self.save_for_training_group = DisclosureGroup(
            "Save for training…",
            "Check review status, save working annotations, and finalize the "
            "sample package for training.",
            checked=False,
            parent=self,
        )
        self.save_for_training_group.content_layout.addWidget(self.save_tab_content)
        # A folded review group shows its open count on its title.
        self.linking_section.review_title_note_changed.connect(self.links_group.set_title_note)
        self.links_group.set_title_note(self.linking_section.review_title_note())
        self.basal_body_section.review_title_note_changed.connect(self.basal_group.set_title_note)
        self.basal_group.set_title_note(self.basal_body_section.review_title_note())
        # The restore action is offered with the mask tools; Save for training's
        # own button mirrors its enablement and stays out of sight there.
        self.annotate_section.restore_button.clicked.connect(
            self.save_tab_body._restore_button_clicked
        )
        self.save_tab_body.restore_mirror_button = self.annotate_section.restore_button
        self.save_tab_body.restore_button.hide()
        # Restored masks are the person's work and belong in the folder like
        # any edit. A restore onto a canvas with no mask layer creates the
        # layers, which raises no edit of an existing one, so the folder is
        # told here.
        self.save_tab_body.working_copy_section.restored.connect(
            self._store_restored_working_copy_in_folder
        )
        # Unfinalize puts annotations back the same way.
        self.export_section.unfinalize_restored.connect(
            self._store_restored_working_copy_in_folder
        )
        self.save_tab_body.refresh_checkpoint_actions()
        # The click-add status line is where a failed click explains itself.
        self.annotate_section.reason_label = self.smart_add_section.status_label
        self.details_group = self.sample_loader_section.details_group
        self.details_group.content_layout.addWidget(self.spec_overrides_editor)
        self.details_group.content_layout.addWidget(self.metadata_section)
        for key, group in (
            ("links", self.links_group),
            ("basal", self.basal_group),
            ("save", self.save_for_training_group),
        ):
            self.annotate_section.register_sub_section(key, group)
        # A hosted section keeps the width its own controls need rather than
        # being squeezed to the dock's narrowest reading of the disclosure.
        for group in (
            self.links_group,
            self.basal_group,
            self.save_for_training_group,
            self.details_group,
        ):
            policy = group.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Preferred)
            group.setSizePolicy(policy)

    def open_sub_section(self, key: str) -> None:
        """Open a section hosted inside a tab: switch to the host, unfold it."""

        if key == "details":
            self.workflow_tabs.setCurrentIndex(self.workflow_tab_indices["Load"])
            self.details_group.setChecked(True)
            return
        if key == "basal":
            # The basal section appears only with a centrosome channel;
            # re-read the channel roles before opening it.
            self._refresh_basal_tab_availability()
        if key in ("links", "basal", "save", "masks"):
            # Name the section before switching, so entering the tab lands
            # on it directly instead of passing through the mask tools.
            self.annotate_section.set_active_sub_section(key)
            if key == "links":
                # Parent links is applicable only while the cilium mask
                # contains objects. Refreshing here redirects an inapplicable
                # named route to the mask tools before the host tab opens.
                self._refresh_hosted_sections()
            self.workflow_tabs.setCurrentIndex(self.workflow_tab_indices["Annotate"])
            if key != "masks" and self.annotate_section.active_sub_section() == key:
                # The hosted sections sit below the mask tools and can open
                # below the fold; once the unfolded section is laid out, the
                # page scrolls to bring its title into view.
                QTimer.singleShot(0, lambda: self._scroll_sub_section_into_view(key))

    def _scroll_sub_section_into_view(self, key: str) -> None:
        index = self.workflow_tab_indices.get("Annotate")
        page = self.workflow_tabs.widget(index) if index is not None else None
        group = {
            "links": self.links_group,
            "basal": self.basal_group,
            "save": self.save_for_training_group,
        }.get(key)
        content = page.widget() if isinstance(page, QScrollArea) else None
        if content is None or group is None or not group.isVisible():
            return
        top = group.mapTo(content, group.rect().topLeft()).y()
        bar = page.verticalScrollBar()
        viewport_height = page.viewport().height()
        if bar.value() <= top and top + group.height() <= bar.value() + viewport_height:
            return
        # Top-aligned rather than centred: a section taller than the page
        # keeps its title in view.
        bar.setValue(min(top, bar.maximum()))

    def _sub_section_is_active(self, key: str) -> bool:
        tabs = self.workflow_tabs
        if tabs is None:
            return False
        return (
            tabs.currentIndex() == self.workflow_tab_indices.get("Annotate")
            and self.annotate_section.active_sub_section() == key
        )

    def _training_hidden_reason(self) -> str | None:
        if self._training_unavailable_reason is None:
            return None
        return "PyTorch is not installed in this copy of CiliaSCOPE."

    def _apply_training_band_visibility(self) -> None:
        """Hide the Training band without a way to train; fold it otherwise."""

        hidden = self._training_hidden_reason() is not None
        for key in ("Corpus", "Train"):
            index = self.workflow_tab_indices.get(key)
            if index is not None:
                self.workflow_tabs.setRowVisible(index, not hidden)
        if not hidden:
            self.workflow_tabs.set_band_collapsed("training", True)

    def dock_geometry(self) -> dict:
        """The dock as the user sees it, for the bug-report bundle.

        Width in pixels, the surface showing, and the text of every enabled,
        visible button on that surface. A report that a control is missing
        is only answerable when the bundle records what was on screen.
        """

        index = self.workflow_tabs.currentIndex()
        surface_key = next(
            (key for key, i in self.workflow_tab_indices.items() if i == index),
            None,
        )
        current = self.workflow_tabs.currentWidget()
        controls: list[str] = []
        if current is not None:
            for button in current.findChildren(QPushButton):
                if button.isEnabled() and button.isVisible() and button.text():
                    controls.append(button.text())
        return {
            "dock_width_px": int(self.width()),
            "current_surface": surface_key,
            "current_surface_title": (self.workflow_tabs.tabText(index) if index >= 0 else None),
            "visible_controls": controls,
        }

    def _on_status_footer_clicked(self) -> None:
        self._status_footer_routing.on_status_footer_clicked()

    def _on_status_event(self, source: str, message: str) -> None:
        self._status_footer_routing.on_status_event(source, message)

    def _on_trained_model_installed(self, role: str, profile_id: str, select: bool) -> None:
        """Make a model the Train tab installed selectable in Find objects, and select it when asked.

        The run installs the model under the model root the profile store
        scans; re-scanning puts it in the pickers without a restart. The Train
        tab asks for it to be selected only when it beat its starting model on
        the held-out images, or when the user says to use it.
        """

        self.run_section.reload_model_profiles()
        if not select:
            return
        if self.run_section.select_model(role, profile_id):
            self.train_tab_section.show_selected_in_find_objects()
        else:
            self._on_status_event(
                "runtime_error",
                f"{profile_id} is installed, and cannot be selected in Find objects; its picker says why.",
            )

    def _open_package_for_training(self, package_dir) -> None:
        """Open a package that is not ready to train where it is made ready: Masks › Save for training."""

        self.sample_loader_section.load_package(Path(package_dir), guard=True)
        self.activate_workflow_tab(WorkflowTab.SAVE)

    def _show_discard_fov_edits_modal(
        self,
        *,
        allow_working_save: bool = True,
    ) -> DirtySampleChangeDecision:
        box = QMessageBox(self)
        # The folder write and the working copy save are separate. When the
        # folder already holds what is on the canvas, nothing is unsaved and
        # leaving loses nothing: the image comes back from the folder with
        # these masks. The question is then titled by what is missing, the
        # working copy, and the choice that leaves is not called a discard.
        saved_in_folder = self._canvas_is_saved_in_the_folder()
        if saved_in_folder:
            box.setWindowTitle("Draft not saved")
            box.setText("The draft of this image could not be saved.")
            box.setInformativeText(
                "The changes are saved in the run; only the saved draft "
                "lacks them. Save the draft, leave, or cancel."
            )
        else:
            box.setWindowTitle("Unsaved annotations")
            box.setText("Save the changes to this image?")
        save_button = box.addButton(
            "Save draft",
            QMessageBox.ButtonRole.AcceptRole,
        )
        if not allow_working_save:
            why_not_saving = "Not available while the saved draft is restored."
        elif (transient_block := self._working_copy_coord.transient_block_reason()) is not None:
            why_not_saving = transient_block
        elif not self._working_copy_coord.can_save_snapshot():
            why_not_saving = "No image is open to save."
        else:
            why_not_saving = None
        if why_not_saving is not None:
            save_button.setEnabled(False)
            save_button.setToolTip(why_not_saving)
        discard_button = box.addButton(
            "Leave" if saved_in_folder else "Discard changes",
            QMessageBox.ButtonRole.ActionRole
            if saved_in_folder
            else QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = box.addButton(
            "Cancel",
            QMessageBox.ButtonRole.RejectRole,
        )
        # Enter saves when saving is possible; it never throws the changes away.
        box.setDefaultButton(save_button if why_not_saving is None else cancel_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_button:
            return "save"
        if clicked is discard_button:
            return "discard"
        return "cancel"

    def _ask_about_masks_not_in_folder(self, reason: str) -> str:
        """Ask what to do when the open image is left with something the folder could not store.

        The folder stores an image's masks, and the declaration that it has
        no cilia, with its pixel size. On an image whose pixel size is not
        set they are
        only on the canvas and in the working copy; the same holds after a
        folder write that failed on the disk. A person who left such an
        image without being told would believe their work is in the folder,
        so the question is asked once on leaving and names the cause.

        The title, the cause, the note and the Leave button name what the
        image holds that the folder lacks: its masks, its declaration when
        no mask carries an object, or both.

        Returns ``"leave"`` to go on with what
        the folder lacks kept in the working copy, and ``"stay"`` otherwise.
        ``reason`` is the sentence of the refused write. Its causes are
        shown after the sentence naming what is not saved, unless a missing
        pixel size is the only cause: that alone is named in
        its own words.
        """

        field = self._current_field_key()
        image = field[1] if field is not None else (self.state.identity.sample_id or "this image")
        left_out = left_out_of_folder(
            masks_present=self._masks_present(),
            declared_no_cilia=bool(self.state.confirmed_no_cilia),
            masks_erased=self._masks_erased_from_folder(),
        )
        not_saved = left_out.not_saved.format(image=image)
        cause = reason or f"{not_saved}."
        refusal_opening = f"{WRITE_REFUSED_OPENING}: "
        if reason.startswith(refusal_opening):
            # The refusal names every cause, each a sentence of its own; it
            # follows the sentence naming what is not saved.
            causes = reason[len(refusal_opening) :]
            cause = f"{not_saved}. {causes[:1].upper()}{causes[1:]}"
        # The pixel size is named as the cause only when it is the one
        # thing missing. With another cause as well the refusal's own
        # sentences are shown.
        if self._cohort_persistence.refused_for_pixel_size_alone():
            cause = (
                f"{not_saved} because it has no pixel size. "
                "Staying lets you enter one on the Load images tab."
            )
        box = QMessageBox(self)
        box.setWindowTitle(left_out.title)
        box.setText(cause)
        box.setInformativeText(left_out.informative)
        leave_button = box.addButton(
            left_out.leave_button,
            QMessageBox.ButtonRole.ActionRole,
        )
        stay_button = box.addButton("Stay", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stay_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is leave_button:
            # The working copy has to hold what the folder lacks before it
            # leaves the canvas; an edit still waiting for its autosave, or
            # one whose save was refused, is written now.
            coordinator = self._working_copy_coord
            unwritten = coordinator.autosave_is_pending() or coordinator.has_newer_edits()
            if unwritten and not coordinator.write_pending_autosave():
                closing = (self._cohort_persistence.leaving_for or "").startswith("close")
                self.set_transient_status(
                    "The draft could not be saved, so the image was not left "
                    "and the dock stayed open."
                    if closing
                    else "The draft could not be saved, so the image was not left."
                )
                return "stay"
            return "leave"
        return "stay"

    def _confirm_different_host_recovery_takeover(self, pending: Any) -> bool:
        prior = pending.prior_lease
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved masks from another computer")
        box.setText(
            f"Unsaved masks for this image were left on {prior.host_id}. Open them here?"
        )
        open_button = box.addButton("Open them here", QMessageBox.ButtonRole.AcceptRole)
        ignore_button = box.addButton("Ignore", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(ignore_button)
        box.exec()
        return box.clickedButton() is open_button

    def _set_recovery_editable(self, editable: bool, reason: str | None) -> None:
        """Make the open image editable, or read-only for ``reason``.

        ``reason`` is the sentence the working-copy coordinator wrote for why
        the image is read-only (another window or computer holds it, its files
        or saved draft cannot be found or opened, a recorded step on it could
        not be checked); the disabled Find objects and Masks tabs show it as
        their tooltip and the footer shows it once.
        """

        if not editable and not reason:
            raise ValueError("a read-only image needs the reason it is read-only")
        editable_layers = tuple(
            layer
            for layer in (
                self.state.layers.mask_layer,
                self.state.layers.nucleus_mask_layer,
            )
            if layer is not None and hasattr(layer, "editable")
        )
        retained = self._recovery_editable_layers
        if editable:
            for layer, was_editable in retained:
                if layer in editable_layers:
                    layer.editable = was_editable
            self._recovery_editable_layers = ()
        else:
            retained_layers = {id(layer) for layer, _editable in retained}
            self._recovery_editable_layers = (
                *retained,
                *(
                    (layer, bool(layer.editable))
                    for layer in editable_layers
                    if id(layer) not in retained_layers
                ),
            )
            for layer in editable_layers:
                layer.editable = False
        for name in ("Annotate", "Run"):
            index = self.workflow_tab_indices.get(name)
            if index is not None:
                self.workflow_tabs.setTabEnabled(index, editable)
                if editable:
                    default_tooltip = next(
                        (spec.tooltip for spec in SURFACE_REGISTRY if spec.key == name),
                        "",
                    )
                    self.workflow_tabs.setTabToolTip(index, default_tooltip)
                else:
                    self.workflow_tabs.setTabToolTip(index, reason)
        if not editable:
            load_index = self.workflow_tab_indices.get("Load")
            if load_index is not None:
                self.workflow_tabs.setCurrentIndex(load_index)
            self.set_transient_status(reason)

    def _prompt_for_channel_sibling_drag_drop_choice(
        self,
        source_path: Path,
        siblings: tuple[Path, ...],
    ) -> ChannelSiblingDragDropChoice:
        message = QMessageBox(self)
        message.setWindowTitle("Open all channels?")
        message.setIcon(QMessageBox.Question)
        message.setText(f"Open all {len(siblings)} channels of {source_path.name}?")
        load_all_button = message.addButton(
            "Open all",
            QMessageBox.AcceptRole,
        )
        message.addButton(
            "Just this file",
            QMessageBox.RejectRole,
        )
        message.setDefaultButton(load_all_button)
        message.exec_()
        if message.clickedButton() is load_all_button:
            return "load_all"
        return "single_file"

    def _create_cilium_primary_mask(self) -> None:
        # Save-tab inline action: when no primary mask exists, this
        # creates the cilium-instance schema and an empty mask layer
        # via the same path the Masks Cilium target uses, so the
        # user does not have to leave Save just to provision the mask.
        if self.state.layers.mask_layer is not None:
            return
        # Drag-drop multi-channel samples leave ``state.image_layer``
        # None while ``state.image_layers`` carries the per-channel
        # layers; the schema-section's create path reads only
        # ``state.image_layer``. Promote the first channel to the
        # canonical reference so the create call has a layer to size
        # against.
        if self.state.image_layer is None:
            if not self.state.image_layers:
                return
            self.state.image_layer = self.state.image_layers[0]
        if self.mask_schema_section.schema_combo.findText(CILIUM_INSTANCE.schema_id) < 0:
            return
        self.mask_schema_section.schema_combo.setCurrentText(CILIUM_INSTANCE.schema_id)
        self.mask_schema_section._create_mask()

    def _start_mask_creation_from_save(self, target: str) -> None:
        if target != "cilium":
            return
        self._create_cilium_primary_mask()
        if self.state.layers.mask_layer is None:
            return
        self.target_radio.activate("cilium")
        annotate_index = self.workflow_tab_indices.get("Annotate")
        if annotate_index is not None:
            self.workflow_tabs.setCurrentIndex(annotate_index)
        if self.annotate_workflow_controller.current_mode is AnnotateMode.NEUTRAL:
            self._annotate_workflow_coord._enter_annotate_add_new()

    # Close-event guard ------------------------------------------------

    def _stop_widget_owned_timers(self) -> None:
        """Stop the debounce timers whose timeout slots close over ``self``.

        Shared by the dock close path and the app-level quit hook. A still-armed
        QTimer can outlive ``close()`` + ``deleteLater()`` and fire on a later
        event-loop tick, re-entering a coordinator on a torn-down widget. The
        working-copy autosave is the consequential one: its timeout writes a
        snapshot, so an armed autosave firing during teardown is exactly the
        write that leaves a workspace file torn. The overlap-derive timer is
        the other writer: its timeout rewrites ``mask_layer.data`` for the
        paint-burst projection, so it is stopped here and additionally guards
        on ``_shutting_down`` in case it already fired into the event queue.
        """
        self._relationship_refresh_timer.stop()
        self._summary_refresh_timer.stop()
        self._parent_link_prediction_timer.stop()
        self._cohort_persistence.stop_timer()
        self._working_autosave_timer.stop()
        self._working_copy_coord.stop_refused_save_repeats()
        self._overlap_derive_timer.stop()
        # The restore of an opened image's stored package would otherwise put
        # layers on the viewer of a dock that is closing.
        self._lifecycle.stop_pending_restore()

    def _install_application_shutdown_hook(self) -> None:
        """Intercept host shutdown before Qt starts tearing widgets down.

        The dock's own ``closeEvent`` already stops these timers, but a
        main-window close (the annotator X-ing out) is an application quit that
        does not reliably deliver ``closeEvent`` to this docked child, so that
        path can be bypassed. ``QApplication.aboutToQuit`` fires on every quit,
        giving the one hook that always runs before teardown. Qt drops the
        connection automatically when this widget is destroyed, so a dock closed
        earlier in the session needs no manual disconnect.
        """
        app = QApplication.instance()
        if app is not None:
            self._application_shutdown_guard = install_application_shutdown_guard(self)
            app.aboutToQuit.connect(self._on_application_about_to_quit)

    def _on_application_about_to_quit(self) -> None:
        # The application shutdown guard normally flushes the canonical cohort
        # package before permitting Qt to reach this signal. Attempt it once
        # more for host shutdown paths that bypass the event filter, then mark
        # shutdown so the separate recovery working-copy autosave becomes a
        # no-op and no asynchronous writer can overlap teardown.
        try:
            self._cohort_persistence.flush_pending()
            # The application is quitting, so an agreed leave now happens.
            self._cohort_persistence.confirm_left()
        except (AttributeError, RuntimeError):
            pass
        self._shutting_down = True
        try:
            self._stop_widget_owned_timers()
        except (AttributeError, RuntimeError):
            # The widget may already be partway through teardown; a stopped or
            # deleted timer needs no further action.
            pass
        try:
            self.image_list.shutdown_thumbnails()
        except (AttributeError, RuntimeError):
            # The image list may already be gone during host-driven teardown.
            pass

    def closeEvent(self, event) -> None:
        if self._widget_lifecycle_coord is None:
            return QWidget.closeEvent(self, event)
        self._widget_lifecycle_coord.handle_close(event)
        if event.isAccepted():
            self._working_copy_coord.release_recovery_store()
        return None

    def _uninstall_debug_instrumentation(self) -> None:
        try:
            from ciliascope_napari.shared.debug.instrument import (
                uninstall_debug_instrumentation,
            )

            uninstall_debug_instrumentation(self.viewer, self.state)
        except Exception:
            session_log.get_session_logger().exception(
                "debug-instrumentation-uninstall-failed"
            )

    def resizeEvent(self, event) -> None:
        if self._widget_lifecycle_coord is None:
            return QWidget.resizeEvent(self, event)
        return self._widget_lifecycle_coord.handle_resize(event)

    def showEvent(self, event) -> None:
        if self._widget_lifecycle_coord is None:
            return QWidget.showEvent(self, event)
        return self._widget_lifecycle_coord.handle_show(event)

    def event(self, event) -> bool:
        handled = super().event(event)
        if self._widget_lifecycle_coord is not None:
            self._widget_lifecycle_coord.after_event(event)
        return handled

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        self.setMinimumWidth(CILIASCOPE_DOCK_MIN_WIDTH_PX)

        self.ciliaml_workspace_refusal = CiliamlWorkspaceRefusal(
            gated_widgets=lambda: (
                self.sample_loader_section.source_group,
                self.sample_context_strip,
                self.image_list,
                self.corpus_tab_section,
                self.compare_tab_section,
                self.folder_header,
            ),
            gated_pages=self._pages_that_write_to_workspace,
            block_lifted=self._on_workspace_refusal_lifted,
            status=self.set_transient_status,
            parent=self,
        )
        # Connected after the preference routing (wired before the dock is
        # laid out), which gives the session its new workspace folder first:
        # when the refusal lifts, the open image is looked for there.
        self.session.signals.workspace_root_changed.connect(
            self.ciliaml_workspace_refusal.on_workspace_root_changed
        )
        layout.addWidget(self.ciliaml_workspace_refusal.banner)

        if self._workspace_unreachable_notice is not None:
            self.workspace_unreachable_banner = InlineBanner("", parent=self, tier="warning")
            # Set on the label itself: the notice is longer than a banner's
            # brief text, and a folder path is one word to a label, which
            # wraps only between words.
            self.workspace_unreachable_banner.message_label.setText(
                breakable(self._workspace_unreachable_notice)
            )
            dismiss = set_button_role(QPushButton("Dismiss"), "secondary")
            dismiss.setToolTip("Hide this notice.")
            dismiss.clicked.connect(self.workspace_unreachable_banner.hide)
            self.workspace_unreachable_banner.add_widget(dismiss)
            self.sample_loader_section.layout().insertWidget(
                0, self.workspace_unreachable_banner
            )

        # Shown while the loaded folder's record in the workspace is one
        # CiliaML wrote, which is not written into: see _current_cohort_session.
        self.folder_record_refusal_banner = InlineBanner("", parent=self, tier="warning")
        self.folder_record_refusal_banner.hide()
        self.sample_loader_section.layout().insertWidget(
            0, self.folder_record_refusal_banner
        )

        choice = self.sample_loader_section.workspace_choice_panel
        choice.use_offered_requested.connect(self._use_offered_workspace)
        choice.retry_requested.connect(self._retry_unreachable_workspace)
        choice.choose_other_requested.connect(self.settings_section.choose_workspace_root)
        self.settings_section.workspace_chosen.connect(self._on_workspace_chosen)
        if not self._workspace_choice_pending:
            self.sample_loader_section.set_workspace_choice(None)
        elif self._unreachable_workspace_offered is not None:
            self.sample_loader_section.set_workspace_choice(
                self._unreachable_workspace_offered, reachable=False
            )
        else:
            self.sample_loader_section.set_workspace_choice(self.session.workspace_root)

        self.update_banner = UpdateBanner(parent=self)
        layout.addWidget(self.update_banner)

        layout.addWidget(self.sample_context_strip)
        layout.addWidget(self.folder_header)
        # The strips saying the open image cannot be saved sit between the
        # header and the list, outside the splitter, so one showing never
        # takes its height from the rows of the list.
        layout.addWidget(self.image_list.strips)

        self.workflow_tabs = _WorkflowSidebarStrip(parent=self, theme_broker=self.theme_broker)
        self.workflow_tabs.setObjectName("CiliaSCOPEWorkflowTabs")
        self.workflow_tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.workflow_tab_indices: _WorkflowTabIndexMap = _WorkflowTabIndexMap()
        from ciliascope_napari.shell.workflow_tab_composition import (
            add_locked_workflow_tab,
        )

        def _route_to(target_key: str) -> None:
            target = self.workflow_tab_indices.get(target_key)
            if target is not None:
                self.workflow_tabs.setCurrentIndex(target)

        self._build_hosted_sections()
        for spec in SURFACE_REGISTRY:
            if spec.locked_landing is not None:
                add_locked_workflow_tab(
                    self.workflow_tabs,
                    self.workflow_tab_indices,
                    spec.title,
                    spec.sections(self),
                    tooltip=spec.tooltip,
                    key=spec.key,
                    landing_title=spec.locked_landing.title,
                    cta_label=spec.locked_landing.cta_label,
                    cta_target_key=spec.locked_landing.cta_target_key,
                    on_cta=_route_to,
                    gutter_host=self,
                )
                continue
            self._add_workflow_tab(
                spec.title,
                spec.sections(self),
                tooltip=spec.tooltip,
                key=spec.key,
            )
        self.refresh_section_preconditions()
        # Every page the refusal may disable exists now.
        self.ciliaml_workspace_refusal.refresh(self.session.workspace_root)
        for spec in SURFACE_REGISTRY:
            index = self.workflow_tab_indices[spec.key]
            self.workflow_tabs.setTabKey(index, spec.key)
            self.workflow_tabs.setNumeral(index, spec.numeral)
        for band_key, scope in scope_band_starts():
            self.workflow_tabs.setBandKey(self.workflow_tab_indices[band_key], scope)
        # Without a way to train, the Training band has no rows to show, and
        # a heading with nothing under it is not put up.
        training_hidden = self._training_hidden_reason() is not None
        band_of = dict(scope_band_starts())
        for caption_key, caption_text in scope_band_captions():
            if training_hidden and band_of.get(caption_key) == "training":
                continue
            self.workflow_tabs.setBandCaption(self.workflow_tab_indices[caption_key], caption_text)
        self._apply_training_band_visibility()
        self.workflow_tabs.currentChanged.connect(lambda _index: self._sync_header_run_line())
        for sub_key, sub_text in sub_band_captions():
            self.workflow_tabs.setSubCaptionBefore(self.workflow_tab_indices[sub_key], sub_text)
        # A cross-sample surface enables the moment its corpus becomes
        # preparable, so re-evaluate the gated sidebar items whenever the
        # registered packages change.
        self.session.signals.sample_package_dirs_changed.connect(self.refresh_section_preconditions)
        # The Measure stage gates on the sample's current cilium mask. Every
        # refresh of the workflow summary re-evaluates the gated sidebar
        # items (see _refresh_hosted_sections), whether it follows a painted
        # burst, an object added or deleted in one step, or a restore, so
        # Measure unlocks and locks without the user leaving and re-entering
        # the stage. A prediction takes the run_applied path (wired in
        # shell.signal_routing).
        # Reflect basal-body applicability from the start: a fresh sample
        # with no basal-body channel opens with the Masks › Basal bodies disabled.
        self._refresh_basal_tab_availability()
        self._save_blocker_routing = SaveBlockerRoutingCoordinator(
            SaveBlockerRoutingPorts(
                workflow_tab_indices=self.workflow_tab_indices,
                workflow_tab_label=lambda tab: workflow_tab_name_to_key().get(tab.name),
                set_workflow_tab_index=self.workflow_tabs.setCurrentIndex,
                get_cilium_layer=lambda: self.state.layers.mask_layer,
                get_nucleus_layer=lambda: self.state.layers.nucleus_mask_layer,
                replace_selection=self.state.selection.replace_selection,
                set_active_layer=lambda layer: _set_active_layer(self.viewer, layer),
                set_camera_center=lambda center: setattr(self.viewer.camera, "center", center),
                refresh_link_selection_state=(
                    lambda: self._annotate_workflow_coord._refresh_link_selection_state()
                ),
                open_sub_section=self.open_sub_section,
            )
        )
        # The image list and the rail share the dock's height through a
        # splitter: the list opens at eight rows (fewer on a short dock), and
        # a person working through a long folder drags the handle to see more
        # or less of it. Neither side collapses to nothing.
        self.image_list_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.image_list_splitter.setObjectName("CiliaSCOPEImageListSplitter")
        self.image_list_splitter.setChildrenCollapsible(False)
        self.image_list_splitter.addWidget(self.image_list)
        self.image_list_splitter.addWidget(self.workflow_tabs)
        self.image_list_splitter.setStretchFactor(0, 0)
        self.image_list_splitter.setStretchFactor(1, 1)
        layout.addWidget(self.image_list_splitter, 1)
        self._sample_context_routing = SampleContextRoutingController(
            workflow_tabs=self.workflow_tabs,
            workflow_tab_indices=self.workflow_tab_indices,
            sample_context_strip=self.sample_context_strip,
            sample_loader_section=self.sample_loader_section,
            session=self.session,
            export_controller_getter=lambda: self.export_section.controller,
            state=self.state,
            footer_controls_getter=(lambda: self.workflow_footer_controls),
            open_sub_section=self.open_sub_section,
        )
        # Opening Save for training inside Masks surfaces the blocker footer
        # the way entering a tab does, and the undo affordance follows suit.
        self.annotate_section.sub_section_changed.connect(
            lambda _key: self._sync_export_blocker_footer_source()
        )
        self.annotate_section.sub_section_changed.connect(
            lambda _key: self._refresh_footer_undo_visibility()
        )
        self._last_workflow_tab_index = self.workflow_tabs.currentIndex()
        self.workflow_tabs.currentChanged.connect(
            self._annotate_workflow_coord._on_workflow_tab_changed
        )
        self.workflow_tabs.currentChanged.connect(lambda _i: self._refresh_footer_undo_visibility())
        self.workflow_tabs.currentChanged.connect(
            lambda _i: self._sync_export_blocker_footer_source()
        )
        self.workflow_tabs.currentChanged.connect(lambda _i: self.refresh_overlap_banner())
        self.workflow_tabs.currentChanged.connect(self._log_workflow_tab_changed)
        self.linking_section.set_link_tab_active(self._sub_section_is_active("links"))
        self.annotate_section.sub_section_changed.connect(
            self._annotate_workflow_coord._on_sub_section_changed
        )
        # One footer row: the status line, then Undo and the pixel size at
        # its right end. Nothing is said when there is nothing to say.
        self.footer_row = QWidget(self)
        self.footer_row.setObjectName("CiliaSCOPEFooterRow")
        allow_narrow_width(self.footer_row)
        footer_row_layout = QHBoxLayout(self.footer_row)
        footer_row_layout.setContentsMargins(0, 0, 0, 0)
        footer_row_layout.setSpacing(8)
        footer_row_layout.addWidget(self.status_label, 1)
        self.workflow_footer_controls = WorkflowFooterControls(
            on_undo_clicked=lambda: self._workspace_undo_coord.undo_latest(),
            parent=self.footer_row,
        )
        self.footer_undo_button = self.workflow_footer_controls.footer_undo_button
        self.workspace_undo_button = self.footer_undo_button
        self.pixel_size_badge = self.workflow_footer_controls.pixel_size_badge
        footer_row_layout.addWidget(self.workflow_footer_controls, 0)
        self.folder_header.pixel_line_shown_changed.connect(
            self.workflow_footer_controls.set_pixel_size_shown_elsewhere
        )
        self.workflow_footer_controls.set_pixel_size_shown_elsewhere(
            self.folder_header.pixel_line_shown()
        )
        layout.addWidget(self.footer_row)
        self.setLayout(layout)
        self._refresh_footer_undo_visibility()

    def _build_annotate_tab_content(self) -> QWidget:
        """Compose the Masks through its surface-owned section."""
        self.annotate_section = AnnotateSection(
            ports=AnnotateSectionPorts(
                state=self.state,
                theme_broker=self.theme_broker,
                sample_loader_section=self.sample_loader_section,
                mask_schema_section=self.mask_schema_section,
                nucleus_object_overlay=self.nucleus_object_overlay,
                build_tool_palette=self._build_tool_palette,
                target_changed=self._handle_annotate_target_changed,
                target_requested=(
                    lambda target_id: self._annotate_workflow_coord._on_target_requested(target_id)
                ),
                active_mask_visibility_toggled=(
                    lambda: self._annotate_workflow_coord._apply_annotate_mask_visibility_filter()
                ),
                merge_selected=(
                    lambda: (
                        self._annotate_workflow_coord._merge_selected_from_multi_instance_panel()
                    )
                ),
                delete_selected=(
                    lambda: (
                        self._annotate_workflow_coord._delete_selected_from_multi_instance_panel()
                    )
                ),
                after_multi_instance_action=(
                    lambda: self._annotate_workflow_coord._after_multi_instance_action()
                ),
                set_transient_status=self.set_transient_status,
                open_surface=self.activate_tab,
                find_objects_availability=self._find_objects_availability,
                masks_present=self._masks_present,
                masks_only_in_working_copy=self._masks_only_in_working_copy_note,
                disconnected_pieces=(
                    lambda: (
                        self._disconnected_pieces.pieces_of_target()
                        if getattr(self, "_disconnected_pieces", None) is not None
                        else ("cilium", ())
                    )
                ),
                split_disconnected_fragments=(
                    lambda: self._disconnected_pieces.split_fragments()
                ),
                save_open_edit=(
                    lambda: (
                        self._annotate_workflow_coord.save_open_edit_before_sub_section_switch()
                    )
                ),
                edit_session_active=(
                    lambda: bool(
                        self._edit_session_coord is not None
                        and (
                            self._edit_session_coord.session.is_active
                            or self._edit_session_coord.object_edit_is_active
                        )
                    )
                ),
                get_action_status_text=(
                    lambda: self.instance_edit_section.status_label.text()
                ),
                split_selected=(
                    lambda: (
                        self._annotate_workflow_coord._split_selected_from_multi_instance_panel()
                    )
                ),
                confirm_split=(
                    lambda: self._annotate_workflow_coord._confirm_split_from_multi_instance_panel()
                ),
                cancel_split=(
                    lambda: self._annotate_workflow_coord._cancel_split_from_multi_instance_panel()
                ),
                get_split_state=(
                    lambda: self._annotate_workflow_coord._split_state_for_multi_instance_panel()
                ),
                refresh_overlap_banner=self.refresh_overlap_banner,
            ),
            parent=self,
        )
        self._annotate_tab_layout = self.annotate_section.body_layout
        self.annotate_target_group = self.annotate_section.annotate_target_group
        self.target_radio = self.annotate_section.target_radio
        self.show_active_mask_only_checkbox = self.annotate_section.show_active_mask_only_checkbox
        self.overlap_banner = self.annotate_section.overlap_banner
        self.overlap_banner_manager = self.annotate_section.overlap_banner_manager
        self.multi_instance_actions_panel = self.annotate_section.multi_instance_actions_panel
        self.tool_palette = self.annotate_section.tool_palette
        self.annotate_target_hint_label = self.annotate_section.annotate_target_hint_label
        self.inactive_sections_footer = self.annotate_section.inactive_sections_footer
        return self.annotate_section

    def refresh_overlap_banner(self) -> None:
        manager = self.overlap_banner_manager
        if manager is not None:
            manager.refresh()

    def _build_save_tab_content(self) -> QWidget:
        container = QWidget()
        allow_narrow_width(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Save for training sits inside Masks, under the tools that make a
        # mask, so the banner offers no button to go there.
        self.save_empty_state_banner = EmptyStateBanner(
            "No annotations to save",
            "",
            parent=container,
        )
        self.save_empty_state_banner.reason_label.setVisible(False)
        layout.addWidget(self.save_empty_state_banner)

        self.save_tab_body = SaveTabSection(
            working_copy_section=self.working_copy_section,
            export_section=self.export_section,
            source_lab_provider=lambda: self.preference_store.current().source_lab,
            remember_source_lab=lambda lab: self.preference_store.update(source_lab=lab),
            parent=container,
        )
        self.save_button = self.save_tab_body.save_button
        self.restore_button = self.save_tab_body.restore_button
        self.finalize_button = self.export_section.export_button
        layout.addWidget(self.save_tab_body)

        self._refresh_save_empty_state_visibility()
        return container

    def _set_save_empty_state_visibility(self) -> None:
        has_mask_state = self.save_tab_body.has_surface_mask_state()
        self.save_empty_state_banner.setVisible(not has_mask_state)
        self.save_tab_body.setVisible(has_mask_state)

    def _refresh_save_empty_state_visibility(self) -> None:
        self._set_save_empty_state_visibility()
        self.save_tab_body.refresh_actions()

    def _handle_annotate_target_changed(self, target: str) -> None:
        self._annotate_workflow_coord._on_annotate_target_changed(target)
        self.refresh_overlap_banner()

    def _runner_configured_for_target(self, target: str) -> bool:
        """True when an inference runner is configured for ``target`` and runnable.

        Drives the Click-add palette tile's enabled state. The contract
        is "a runner is selected AND its dependencies are installed,"
        composed in ``RunSection.has_runnable_runner_for_target`` so a
        recorded-but-uninstalled cilium profile does not falsely
        enable the tile.
        """
        return self.run_section.has_runnable_runner_for_target(target)

    def _click_add_refusal_for_target(self, target: str) -> str | None:
        """Why Click cannot add an object of ``target`` with the chosen model, or ``None``."""

        if target == "cilium":
            return self.run_section.cilium_click_add_refusal()
        return None

    def _build_tool_palette(self) -> ToolPalette:
        """Build the target-aware correction-tool palette."""
        composition = build_tool_palette_composition(
            state=self.state,
            theme_broker=self.theme_broker,
            parent=self,
            smart_add_section=self.smart_add_section,
            instance_edit_section=self.instance_edit_section,
            closed_contour_section=self.closed_contour_section,
            cilium_trace_section=self.cilium_trace_section,
            target_layer_for=lambda target: self._target_router.target_layer_for(target),
            object_edit_active=lambda: bool(
                self.nucleus_object_editor is not None
                and self.nucleus_object_editor.is_editing
            ),
            edit_session_active=lambda: self._edit_session_coord.session.is_active,
            runner_configured_for_target=self._runner_configured_for_target,
            click_add_refusal_for_target=self._click_add_refusal_for_target,
            activate_smart_add=(lambda pane: self._smart_add_coordinator.activate_smart_add(pane)),
            activate_instance_edit=(
                lambda pane, action: self._target_router.activate_instance_edit(
                    pane,
                    action,
                )
            ),
            activate_livewire_outline=(
                lambda pane: self._livewire_tool.activate_livewire_outline(pane)
            ),
            activate_closed_contour=(self.closed_contour_section.activate_vertices_layer),
            activate_cilium_trace=(lambda: self.cilium_trace_section.ensure_points_layer()),
            on_tool_requested=(lambda name: self._annotate_workflow_coord._on_tool_requested(name)),
        )
        self._tool_panes = composition.panes
        self._tool_hooks_by_name = composition.tool_hooks_by_name
        self._target_tool_handlers = composition.target_tool_handlers
        self._add_tool_handlers_by_target = composition.add_tool_handlers_by_target
        self._selection_tool_handlers_by_target = composition.selection_tool_handlers_by_target
        self.brush_options_pane = composition.brush_options_pane
        self.brush_options_pane.size_um_changed.connect(
            lambda _size_um: self.cilium_trace_section.sync_width_to_brush()
        )
        composition.palette.cancel_tool_requested.connect(
            lambda: self._annotate_workflow_coord._cancel_active_annotate_tool()
        )
        return composition.palette

    def _add_workflow_tab(
        self,
        title: str,
        sections: tuple[QWidget, ...],
        *,
        tooltip: str,
        key: str | None = None,
    ) -> int:
        return add_workflow_tab(
            self.workflow_tabs,
            self.workflow_tab_indices,
            title,
            sections,
            tooltip=tooltip,
            key=key,
            gutter_host=self,
        )

    def refresh_section_preconditions(self) -> None:
        """Re-evaluate every gated sidebar item's enabled state and tooltip.

        A surface carrying a precondition is disabled with its reason until the
        precondition is met, and re-enabled with the surface tooltip restored
        once it is. Called on construction and whenever the registered packages
        change, so a cross-sample surface enables the moment its corpus becomes
        preparable. Several gates read the open folder's field statuses; they
        are read once for the pass.
        """

        with self._open_folder_statuses_read_once():
            self._refresh_section_preconditions()

    def _open_folder_statuses_read_once(self):
        """Read the open folder's field statuses once for a refresh that runs no event loop.

        See :meth:`ciliascope.cohort.working_store.CohortWorkingStore.statuses_read_once`.
        No folder record open yet, nothing is held.
        """

        session = self._cohort_session
        return nullcontext() if session is None else session.store.statuses_read_once()

    def _refresh_section_preconditions(self) -> None:
        tabs = self.workflow_tabs
        if tabs is None:
            return
        from ciliascope_napari.shell.sidebar import RowState

        for spec in SURFACE_REGISTRY:
            if spec.precondition is None:
                continue
            index = self.workflow_tab_indices.get(spec.key)
            if index is None:
                continue
            enabled, reason = spec.precondition(self)
            if spec.locked_landing is not None:
                container = tabs.widget(index)
                if enabled:
                    container.set_unlocked()
                    tabs.setRowState(index, RowState.AVAILABLE)
                else:
                    container.set_locked(reason)
                    tabs.setRowState(index, RowState.LOCKED)
                continue
            tabs.setTabEnabled(index, enabled)
            tabs.setTabToolTip(index, reason if (not enabled and reason) else spec.tooltip)

        # The locked landing and the section body are two presentations of
        # the same prerequisite. Keep them on one refresh path: a prediction
        # or paint flush can unlock the outer Measure stage, and its visible
        # button/reason state must stop saying that the same masks are absent.
        # Construction calls this before Measure exists.
        if self.measure_section is not None:
            self.measure_section._refresh_run_state()

    @staticmethod
    def _mask_layer_has_objects(layer) -> bool:
        data = getattr(layer, "data", None)
        return data is not None and bool(np.any(np.asarray(data)))

    def _masks_present(self) -> bool:
        """True when the cilium or the nucleus mask carries any object."""

        return any(
            self._mask_layer_has_objects(layer)
            for layer in (
                self.state.layers.mask_layer,
                self.state.layers.nucleus_mask_layer,
            )
        )

    def _store_restored_working_copy_in_folder(self) -> None:
        """Write the image to the folder after its working copy was restored.

        A restore puts back the multiciliated setting the working copy
        recorded. When the person changed that setting on this image before
        restoring (it was held back from being written then), the setting
        they chose is put in force again first, so the folder and the next
        autosave record it.
        """

        chosen = getattr(self, "_cardinality_chosen_before_restore", None)
        self._cardinality_chosen_before_restore = None
        if chosen is not None and chosen[0] == self._current_field_key():
            if self.state.object_cardinality != chosen[1]:
                self.state.object_cardinality = chosen[1]
                self.settings_section.present_object_cardinality(chosen[1])
                self._mask_coordinator.mark_export_affecting_mutation()
                self._working_copy_coord.schedule_autosave()
        if self._mask_coordinator.take_store_copy_was_corrected():
            # Records that named objects the restored masks do not hold were
            # left out, so the canvas is no longer what the working copy
            # holds and is saved again.
            self._working_copy_coord.schedule_autosave()
        # The canvas holds the image's masks again; if its stored package
        # could not be read, the write below replaces it like any other.
        self._cohort_persistence.working_copy_restored()
        self._cohort_persistence.mark_current_field_edited()

    def _keep_identity_of_unread_package(self, sample_id: str) -> None:
        """Identify an image shown without its stored package as the folder does.

        An image whose stored package cannot be read is shown from its
        source files. Loaded that way it has the identity of an image with
        no package, and the working copy kept for it while its package
        still read is not found under that identity. The image is given
        the folder's sample id and the fingerprint its working copy is kept
        under, found from the working-copy store that names this package,
        and the Masks tab sentence is then worded for whether a working
        copy can be restored.
        """

        persistence = self._cohort_persistence
        if persistence.unread_sample_id() != sample_id:
            return
        session = self._current_cohort_session()
        if session is None:
            return
        manifest = session.store.slot_for(sample_id).package_dir / "sample.yaml"
        fingerprint = recovery_fingerprint_for_package_manifest(
            self.session.workspace_root, manifest
        )
        self.state.identity.keep_identity_of_unread_package(
            sample_id=sample_id, source_fingerprint=fingerprint
        )
        if fingerprint is not None:
            self._working_copy_coord.on_source_changed()
        offered = self._working_copy_holds_what_the_folder_counted(session, sample_id)
        persistence.say_whether_restore_is_offered(
            offered,
            working_copy_falls_short=(
                not offered and self._working_copy_coord.has_current_snapshot()
            ),
        )
        section = self.save_tab_body.working_copy_section
        section.refresh_state()
        self.save_tab_body.refresh_checkpoint_actions()

    def _working_copy_caught_up_or_not(self, dirty: bool) -> None:
        """Record whether the canvas holds a change the working copy lacks.

        Told by the working copy. Once it holds what the canvas shows, there
        is no edit left that "Discard changes" could throw away, so what the
        folder kept for putting itself back is let go.
        """

        self._fov_dirty = bool(dirty)
        persistence = getattr(self, "_cohort_persistence", None)
        if not dirty and persistence is not None:
            persistence.unsaved_edit_settled()

    def _store_split_made_on_reading(self) -> None:
        """Store the masks of an image whose stored label in pieces was split on reading.

        The working copy is written as after any change. The folder is
        written as an automatic update: the image is not flagged edited by
        a person, and the folder's measurement runs are withdrawn only when
        they measured this image. A change held back from the working copy
        is not written to the folder either.
        """

        if self._annotation_mutation_coord.on_annotation_mutated():
            self._cohort_persistence.materialize_current_field(
                measured_runs_follow_this_image=True
            )

    def _working_copy_holds_what_the_folder_counted(self, session, sample_id: str) -> bool:
        """Whether the image's working copy may stand in for its unreadable package.

        See :func:`ciliascope.cohort.working_copy_and_folder.working_copy_covers_unread_package`.
        """

        coordinator = self._working_copy_coord
        if not coordinator.has_current_snapshot():
            return False
        store = coordinator.recovery_store()
        if store is None:
            return False
        heads = store.read_heads()
        descriptor = heads.manual or heads.autosave
        return working_copy_covers_unread_package(
            session.store.field_record(sample_id),
            None if descriptor is None else descriptor.inventory,
        )

    def _canvas_masks(self) -> CanvasMasks:
        """The canvas's masks and declaration, as the folder and the working copy record them."""

        def data(layer):
            return getattr(layer, "data", None)

        return canvas_masks(
            data(self.state.layers.mask_layer),
            data(self.state.layers.nucleus_mask_layer),
            confirmed_no_cilia=bool(self.state.confirmed_no_cilia),
            confirmed_no_nuclei=bool(self.state.confirmed_no_nuclei),
        )

    def _masks_erased_from_folder(self) -> bool:
        """See :func:`ciliascope.cohort.working_copy_and_folder.masks_erased_from_folder`."""

        field = self._current_field_key()
        session = self._current_cohort_session()
        if field is None or session is None:
            return False
        return masks_erased_from_folder(session.store, field[0], self._canvas_masks())

    def _unrestored_work_would_be_buried(self) -> bool:
        """See :func:`ciliascope.cohort.working_copy_and_folder.autosave_would_bury_working_copy`."""

        coordinator = self._working_copy_coord
        inventory = coordinator.restorable_inventory()
        working = coordinator.restorable_mask_record()
        if inventory is None or working is None:
            return False
        field = self._current_field_key()
        session = self._current_cohort_session()
        return autosave_would_bury_working_copy(
            None if session is None else session.store,
            None if field is None else field[0],
            self._canvas_masks(),
            working,
            inventory,
        )

    def _canvas_is_saved_in_the_folder(self) -> bool:
        """See :func:`ciliascope.cohort.working_copy_and_folder.canvas_is_saved_in_the_folder`."""

        field = self._current_field_key()
        session = self._current_cohort_session()
        if field is None or session is None:
            return False
        return canvas_is_saved_in_the_folder(
            session.store,
            field[0],
            self._canvas_masks(),
            write_pending=self._cohort_persistence.has_pending(),
        )

    def _masks_only_in_working_copy_note(self) -> str | None:
        """The Masks tab sentence for an image whose working copy holds what the folder does not.

        An image is opened from the folder: opening restores nothing from
        the working copy and writes nothing. So an image left with masks
        the folder could not store (it had no pixel size, or its sources
        conflicted and none was chosen), or one the application was closed
        on before a package was written, opens without masks. An image
        whose folder write failed after an earlier one succeeded opens with
        the folder's earlier masks. The same holds for the declaration that
        an image has no cilia, which the folder stores with the image's
        package.
        What the working copy holds beyond the canvas and the folder is
        decided by :func:`ciliascope.cohort.working_copy_and_folder.held_only_in_working_copy`;
        this says it and which action brings it back, and with the
        folder's earlier masks on the canvas also that those are the
        folder's. ``None`` while the canvas holds an edit the working copy
        does not have yet, and when the working copy holds nothing more.
        """

        coordinator = self._working_copy_coord
        if self._fov_dirty or coordinator.autosave_is_pending():
            return None
        inventory = coordinator.restorable_inventory()
        working = coordinator.restorable_mask_record()
        if inventory is None or working is None:
            return None
        field = self._current_field_key()
        session = self._current_cohort_session()
        held = held_only_in_working_copy(
            None if session is None else session.store,
            None if field is None else field[0],
            self._canvas_masks(),
            working,
            inventory,
        )
        restore = "“Restore saved draft…” below"
        if not held.in_folder:
            if held.masks and held.declaration:
                return (
                    f"Masks drawn on this image earlier ({inventory.describe()}) and the "
                    "declaration that it has no cilia are in its saved draft, not in the "
                    f"run. {restore} brings them back."
                )
            if held.masks:
                return (
                    f"Masks drawn on this image earlier ({inventory.describe()}) are in its "
                    f"saved draft, not in the run. {restore} brings them back."
                )
        else:
            # The banner shows two sentences, so each note is two.
            if held.masks and held.declaration:
                return (
                    f"The masks shown are the run's; later ones ({inventory.describe()}) "
                    "and the declaration of no cilia are in this image's saved draft. "
                    f"{restore} brings them back."
                )
            if held.erased and held.declaration:
                return (
                    "The masks shown are the run's; a later state with every mask erased "
                    "and the declaration of no cilia are in this image's saved draft. "
                    f"{restore} brings them back."
                )
            if held.erased:
                return (
                    "The masks shown are the run's; a later state with every mask erased "
                    f"is in this image's saved draft. {restore} brings it back."
                )
            if held.masks:
                return (
                    f"The masks shown are the run's; later ones ({inventory.describe()}) "
                    f"are in this image's saved draft. {restore} brings them back."
                )
            if held.undecided:
                return (
                    "The masks shown are the run's; this image's saved draft holds "
                    f"other masks ({inventory.describe()}), which may be the later ones. "
                    f"{restore} brings them back."
                )
        if held.declaration:
            return (
                "The declaration made earlier that this image has no cilia is in its "
                f"saved draft, not in the run. {restore} brings it back."
            )
        return None

    def _find_objects_availability(self) -> tuple[bool, str | None]:
        return self.run_section.find_objects_availability()

    def _refresh_hosted_sections(self) -> None:
        """Bring the surfaces that depend on the masks up to date.

        Parent links appear whenever the cilium mask carries objects, with or
        without nuclei: a cilium whose cell lies outside the frame is still
        marked an orphan there. If the cilium mask becomes empty while Parent
        links is open, return to the mask tools before hiding the
        now-inapplicable section.

        The gated surfaces are re-evaluated as well. Measure is enabled by
        the masks on the canvas, so its buttons and the reason they give
        must follow every change to them, including one the folder could
        not store (an image with no pixel size yet, or with a conflict
        among its sources that no choice has settled).
        """

        links = self.links_group
        if links is not None:
            has_cilia = self._mask_layer_has_objects(self.state.layers.mask_layer)
            if not has_cilia and self.annotate_section.active_sub_section() == "links":
                self.annotate_section.set_active_sub_section("masks")
            links.setVisible(has_cilia)
        self._sync_inactive_sections_footer()
        self.annotate_section.refresh_empty_state()
        self.refresh_section_preconditions()

    def _refresh_basal_tab_availability(self) -> None:
        """Show the basal-body section on every image with bound channels,
        unless its per-image override turns basal bodies off. If the user was
        in it when it closes, the mask tools take over.
        """

        group = self.basal_group
        if group is None:
            return
        enabled = _basal_workflow_tab_enabled(self.state)
        group.setVisible(enabled)
        group.setToolTip(
            "Review basal-body point annotations."
            if enabled
            else (
                "Basal bodies is closed on this image: no image is loaded, its "
                "channel roles conflict, or basal bodies are turned off for it "
                "on the Load images tab."
            )
        )
        if not enabled and self.annotate_section.active_sub_section() == "basal":
            self.annotate_section.set_active_sub_section("masks")

    def _dock_widget(self) -> QDockWidget | None:
        return self._widget_lifecycle_coord.dock_widget()

    # Tab routing and sample switcher load wiring
    # ----------------------------------------------------------------

    def activate_tab(self, name: str) -> None:
        """Activate a workflow tab by route key or tab key."""

        self._sample_context_routing.activate_tab(name)

    def _on_sample_chosen(self, sample_id: str) -> None:
        """Load the package for a sample the switcher dropdown picked.

        The workspace ledger restricts the switcher to finalized
        samples, whose package directories sit under the session's
        package export root. The loader's existing ``load_package``
        call handles error surfacing if the directory is missing or
        invalid.
        """

        self._sample_context_routing.on_sample_chosen(sample_id)

    def _sync_header_sample_switcher(self) -> None:
        """Render the header switcher for active FOVs or saved packages."""

        self._sample_context_routing.sync_header_sample_switcher()

    def _log_workflow_tab_changed(self, index: int) -> None:
        label = None
        for tab_label, tab_index in self.workflow_tab_indices.items():
            if tab_index == index:
                label = tab_label
                break
        session_log.get_session_logger().info(f"workflow-tab-changed index={index} tab={label!r}")

    def _refresh_footer_undo_visibility(self) -> None:
        """Show the footer Undo button only on edit-originating tabs."""

        self._sample_context_routing.refresh_footer_undo_visibility()

    def set_footer_pixel_size_badge(
        self,
        *,
        pixel_size_um: float | None,
        pixel_size_source: str | None,
    ) -> None:
        """Update the footer pixel-size badge from the sample loader."""

        probe_result = self.state.pixel_size.probe_result
        out_of_range = None if probe_result is None else probe_result.out_of_range
        self.folder_header.set_pixel_size(
            pixel_size_um,
            pixel_size_source,
            out_of_range_um=(
                None if out_of_range is None else float(out_of_range.pixel_size_um)
            ),
            out_of_range_source=(
                None if out_of_range is None else str(out_of_range.source)
            ),
            accepted_range_um=PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
            source_word=self.sample_loader_section.pixel_size_source_word_in_use(
                pixel_size_source
            ),
        )
        footer_controls = self.workflow_footer_controls
        if footer_controls is None:
            return
        footer_controls.set_pixel_size_badge(
            pixel_size_um=pixel_size_um,
            pixel_size_source=pixel_size_source,
        )

    # Save blocker workflow-tab routing -------------------------------

    def activate_workflow_tab(self, tab: WorkflowTab) -> None:
        """Route a typed Save blocker target to its workflow tab."""

        self._save_blocker_routing.activate_workflow_tab(tab)

    def activate_save_blocker_entry(self, entry: BlockerEntry) -> None:
        """Route a Save blocker and select its concrete object when available."""

        self._save_blocker_routing.activate_blocker_entry(entry)

    def can_activate_workflow_tab(self, tab: WorkflowTab) -> bool:
        """True when this dock has a visible workflow tab for ``tab``."""

        return self._save_blocker_routing.can_activate_workflow_tab(tab)

    # Forwarding accessors --------------------------------------------
    # Drag and drop uses the same identity and calibration editors as Load.
    @property
    def pixel_size_um_spin(self):
        return self.sample_loader_section.pixel_size_um_spin

    @property
    def pixel_size_warning_badge(self):
        return self.sample_loader_section.pixel_size_warning_badge

    @property
    def pixel_size_row_label(self):
        return self.sample_loader_section.pixel_size_row_label

    @property
    def export_sample_button(self):
        return self.export_section.export_button

    @property
    def sample_id_edit(self):
        return self.sample_loader_section.sample_id_edit

    @property
    def annotator_edit(self):
        return self.sample_loader_section.annotator_edit

    @property
    def slide_id_edit(self):
        return self.sample_loader_section.slide_id_edit

    @property
    def pixel_size_um_source(self):
        return self.sample_loader_section.pixel_size_um_source

    @pixel_size_um_source.setter
    def pixel_size_um_source(self, value) -> None:
        self.sample_loader_section.pixel_size_um_source = value
