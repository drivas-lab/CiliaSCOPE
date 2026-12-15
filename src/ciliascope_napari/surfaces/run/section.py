"""Inference-backed predictions for fresh-sample annotation.

This section surfaces the model runs a lab member can lean on when
starting from near-zero on a fresh sample:

1. "Find nuclei" runs the selected available nucleus prediction
   method on the nucleus image channel. Cellpose-SAM is one optional
   runner when it is available on the host; unavailable runners are
   not shown in the active chooser. On first run the section creates
   the nucleus Labels layer and writes the prediction wholesale. On
   re-run, unchanged prior predictions are replaced; painted edits
   are kept unless the annotator uses ``Discard and find nuclei again``. The
   unedited prediction is retained on ``AnnotationState`` so a later
   export carries the ``nucleus_predicted`` companion mask plus the
   runner identifier as provenance.

2. "Find cilia" runs the selected cilia model profile on the
   nucleus and cilium image channels. On first run the section
   creates the primary ``cilium-instance`` Labels layer; on re-run it
   replaces unchanged prior predictions and keeps painted edits while no
   downstream parent-link or basal-body records exist. Once downstream records
   exist, ``Find cilia again`` stays blocked and ``Discard and re-predict
   cilia`` names that it clears parent-link and basal-body records before
   relabeling can invalidate them silently.

Basal-body suggestion and correction live in Masks › Basal bodies, so Find objects
only owns segmentation mask prediction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtWidgets import (
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.runtime.devices import (
    add_device_probe_listener,
    background_device_probe_failure,
    remove_device_probe_listener,
    start_background_device_probe,
)
from ciliascope.batch.progress import FieldProgress
from ciliascope.knowledge.channels.input_bindings import cilium_model_stain_caveat
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.model_profiles import CONDITIONED_CILIUM_ARTIFACT_FORMAT
from ciliascope.data.labels import label_ids
from ciliascope.inference.profiles.artifact_registry import (
    AvailableCiliumProfile,
)
from ciliascope.inference.runners.nucleus_runner import (
    get_nucleus_runner_info,
    iter_available_nucleus_runners,
)
from ciliascope.runtime.safety_policy import (
    InferenceFailureReport,
)
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.disclosure_group import DisclosureGroup
from ciliascope_napari.shared.chrome.wrapping_controls import WrappingCheckBox
from ciliascope_napari.shared.chrome.eliding_combobox import (
    ElidingComboBox,
)
from ciliascope_napari.shared.chrome.dock_input_widgets import (
    DockComboBox,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.layers.layer_helpers import (
    default_clock,
    layer_removal_cancelled_by_widget,
    sample_layer_retirement_active_for_viewer,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    apply_cilium_label_layer_style,
)
from ciliascope.state.annotation_state import (
    AnnotationState,
    cilium_model_image_layer,
    image_layer_for_marker,
)
from ciliascope.state.registries.filter_params import NucleusFilterParams
from ciliascope.inference.postprocess.nucleus_postprocess import DEFAULT_NUCLEUS_AUTO_DIAMETER
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope.state.session_signals import SessionSignals, should_reseed_default
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.shared.status.run_status_panel import RunStatusPanel
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoaderExportPort,
)
from ciliascope_napari.surfaces.run.cilium_filters import (
    CiliumFilterControlCoordinator,
    CiliumFilterControlPorts,
)
from ciliascope_napari.surfaces.run.cilium_profile_selector import (
    CiliumProfileSelectorCoordinator,
    CiliumProfileSelectorPorts,
)
from ciliascope_napari.surfaces.run.profile_presentation import profile_tooltip
from ciliascope_napari.surfaces.run.controller import (
    InferenceRunController,
)
from ciliascope_napari.surfaces.run.execution import RunExecutionController
from ciliascope_napari.surfaces.run.helpers import (
    _refresh_preservation_tooltip_text,
    _valid_pixel_size_um,
)
from ciliascope.inference.nucleus_diameter import (
    runner_consumes_nucleus_diameter as _runner_consumes_nucleus_diameter,
)
from ciliascope_napari.surfaces.run.nucleus_filters import (
    NucleusFilterControlCoordinator,
    NucleusFilterControlPorts,
)
from ciliascope_napari.surfaces.run.presentation import (
    RunActionButtonState,
    RunCancelButtonState,
    RunEmptyStateBannerState,
    present_cilium_replace_action,
    present_cilium_run_action,
    present_nucleus_replace_action,
    present_nucleus_run_action,
    present_run_empty_state,
)
from ciliascope_napari.surfaces.run.profile_resolver import (
    CiliumProfileResolver,
)
from ciliascope_napari.surfaces.run.profile_resolver import (
    default_discover_nucleus_profiles as discover_nucleus_profiles,
)
from ciliascope_napari.surfaces.run.records import (
    CiliumProfileFallback,
    CiliumRunContext,
    NucleusRunContext,
)
from ciliascope_napari.surfaces.run.run_coordinator import (
    PredictionRunCoordinator,
    RunCoordinatorPorts,
)
from ciliascope_napari.surfaces.run.widgets import (
    RunCiliumFilterControls,
    RunExecutionControls,
    RunExecutionControlsAdapter,
    RunNucleusDiameterControls,
)

# The run panel's stop tooltip for a folder run; a live run on one image
# carries its own while it goes.
_FOLDER_STOP_TOOLTIP = (
    "Finish the image being worked on, then stop. Images already done keep "
    "their results."
)
_NUCLEUS_PREDICTED_COMPANION_ROLE = "nucleus_predicted"
_CILIUM_PREDICTED_COMPANION_ROLE = "cilium_predicted"
_ADVANCED_TOOLTIP = (
    "Choose models, set the nucleus diameter and size filters, or "
    "predict one object type at a time."
)
_FIND_THIS_TOOLTIP = "Find nuclei and cilia in the image on the canvas."
# The button that opens the Load images tab when "Find in this image" waits on
# a step taken there; a reason names that tab with these words.
_LOAD_ROUTE_TEXT = "Go to Load images"
_LOAD_ROUTE_KEY = "Load"
_LOAD_ROUTE_TEXT_IN_REASON = "Load images"


# What an empty nucleus picker shows, rather than a blank box.
_NO_NUCLEUS_MODEL = "No nucleus model installed"


class _DeviceProbeRelay(QObject):
    """Carries the end of the background device check to the UI thread.

    The check calls :meth:`notify` on its worker thread; ``finished`` is
    delivered queued to the Run section's handler on the thread it lives on.
    """

    finished = Signal()

    def notify(self) -> None:
        try:
            self.finished.emit()
        except RuntimeError:
            # The dock was closed and this object deleted while the check ran.
            pass


class RunSection(QWidget):
    """Model run controls for nucleus, cilium, and basal-body suggestions."""

    # Fires after either run path writes new state. Payload-free:
    # consumers re-read the relevant state slice rather than branching on a
    # role identifier, so emitting a string that mixed a companion-role id
    # ("nucleus_predicted") with an ad-hoc event name ("basal_body") is out.
    run_applied = Signal()
    # Just before ``run_applied``, when a cilium run's prediction became the
    # whole cilium mask of the open image: every cilium on it was found by
    # this run, none is one the image was opened with. The dock's folder
    # write then records the image's cilia as found again.
    cilium_mask_found_whole = Signal()
    # (target) just before and just after an applied prediction writes an
    # existing mask layer of that target ("cilium" or "nucleus"); the dock
    # makes the write and the records it changes one undo step.
    prediction_replacing_layer = Signal(str)
    prediction_replaced_layer = Signal(str)
    # (basal-body records before the run) when a run that created the cilium
    # layer placed model-predicted base points; the Basal tab records the
    # undo step that gives the records back.
    model_base_points_placed = Signal(object)
    # A conditioned cascade run's parentage (a ``CascadeParentage``), once
    # its nuclei and cilia are on the canvas; the linking surface carries
    # its links onto them.
    cascade_parentage_ready = Signal(object)
    prediction_busy_changed = Signal(bool)
    status_event = Signal(str, str)
    """(source, message); source is a footer status source name."""
    load_requested = Signal()
    annotate_requested = Signal()

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        nucleus_runner_factories: Mapping[str, Callable[[], object]] | None = None,
        cilium_runner_factory: Callable[[], object] | None = None,
        sample_loader_export_port: SampleLoaderExportPort | None = None,
        preference_signals: SessionSignals | None = None,
        load_preferences: Callable[[], UserPreferences],
        update_preferences: Callable[..., UserPreferences],
        clock: Callable[[], str] | None = None,
        elapsed_timer: Callable[[], float] | None = None,
        folder_provider: Callable[[], object | None] | None = None,
        find_all: Callable[[str], None] | None = None,
        find_all_availability: (
            Callable[[str], tuple[bool, str | None]] | None
        ) = None,
        find_all_scope_count: Callable[[str], int | None] | None = None,
        folder_running: Callable[[], bool] | None = None,
        stop_folder_run: Callable[[], None] | None = None,
        open_surface: Callable[[str], None] | None = None,
        current_field: Callable[[], tuple[str, str] | None] | None = None,
        no_folder_reason: Callable[[], str | None] | None = None,
        open_image: Callable[[str], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self.model_profiles_revision = 0
        # Why a folder that is open is not offered as a folder here, when
        # there is a cause to act on; None when no folder is open.
        self._no_folder_reason = no_folder_reason or (lambda: None)
        # The loaded folder, for the "Find in all N images" action: the
        # provider returns the folder session (with ``field_count``) or None;
        # ``find_all`` starts the background run over a scope ("remaining" or
        # "all"); ``find_all_availability`` says whether it can start and why not.
        self._folder_provider = folder_provider or (lambda: None)
        self._find_all = find_all
        self._folder_run_is_running = folder_running or (lambda: False)
        self._live_run_failed = False
        self._find_all_availability = find_all_availability or (
            lambda _scope: (False, "No run is open.")
        )
        self._find_all_scope_count = find_all_scope_count or (lambda _scope: None)
        self._stop_folder_run = stop_folder_run
        self._open_surface = open_surface
        # The current image as the folder knows it: its store sample id and
        # the short label to show. The live run reports under the same id
        # a folder run would, so its row and the folder rows agree.
        self._current_field = current_field
        # Opens a folder image by its store sample id: a failed or skipped
        # image's row on the run panel opens that image.
        self._open_image = open_image
        self._live_run_open = False
        self._live_sample_id: str | None = None
        self._published_prediction_busy = False
        # The loader export port owns conflict detection for the role-axis
        # Channels group. Without that named provider the run blockers would
        # surface missing-role copy during a same-channel conflict, sending
        # the user to add a missing channel rather than to resolve the
        # contested one.
        self._sample_loader_export = sample_loader_export_port
        self._clock = clock or default_clock
        self._elapsed_timer = elapsed_timer or time.perf_counter
        self._preference_signals = preference_signals
        self._load_preferences = load_preferences
        self._update_preferences = update_preferences
        # Construct the resolver before _build_ui() so combo population
        # during UI build can call through to the resolver.  The combo
        # data getters are lambdas that close over ``self``; the lambda
        # bodies are not evaluated until called, by which time _build_ui
        # has created the combo widgets.
        self._resolver = CiliumProfileResolver(
            state=state,
            nucleus_runner_factories=nucleus_runner_factories,
            cilium_runner_factory=cilium_runner_factory,
            get_cilium_combo_data=lambda: self.cilium_model_combo.currentData(),
            get_nucleus_combo_data=lambda: self.nucleus_runner_combo.currentData(),
            iter_available_nucleus_runners=iter_available_nucleus_runners,
            get_nucleus_runner_info=get_nucleus_runner_info,
            discover_nucleus_profiles=discover_nucleus_profiles,
        )
        # Structured record of the last recorded-but-unavailable cilium
        # profile, refreshed on every run-section UI update. Tests pin
        # behavior against this contract instead of the formatted copy
        # so display-string edits do not break invariants.
        self._cilium_profile_fallback: CiliumProfileFallback | None = None
        # Whether the nucleus picker holds a model the person chose, rather
        # than one the picker selected by itself; a finished device check
        # replaces only the latter with the default.
        self._nucleus_model_chosen = False
        self._device_probe_relay = _DeviceProbeRelay(self)
        self._device_probe_relay.finished.connect(self._on_device_probe_finished)
        notify = self._device_probe_relay.notify
        add_device_probe_listener(notify)
        self.destroyed.connect(lambda *_args: remove_device_probe_listener(notify))
        self._build_ui()
        self._execution = RunExecutionController(
            parent=self,
            state=self.state,
            elapsed_timer=self._elapsed_timer,
            run_nucleus_button=self.run_nucleus_button,
            cancel_nucleus_button=self.cancel_nucleus_button,
            nucleus_run_progress=self.nucleus_run_progress,
            run_cilium_button=self.run_cilium_button,
            cancel_cilium_button=self.cancel_cilium_button,
            cilium_run_progress=self.cilium_run_progress,
            apply_cancel_button_state=self._apply_cancel_button_state,
            refresh_nucleus_button=self._refresh_nucleus_button,
            refresh_nucleus_replace_button=self._refresh_nucleus_replace_button,
            refresh_cilium_button=self._refresh_cilium_button,
            refresh_cilium_replace_button=self._refresh_cilium_replace_button,
            clear_nucleus_failure_panel=self._clear_nucleus_failure_panel,
            clear_cilium_failure_panel=self._clear_cilium_failure_panel,
            chain_pending_cilium=self._chain_pending_cilium,
            settle_nucleus=self._settle_nucleus_run,
            settle_cilium=self._settle_cilium_run,
        )
        self.prediction_busy_changed.connect(self._on_prediction_busy_changed)
        self._cilium_filter_coordinator = CiliumFilterControlCoordinator(
            CiliumFilterControlPorts(
                min_major_spin=self.cilium_filter_min_major_spin,
                min_aspect_spin=self.cilium_filter_min_aspect_spin,
                min_area_spin=self.cilium_filter_min_area_spin,
                min_mean_intensity_spin=self.cilium_filter_min_mean_intensity_spin,
                min_length_spin=self.cilium_filter_min_length_spin,
                max_length_spin=self.cilium_filter_max_length_spin,
                show_length_span=self._cilium_filter_controls.show_length_span,
                revert_button=self.cilium_filter_revert_button,
                state=self.state,
                resolver=self._resolver,
                cilium_runner_factory_available=(
                    lambda: self._cilium_runner_factory is not None
                ),
                load_preferences=self._load_preferences,
                update_preferences=self._update_preferences,
            )
        )
        self._nucleus_filter_coordinator = NucleusFilterControlCoordinator(
            NucleusFilterControlPorts(
                min_diameter_spin=self.nucleus_min_diameter_spin,
                max_diameter_spin=self.nucleus_max_diameter_spin,
                state=self.state,
                resolver=self._resolver,
                status_label=self.nucleus_status_label,
                emit_status=self._emit_status,
                emit_failure=self._emit_failure,
                refresh_controls=self.refresh_controls,
                load_preferences=self._load_preferences,
                update_preferences=self._update_preferences,
            )
        )
        self._cilium_profile_selector = CiliumProfileSelectorCoordinator(
            CiliumProfileSelectorPorts(
                cilium_model_combo=self.cilium_model_combo,
                resolver=self._resolver,
                state=self.state,
                preference_signals=self._preference_signals,
                cilium_runner_factory_available=(
                    lambda: self._cilium_runner_factory is not None
                ),
                refresh_cilium_filter_summary=(
                    lambda: self._refresh_cilium_filter_summary()
                ),
                refresh_cilium_button=lambda: self._refresh_cilium_button(),
                refresh_cilium_replace_button=(
                    lambda: self._refresh_cilium_replace_button()
                ),
                cilium_profile_fallback_setter=(
                    lambda value: setattr(self, "_cilium_profile_fallback", value)
                ),
            )
        )
        self._connect_preference_signals()
        # Construct the controller after _build_ui() since it needs
        # the fully-wired section (status labels, combo widgets, etc.).
        self._controller = InferenceRunController(
            state=state,
            resolver=self._resolver,
            has_role_conflict=(
                self._sample_loader_export.has_role_conflict
                if self._sample_loader_export is not None
                else None
            ),
            find_image_layer_for_marker=self._find_image_layer_for_marker,
            find_cilium_model_image_layer=lambda: self._find_cilium_model_image_layer(),
            is_nucleus_running=self._nucleus_run_is_running,
            is_cilium_running=self._cilium_run_is_running,
            emit_failure=self._emit_failure,
            emit_status=self._emit_status,
            show_preflight_warning=lambda title, message: (
                self._show_preflight_warning_dialog(title, message)
            ),
            valid_pixel_size_um=lambda value: _valid_pixel_size_um(value),
        )
        # The coordinator owns the run-and-apply lifecycle: it reads the
        # blocker, resolves the runner, gates the preflight, launches the
        # worker through the execution controller, and applies the result
        # to AnnotationState. The section just forwards the public run
        # entry points and exposes the section-side seams below.
        self._run_coordinator = PredictionRunCoordinator(
            viewer=self.viewer,
            state=state,
            execution=self._execution,
            controller=self._controller,
            resolver=self._resolver,
            ports=RunCoordinatorPorts(
                nucleus_status_label=self.nucleus_status_label,
                cilium_status_label=self.cilium_status_label,
                nucleus_details_panel=self.nucleus_details_panel,
                cilium_details_panel=self.cilium_details_panel,
                nucleus_show_details_button=self.nucleus_show_details_button,
                cilium_show_details_button=self.cilium_show_details_button,
                find_image_layer_for_marker=(
                    lambda marker_id: self._find_image_layer_for_marker(marker_id)
                ),
                find_cilium_model_image_layer=(
                    lambda: self._find_cilium_model_image_layer()
                ),
                emit_status=self._emit_status,
                emit_progress=self._emit_progress,
                emit_failure=self._emit_failure,
                set_status_tooltip=self._set_status_tooltip,
                populate_failure_panel=self._populate_failure_panel,
                disable_nucleus_run_buttons=self._disable_nucleus_run_buttons,
                disable_cilium_run_buttons=self._disable_cilium_run_buttons,
                refresh_nucleus_button=self._refresh_nucleus_button,
                refresh_nucleus_replace_button=self._refresh_nucleus_replace_button,
                refresh_cilium_button=self._refresh_cilium_button,
                refresh_cilium_replace_button=self._refresh_cilium_replace_button,
                refresh_controls=self.refresh_controls,
                add_cilium_labels_layer=self._add_cilium_labels_layer,
                style_cilium_labels_layer=(
                    lambda layer: apply_cilium_label_layer_style(
                        layer, self._load_preferences(), state=self.state
                    )
                ),
                set_active_layer=self._set_active_layer,
                cilium_image_scale_translate=self._cilium_image_scale_translate,
                cilium_run_blocker=self._cilium_run_blocker,
                cilium_model_combo_text=lambda: self.cilium_model_combo.currentText(),
                cilium_filter_overrides_for_run=self._cilium_filter_overrides_for_run,
                cilium_length_bounds_for_run=self.cilium_length_bounds_for_run,
                emit_run_applied=self.run_applied.emit,
                emit_cilium_mask_found_whole=self.cilium_mask_found_whole.emit,
                emit_layer_replacing=self.prediction_replacing_layer.emit,
                emit_layer_replaced=self.prediction_replaced_layer.emit,
                record_model_base_points=self.model_base_points_placed.emit,
                carry_cascade_parentage=self.cascade_parentage_ready.emit,
                run_cilium_entry=lambda: self.run_cilium(),
                nucleus_run_succeeded_slot=self._on_nucleus_run_succeeded,
                nucleus_run_failed_slot=self._on_nucleus_run_failed_structured,
                cilium_run_succeeded_slot=self._on_cilium_run_succeeded,
                cilium_run_failed_slot=self._on_cilium_run_failed_structured,
            ),
        )
        self.refresh_controls()
        self._connect_layer_removed()

    def _connect_preference_signals(self) -> None:
        if self._preference_signals is None:
            return
        self._preference_signals.nucleus_diameter_changed.connect(
            self._on_nucleus_diameter_preference_changed
        )
        self._preference_signals.nucleus_inference_auto_diameter_changed.connect(
            self._on_nucleus_auto_diameter_preference_changed
        )
        self._preference_signals.cilium_filter_defaults_changed.connect(
            self._on_cilium_filter_default_preference_changed
        )
        # Choosing a model in a picker saves it as the remembered choice, which
        # comes back here; the picker then already holds it and keeps it. A
        # remembered choice changed elsewhere is shown afresh.
        self._preference_signals.nucleus_profile_id_changed.connect(
            lambda _old, new: self._refresh_nucleus_runner_combo(
                preserve_current_selection=self.nucleus_runner_combo.currentData() == new
            )
        )
        self._preference_signals.cilium_profile_id_changed.connect(
            lambda _old, new: self._refresh_cilium_model_combo(
                preserve_current_selection=self.cilium_model_combo.currentData() == new
            )
        )

    def _show_preflight_warning_dialog(self, title: str, message: str) -> bool:
        """Ask the user to confirm a preflight warning; True means proceed."""
        choice = QMessageBox.warning(
            self,
            title,
            message,
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return choice == QMessageBox.Yes

    # Runner factories live on the resolver and worker threads on the
    # execution controller; these properties expose them on the section so
    # tests can inject fake runners and the dock can poll the cilium thread.

    @property
    def _nucleus_runner_factories(self):
        return self._resolver._nucleus_runner_factories

    @_nucleus_runner_factories.setter
    def _nucleus_runner_factories(self, value):
        self._resolver._nucleus_runner_factories = value

    @property
    def _cilium_runner_factory(self):
        return self._resolver._cilium_runner_factory

    @_cilium_runner_factory.setter
    def _cilium_runner_factory(self, value):
        self._resolver._cilium_runner_factory = value

    @property
    def _nucleus_run_thread(self):
        return self._execution.nucleus_thread

    @_nucleus_run_thread.setter
    def _nucleus_run_thread(self, value) -> None:
        self._execution.nucleus_thread = value

    @property
    def _cilium_run_thread(self):
        return self._execution.cilium_thread

    @_cilium_run_thread.setter
    def _cilium_run_thread(self, value) -> None:
        self._execution.cilium_thread = value

    @property
    def _pending_cilium_after_nucleus(self) -> bool:
        return self._run_coordinator.pending_cilium_after_nucleus

    @_pending_cilium_after_nucleus.setter
    def _pending_cilium_after_nucleus(self, value: bool) -> None:
        if value:
            self._run_coordinator.schedule_cilium_after_nucleus()
        else:
            self._run_coordinator.clear_pending_cilium()

    def _connect_layer_removed(self) -> None:
        """Clear the cached nucleus-layer reference when it disappears.

        If the annotator removes the nucleus Labels layer by hand, the
        section's cached reference on ``state.layers.nucleus_mask_layer`` is
        stale. Re-running the model with a stale reference would
        write into a detached layer. This subscription clears the
        reference so the next run re-creates a fresh layer.
        """
        events = getattr(getattr(self.viewer, "layers", None), "events", None)
        if events is not None and hasattr(events, "removed"):
            events.removed.connect(self._on_layer_removed)

    def _on_layer_removed(self, event) -> None:
        removed_layer = getattr(event, "value", None)
        if removed_layer is None:
            return
        if layer_removal_cancelled_by_widget(self.viewer, removed_layer):
            return
        nucleus_layer_removed = same_layer(
            removed_layer,
            self.state.layers.nucleus_mask_layer,
        )
        cilium_layer_removed = same_layer(removed_layer, self.state.layers.mask_layer)
        if not (nucleus_layer_removed or cilium_layer_removed):
            return
        if nucleus_layer_removed and cilium_layer_removed:
            self.state.layers.clear_after_cancel()
        elif nucleus_layer_removed:
            self.state.layers.set_nucleus_mask_layer(None)
        elif cilium_layer_removed:
            self.state.layers.set_mask_layer(None)
        if nucleus_layer_removed:
            self.state.prediction.clear_target("nucleus")
        if cilium_layer_removed:
            self.state.schema = None
            self.state.link.clear()
            self.state.basal_body.clear()
            self.state.prediction.clear_target("cilium")
        if sample_layer_retirement_active_for_viewer(self.viewer):
            return
        self.refresh_controls()

    # UI construction --------------------------------------------------

    def _build_ui(self) -> None:
        self._build_nucleus_group()
        self._build_cilium_group()
        self._execution_controls_adapter = RunExecutionControlsAdapter(
            nucleus=self._nucleus_execution_controls,
            cilium=self._cilium_execution_controls,
        )
        self.empty_state_action_button = set_button_role(
            QPushButton("Open images", self), "primary"
        )
        self.empty_state_action_button.clicked.connect(self._empty_state_action_clicked)
        # The title and the button say it; no sentence under the title.
        self.empty_state_banner = EmptyStateBanner(
            "No image open",
            "",
            (self.empty_state_action_button,),
            parent=self,
        )
        self.empty_state_banner.reason_label.setVisible(False)

        for status_label in (
            self.nucleus_status_label,
            self.cilium_status_label,
        ):
            status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            allow_narrow_width(status_label)

        self._build_find_block()
        # The per-model groups (model choice, diameter, filters, per-target
        # run buttons) sit under one disclosure below the primary actions.
        # It starts open, so the filter values every run applies are in view
        # before the first click; it still folds away on a short screen.
        self.advanced_group = DisclosureGroup(
            "Advanced",
            _ADVANCED_TOOLTIP,
            checked=True,
            inner=True,
            parent=self,
        )
        self.advanced_group.content_layout.addWidget(self.nucleus_group)
        self.advanced_group.content_layout.addWidget(self.cilium_group)
        # The group rewrites its heading when it is opened or closed; the
        # note on filters in force is put back after it.
        self.advanced_group.toggled.connect(lambda _checked: self._refresh_filters_in_force())

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.empty_state_banner)
        outer.addWidget(self.find_block)
        outer.addWidget(self.advanced_group)

    def _build_find_block(self) -> None:
        """The two primary actions, their scope toggle, and the run status panel."""

        # No heading: the rail item above names the page, and a heading
        # here would say it again.
        self.find_block = QWidget(self)
        allow_narrow_width(self.find_block)
        layout = QVBoxLayout(self.find_block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.find_this_button = set_button_role(
            QPushButton("Find in this image", self.find_block), "primary"
        )
        self.find_this_button.setToolTip(_FIND_THIS_TOOLTIP)
        # Whether "Find in this image" can run now, and the first step it
        # waits on when it cannot; the Masks tab asks for both when an image
        # has no masks yet.
        self._find_this_ready = False
        self._find_this_reason = ""
        self.find_this_button.clicked.connect(self.find_in_this_image)
        allow_narrow_width(self.find_this_button)
        layout.addWidget(self.find_this_button)

        # Shown while "Find in this image" waits on one step taken on the Load
        # images tab, and opens that tab; the step itself is the button's
        # tooltip.
        self.find_this_route_button = set_button_role(
            QPushButton(_LOAD_ROUTE_TEXT, self.find_block), "secondary"
        )
        self.find_this_route_button.clicked.connect(
            lambda _checked=False: self._on_next_step(_LOAD_ROUTE_KEY)
        )
        self.find_this_route_button.setVisible(False)
        allow_narrow_width(self.find_this_route_button)
        layout.addWidget(self.find_this_route_button)

        self.find_all_button = set_button_role(
            QPushButton("Find in all images", self.find_block), "secondary"
        )
        self.find_all_button.clicked.connect(self._on_find_all_clicked)
        allow_narrow_width(self.find_all_button)
        layout.addWidget(self.find_all_button)

        self.skip_done_checkbox = WrappingCheckBox(
            "Skip images already found", self.find_block
        )
        self.skip_done_checkbox.setChecked(True)
        self.skip_done_checkbox.toggled.connect(self._refresh_find_block)
        self.skip_done_checkbox.setToolTip(
            "Keep existing masks; untick to find objects in every image again."
        )
        allow_narrow_width(self.skip_done_checkbox)
        layout.addWidget(self.skip_done_checkbox)

        # One row per image while a run is going, for the live run and for
        # the folder run alike; hidden until a run starts.
        self.run_status_panel = RunStatusPanel(
            on_stop=self._on_stop_run,
            on_next=self._on_next_step,
            on_open_image=self._open_image,
            parent=self.find_block,
        )
        layout.addWidget(self.run_status_panel)

    def find_objects_availability(self) -> tuple[bool, str | None]:
        """Whether "Find in this image" can run now, and the first step it waits on if not."""

        if self._find_this_ready:
            return True, None
        return False, self._find_this_reason or None

    def refresh_find_availability(self) -> None:
        """Refresh Find actions after the folder's plan or readiness changes."""

        self._refresh_find_block()

    def _refresh_find_block(self) -> None:
        """Enable the primary actions from the per-model readiness.

        A disabled action says why in its tooltip.
        """

        sample_loaded = self._sample_is_loaded()
        self.find_block.setVisible(sample_loaded)
        if not sample_loaded:
            self._find_this_ready = False
            self._find_this_reason = ""
            return
        folder_running = bool(self._folder_run_is_running())
        running = (
            self._nucleus_run_is_running()
            or self._cilium_run_is_running()
            or folder_running
        )
        nucleus_ready = self._nucleus_ready()
        cilium_ready = self._cilium_ready()
        can_find = (nucleus_ready or cilium_ready) and not running
        self._find_this_ready = can_find
        self.find_this_button.setEnabled(can_find)

        reasons: list[str] = []
        if folder_running:
            reasons.append("Finding or measuring in every image is going on.")
        elif running:
            reasons.append("Objects are being found.")
        else:
            if not cilium_ready:
                reasons.append(
                    self._controller._cilium_run_blocker()
                    or self.run_cilium_button.toolTip()
                    or "The cilia model cannot run."
                )
            if not nucleus_ready:
                reasons.append(
                    self._controller._nucleus_run_blocker()
                    or self.run_nucleus_button.toolTip()
                    or "The nuclei model cannot run."
                )
        # With one model ready the button runs that model alone and says so;
        # its tooltip is why the other model cannot run.
        only = None
        if can_find and not (nucleus_ready and cilium_ready):
            only = "nuclei" if nucleus_ready else "cilia"
        self.find_this_button.setText(
            "Find in this image" if only is None else f"Find {only} in this image"
        )
        if only is not None:
            find_this_hint = reasons[0] if reasons else ""
        elif can_find:
            find_this_hint = _FIND_THIS_TOOLTIP
        else:
            waiting = list(dict.fromkeys(reason for reason in reasons if reason))
            requirement = pixel_size_requirement()
            if waiting and all(reason.startswith(requirement) for reason in waiting):
                # Both models wait on the same step, so it is said once.
                waiting = [f"{requirement} on the Load images tab to find objects in this image."]
            find_this_hint = " ".join(waiting)
        # The reason another tab reads is the first one: the step that comes
        # first, in one sentence.
        self._find_this_reason = "" if can_find else (reasons[0] if reasons else find_this_hint)
        self.find_this_button.setToolTip(find_this_hint)
        # Every step it waits on is taken on Load images: one button there.
        self.find_this_route_button.setVisible(
            not can_find
            and not running
            and self._open_surface is not None
            and bool(reasons)
            and all(_LOAD_ROUTE_TEXT_IN_REASON in reason for reason in reasons)
        )

        folder = self._folder_provider()
        count = int(getattr(folder, "field_count", 0) or 0) if folder is not None else 0
        scope = "remaining" if self.skip_done_checkbox.isChecked() else "all"
        scope_count = self._find_all_scope_count(scope)
        if count == 0:
            # No folder is open; a remaining-count of zero would read as
            # "Find in 0 remaining images" over a single loaded image.
            button_text = "Find in all images"
        elif scope == "remaining" and scope_count is not None:
            if scope_count == 0:
                findable = self._find_all_scope_count("all")
                button_text = (
                    f"All {count} images found"
                    if findable is None or findable == count
                    else f"{findable} of {count} images found"
                )
            else:
                noun = "image" if scope_count == 1 else "images"
                button_text = f"Find in {scope_count} remaining {noun}"
        else:
            # Images the folder plan leaves out (a missing channel or pixel
            # size) are not part of the work, so "all" is said only when
            # every image of the folder is.
            work = scope_count if scope_count is not None else count
            noun = "image" if work == 1 else "images"
            button_text = (
                f"Find in all {work} {noun}" if work == count else f"Find in {work} {noun}"
            )
        self.find_all_button.setText(button_text)
        findable_all = self._find_all_scope_count("all") if count > 1 else None
        left_out = count - findable_all if findable_all is not None else 0
        # Images the folder action leaves out explain a count on the button
        # smaller than the folder's; the tooltip says how many and why.
        left_out_note = ""
        if left_out > 0:
            one = left_out == 1
            counted = getattr(folder, "images_on_another_cilium_stain", None)
            on_another_stain = int(counted()) if callable(counted) else 0
            lacking = (
                f"{'it lacks' if one else 'they lack'} a channel or a usable pixel size"
            )
            # An image whose own channel decisions put its cilia on another
            # stain than the rest is left out alone, so the run's masks are
            # all found on one stain.
            elsewhere = (
                f"{'its' if one else 'their'} cilia are on another stain than "
                "the other images'"
            )
            if on_another_stain >= left_out:
                why = elsewhere
            elif on_another_stain:
                why = f"{lacking}, or {elsewhere}"
            else:
                why = lacking
            # The Load images tab's "cannot be measured" line opens the list
            # of the images the folder plan leaves out, each with its reason;
            # the image list above the tabs marks only a missing pixel size.
            left_out_note = (
                f"{left_out} of {count} images {'is' if one else 'are'} left out: "
                f"{why}. Load images lists which."
            )
        scope_ok, scope_reason = self._find_all_availability(scope)
        folder_cause = self._no_folder_reason()
        # With one image open and no folder, there is nothing for the folder
        # action to do; it is shown only for a folder, or when an open folder
        # cannot be worked on as one (the reason is its tooltip).
        folder_action_shown = count > 1 or bool(folder_cause)
        self.find_all_button.setVisible(folder_action_shown)
        self.skip_done_checkbox.setVisible(folder_action_shown)
        button_ok = bool(
            scope_ok
            and count > 1
            and self._find_all is not None
            and not (scope == "remaining" and scope_count == 0)
        )
        self.find_all_button.setEnabled(button_ok)
        if button_ok:
            find_all_hint = ""
        elif count <= 1:
            find_all_hint = folder_cause or ""
        else:
            find_all_hint = (
                scope_reason or "Finding objects in every image of this run is not available."
            )
        self.find_all_button.setToolTip(
            f"{find_all_hint} {left_out_note}".strip()
        )
        all_scope_ok, _all_scope_reason = self._find_all_availability("all")
        self.skip_done_checkbox.setEnabled(
            bool(all_scope_ok and count > 1 and self._find_all is not None)
        )

    def _own_filters_in_force(self) -> tuple[str, ...]:
        """Which filters the next run applies with values that are not the built-in ones.

        The cilium thresholds count when they differ from the selected
        model's own, the nucleus size filter when its bounds differ from the
        built-in ones. Both are kept between runs of the application, so
        they can be in force without having been touched in this one.
        """

        own: list[str] = []
        coordinator = getattr(self, "_cilium_filter_coordinator", None)
        if coordinator is not None and coordinator.thresholds_differ_from_model():
            own.append("cilium filters")
        if self.state.filter_params.nucleus_filter != NucleusFilterParams(
            recover_edge_truncated=self.state.filter_params.nucleus_filter.recover_edge_truncated,
            min_visible_arc_angle_deg=(
                self.state.filter_params.nucleus_filter.min_visible_arc_angle_deg
            ),
        ):
            own.append("nucleus size filter")
        return tuple(own)

    def _refresh_filters_in_force(self) -> None:
        """Say on the Advanced heading, open or closed, that own filter values are in force.

        The primary actions above the heading run with whatever the groups
        under it hold. While the heading is closed nothing else on the page
        shows that those are not the models' own values.
        """

        if not hasattr(self, "advanced_group"):
            return
        own = self._own_filters_in_force()
        marker = "▼" if self.advanced_group.isChecked() else "▶"
        self.advanced_group.setTitle(
            f"{marker} Advanced (your filters in use)" if own else f"{marker} Advanced"
        )
        tooltip = _ADVANCED_TOOLTIP
        if own:
            tooltip += (
                f" In use now with values set here, in this or an earlier run: "
                f"{' and '.join(own)}."
            )
        self.advanced_group.setToolTip(tooltip)
        if hasattr(self, "cilium_filter_options_group"):
            self.cilium_filter_options_group.refresh_title()

    def _cilium_filter_options_group_title(self) -> str:
        coordinator = getattr(self, "_cilium_filter_coordinator", None)
        if coordinator is not None and coordinator.thresholds_differ_from_model():
            return "Cilium filters (yours)"
        return "Cilium filters"

    def find_in_this_image(self) -> None:
        """Find every object type the image is ready for, nuclei first."""

        sample_id, label = self._current_field_key()
        self._live_sample_id = sample_id
        self._live_run_failed = False
        self._live_run_stopped = False
        self.run_status_panel.begin(
            total=1, sample_ids=[sample_id], labels={sample_id: label}
        )
        # One image is the whole run, so its stop cancels it rather than
        # waiting for it to finish.
        self.run_status_panel.stop_button.setText("Stop")
        self.run_status_panel.stop_button.setToolTip(
            "Stop finding objects in this image."
        )
        self.run_status_panel.on_event(
            FieldProgress(sample_id=sample_id, index=1, total=1, phase="predicting")
        )
        self._live_run_open = True
        self._predict_all()
        if not (self._nucleus_run_is_running() or self._cilium_run_is_running()):
            # No run started because every model was blocked, so the row settles as skipped.
            self._settle_live_run(outcome="skipped", detail="no model could run")

    def _current_field_key(self) -> tuple[str, str]:
        """The current image's run-row key and label."""

        if self._current_field is not None:
            key = self._current_field()
            if key is not None:
                return str(key[0]), str(key[1])
        sample_id = getattr(self.state.identity, "sample_id", None)
        label = str(sample_id) if sample_id else "this image"
        return label, label

    def _count_labels(self, layer) -> int | None:
        if layer is None:
            return None
        return len(label_ids(np.asarray(layer.data)))

    def _settle_live_run(self, *, outcome: str, detail: str | None = None) -> None:
        """Close the live row once no run is going and none is chained."""

        if not self._live_run_open:
            return
        if self._nucleus_run_is_running() or self._cilium_run_is_running():
            return
        if self._pending_cilium_after_nucleus:
            return
        self._live_run_open = False
        stopped_by_user = getattr(self, "_live_run_stopped", False) and detail is None
        sample_id = self._live_sample_id or self._current_field_key()[0]
        phase = "failed" if outcome == "failed" else ("skipped" if outcome == "skipped" else "done")
        if stopped_by_user and phase == "failed":
            # A run the user stopped did not fail; the row says who stopped it.
            phase = "cancelled"
        self.run_status_panel.on_event(
            FieldProgress(
                sample_id=sample_id,
                index=1,
                total=1,
                phase=phase,
                outcome=outcome,
                detail=detail,
                nucleus_count=self._count_labels(self.state.layers.nucleus_mask_layer),
                cilium_count=self._count_labels(self.state.layers.mask_layer),
            )
        )
        self.run_status_panel.stop_button.setToolTip(_FOLDER_STOP_TOOLTIP)
        self.run_status_panel.finish()

    def _on_stop_run(self) -> None:
        if self._stop_folder_run is not None:
            # A folder run finishes the image it is on, then stops; its own
            # worker reads the request between images.
            self._stop_folder_run()
        if self._live_run_open:
            # A live run is one image, so stopping it cancels that image's
            # model run. It must not settle as a finished one with counts
            # read off whatever masks the image already carried.
            self._live_run_failed = True
            self._live_run_stopped = True
            self.run_status_panel.stop_button.setText("Stopping…")
            self.cancel_all_runs()

    def _on_next_step(self, key: str) -> None:
        if self._open_surface is not None:
            self._open_surface(key)

    def _on_find_all_clicked(self) -> None:
        if self._find_all is None:
            return
        self._find_all("remaining" if self.skip_done_checkbox.isChecked() else "all")
        self._refresh_find_block()

    def _build_nucleus_group(self) -> None:
        self.nucleus_group = SectionGroup("Nucleus", "", self)
        nucleus_layout = self.nucleus_group.layout()

        nucleus_runner_row = QWidget(self.nucleus_group)
        nucleus_runner_layout = QVBoxLayout(nucleus_runner_row)
        nucleus_runner_layout.setContentsMargins(0, 0, 0, 0)
        nucleus_runner_layout.setSpacing(tokens.dense_row_gap_px)
        self.nucleus_runner_combo = ElidingComboBox(nucleus_runner_row)
        self.nucleus_runner_combo.currentIndexChanged.connect(
            self._on_nucleus_runner_selection_changed
        )
        # Picking the model already shown is a choice too, though the index
        # does not change.
        self.nucleus_runner_combo.activated.connect(self._mark_nucleus_model_chosen)
        self.nucleus_runner_combo.popup_about_to_open.connect(
            self._recheck_failed_device_probe
        )
        self.nucleus_runner_combo.setMinimumContentsLength(0)
        self.nucleus_runner_combo.setSizeAdjustPolicy(
            DockComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        allow_narrow_width(self.nucleus_runner_combo)
        nucleus_runner_layout.addWidget(self.nucleus_runner_combo)

        nucleus_diameter = RunNucleusDiameterControls(
            title=self._nucleus_diameter_options_group_title,
            inference_diameter_um=float(
                self.state.filter_params.nucleus_inference.diameter_um
            ),
            auto_diameter=bool(
                self.state.filter_params.nucleus_inference.auto_diameter
            ),
            min_diameter_um=float(self.state.filter_params.nucleus_filter.min_diameter_um),
            max_diameter_um=self.state.filter_params.nucleus_filter.max_diameter_um,
            recover_edge_truncated=bool(
                self.state.filter_params.nucleus_filter.recover_edge_truncated
            ),
            edge_recovery_available=self._nucleus_edge_recovery_available(),
            min_visible_arc_angle_deg=float(
                self.state.filter_params.nucleus_filter.min_visible_arc_angle_deg
            ),
            on_inference_diameter_changed=self._on_nucleus_inference_diameter_changed,
            on_auto_diameter_toggled=self._on_nucleus_inference_auto_diameter_toggled,
            on_filter_changed=self._on_nucleus_filter_changed,
            on_edge_recovery_toggled=self._on_nucleus_edge_recovery_toggled,
            on_min_visible_arc_angle_changed=(
                self._on_nucleus_min_visible_arc_angle_changed
            ),
            parent=self.nucleus_group,
        )
        self._nucleus_diameter_controls = nucleus_diameter
        self.nucleus_diameter_options_group = (
            nucleus_diameter.nucleus_diameter_options_group
        )
        self.nucleus_inference_options_group = self.nucleus_diameter_options_group
        self.nucleus_filter_options_group = self.nucleus_diameter_options_group
        self.nucleus_inference_diameter_spin = (
            nucleus_diameter.nucleus_inference_diameter_spin
        )
        self.nucleus_inference_diameter_row = (
            nucleus_diameter.nucleus_inference_diameter_row
        )
        self.nucleus_inference_diameter_label = (
            nucleus_diameter.nucleus_inference_diameter_label
        )
        self.nucleus_inference_auto_diameter_check = (
            nucleus_diameter.nucleus_inference_auto_diameter_check
        )
        self.nucleus_min_diameter_spin = nucleus_diameter.nucleus_min_diameter_spin
        self.nucleus_max_diameter_spin = nucleus_diameter.nucleus_max_diameter_spin
        self.nucleus_recover_edge_truncated_check = (
            nucleus_diameter.nucleus_recover_edge_truncated_check
        )
        self.nucleus_min_visible_arc_angle_spin = (
            nucleus_diameter.nucleus_min_visible_arc_angle_spin
        )
        self.nucleus_min_visible_arc_angle_label = (
            nucleus_diameter.nucleus_min_visible_arc_angle_label
        )
        self._refresh_nucleus_recovery_arc_visibility()
        self._refresh_nucleus_inference_group_visibility()

        nucleus_execution = RunExecutionControls(
            run_text="Find nuclei",
            replace_text="Discard and find nuclei again",
            on_run_clicked=self.run_nucleus,
            on_cancel_clicked=self._on_cancel_nucleus_clicked,
            on_replace_clicked=self.replace_nucleus_prediction,
            on_warning_details_clicked=self._show_warning_details,
            on_show_details_toggled=self._on_nucleus_show_details_toggled,
            parent=self.nucleus_group,
        )
        self._nucleus_execution_controls = nucleus_execution
        self.run_nucleus_button = nucleus_execution.run_button
        self.cancel_nucleus_button = nucleus_execution.cancel_button
        self.replace_nucleus_button = nucleus_execution.replace_button
        self.nucleus_run_progress = nucleus_execution.progress_bar
        self.nucleus_status_label = nucleus_execution.status_label
        self.nucleus_warning_details_button = nucleus_execution.warning_details_button
        self.nucleus_show_details_button = nucleus_execution.show_details_button
        self.nucleus_details_panel = nucleus_execution.details_panel

        nucleus_layout.addWidget(nucleus_runner_row)
        nucleus_layout.addWidget(self.nucleus_diameter_options_group)
        nucleus_layout.addWidget(self.run_nucleus_button)
        nucleus_layout.addWidget(self.cancel_nucleus_button)
        nucleus_layout.addWidget(self.replace_nucleus_button)
        nucleus_layout.addWidget(self.nucleus_run_progress)
        nucleus_layout.addWidget(self.nucleus_status_label)
        nucleus_layout.addWidget(self.nucleus_warning_details_button)
        nucleus_layout.addWidget(self.nucleus_show_details_button)
        nucleus_layout.addWidget(self.nucleus_details_panel)

    def _build_cilium_group(self) -> None:
        self.cilium_group = SectionGroup("Cilium", "", self)
        cilium_layout = self.cilium_group.layout()

        self.cilium_model_combo = ElidingComboBox(self.cilium_group)
        self.cilium_model_combo.currentIndexChanged.connect(
            self._on_cilium_profile_selection_changed
        )
        self.cilium_model_combo.setMinimumContentsLength(0)
        self.cilium_model_combo.setSizeAdjustPolicy(
            DockComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        allow_narrow_width(self.cilium_model_combo)

        cilium_filters = RunCiliumFilterControls(
            title=self._cilium_filter_options_group_title,
            on_filter_changed=self._on_cilium_filter_changed,
            on_revert_clicked=self._revert_cilium_filters_to_profile_defaults,
            parent=self.cilium_group,
        )
        self._cilium_filter_controls = cilium_filters
        self.cilium_filter_options_group = cilium_filters.cilium_filter_options_group
        self.cilium_filter_min_major_spin = cilium_filters.cilium_filter_min_major_spin
        self.cilium_filter_min_aspect_spin = cilium_filters.cilium_filter_min_aspect_spin
        self.cilium_filter_min_area_spin = cilium_filters.cilium_filter_min_area_spin
        self.cilium_filter_min_mean_intensity_spin = (
            cilium_filters.cilium_filter_min_mean_intensity_spin
        )
        self.cilium_filter_min_length_spin = cilium_filters.cilium_filter_min_length_spin
        self.cilium_filter_max_length_spin = cilium_filters.cilium_filter_max_length_spin
        self.cilium_filter_revert_button = cilium_filters.cilium_filter_revert_button

        cilium_execution = RunExecutionControls(
            run_text="Find cilia",
            replace_text="Discard and find cilia again",
            on_run_clicked=self.run_cilium,
            on_cancel_clicked=self._on_cancel_cilium_clicked,
            on_replace_clicked=self.replace_cilium_prediction,
            on_warning_details_clicked=self._show_warning_details,
            on_show_details_toggled=self._on_cilium_show_details_toggled,
            parent=self.cilium_group,
        )
        self._cilium_execution_controls = cilium_execution
        self.run_cilium_button = cilium_execution.run_button
        self.cancel_cilium_button = cilium_execution.cancel_button
        self.replace_cilium_button = cilium_execution.replace_button
        self.cilium_run_progress = cilium_execution.progress_bar
        self.cilium_status_label = cilium_execution.status_label
        self.cilium_warning_details_button = cilium_execution.warning_details_button
        self.cilium_show_details_button = cilium_execution.show_details_button
        self.cilium_details_panel = cilium_execution.details_panel

        cilium_layout.addWidget(self.cilium_model_combo)
        cilium_layout.addWidget(self.cilium_filter_options_group)
        cilium_layout.addWidget(self.run_cilium_button)
        cilium_layout.addWidget(self.cancel_cilium_button)
        cilium_layout.addWidget(self.replace_cilium_button)
        cilium_layout.addWidget(self.cilium_run_progress)
        cilium_layout.addWidget(self.cilium_status_label)
        cilium_layout.addWidget(self.cilium_warning_details_button)
        cilium_layout.addWidget(self.cilium_show_details_button)
        cilium_layout.addWidget(self.cilium_details_panel)

    # Lifecycle hooks --------------------------------------------------

    def on_sample_loaded(self) -> None:
        """Clear prior-sample model state on fresh sample load."""
        self.state.prediction.clear_all()
        self.state.prediction.record_nucleus_filter_provenance(())
        self._record_masks_when_opened()
        for label in (self.nucleus_status_label, self.cilium_status_label):
            self._set_status_tooltip(label, "")
            self._set_warning_details(label, "")
        self.refresh_controls()

    def on_package_loaded(self) -> None:
        """Pick up prediction state rehydrated by the sample loader.

        The sample loader has already populated state.prediction.predicted_nucleus_mask
        and state.prediction.prediction_source_model_ids from the reloaded package.
        Rebuild the editable-layer merge baseline from the raw companion
        so CiliaSCOPE-filtered tiny objects are not mistaken for painted
        deletions on the next run. The package's nucleus provenance is kept
        as loaded; rebuilding the baseline does not write provenance.

        The nucleus and cilium masks the image opened with are recorded, so
        a later "Find" keeps every object on them, including those that
        are pixel for pixel the prediction they started from.
        """
        self._record_masks_when_opened()
        self._resolver._nucleus_edit_baseline()
        self._seed_rehydrated_prediction_run_contexts()
        self.refresh_controls()
        # An opened package shows the nucleus model that predicted it; a model
        # chosen after opening it is kept from then on.
        self._nucleus_model_chosen = False
        self._refresh_nucleus_runner_combo(preserve_current_selection=False)

    def _record_masks_when_opened(self) -> None:
        """Record the nucleus and cilium masks as the image now shows them.

        Called once an image has been opened (a sample package, a saved
        working copy, the folder's stored copy, or the image files alone)
        and its layers are on the canvas. A copy is recorded, since the
        layers change as the person edits.
        """

        layers = self.state.layers
        for target, layer in (
            ("nucleus", layers.nucleus_mask_layer),
            ("cilium", layers.mask_layer),
        ):
            data = None if layer is None else getattr(layer, "data", None)
            self.state.prediction.record_mask_when_opened(
                target, None if data is None else np.asarray(data).copy()
            )

    def _seed_rehydrated_prediction_run_contexts(self) -> None:
        prediction = self.state.prediction
        self._execution.nucleus_context = (
            None
            if prediction.predicted_nucleus_mask is None
            else self._capture_nucleus_run_context()
        )
        self._execution.cilium_context = (
            None
            if prediction.predicted_cilium_mask is None
            else self._capture_cilium_run_context()
        )

    def on_schema_selected(self) -> None:
        self.refresh_controls()

    def on_channel_marker_assignments_changed(self) -> None:
        """Refresh controls when the sample's channel→marker assignments change."""
        self.refresh_controls()

    def refresh_controls(self) -> None:
        self._refresh_nucleus_runner_combo()
        self._refresh_nucleus_button()
        self._refresh_nucleus_replace_button()
        self._refresh_cilium_model_combo()
        self._refresh_cilium_button()
        self._refresh_cilium_replace_button()
        self._refresh_empty_state_visibility()
        self._refresh_find_block()

    def _sample_is_loaded(self) -> bool:
        return bool(self.state.image_layer is not None or self.state.image_layers)

    def _nucleus_ready(self) -> bool:
        """Whether the nucleus run can start, read inside its own group.

        The per-model groups sit under a collapsible group box, which disables
        its children while collapsed; the readiness the primary actions need
        is the run button's own state, not the disclosure's.
        """

        return self.run_nucleus_button.isEnabledTo(self.nucleus_group)

    def _cilium_ready(self) -> bool:
        return self.run_cilium_button.isEnabledTo(self.cilium_group)

    def _refresh_empty_state_visibility(self) -> None:
        # The banner covers one state only: nothing on the canvas. Once a
        # sample is loaded the Find block leads, whatever the masks' state,
        # and the per-model groups sit behind Advanced.
        banner_state = present_run_empty_state(sample_loaded=self._sample_is_loaded())
        self._apply_empty_state_banner_state(banner_state)

    def _apply_empty_state_banner_state(
        self,
        state: RunEmptyStateBannerState,
    ) -> None:
        self.empty_state_banner.setVisible(state.banner_visible)
        if state.banner_visible:
            self.empty_state_banner.title_label.setText(state.title)
            self.empty_state_banner.reason_label.setText(state.reason)
            self.empty_state_action_button.setText(state.action_text)
            self.empty_state_action_button.setEnabled(state.action_enabled)
            self.empty_state_action_button.setToolTip(state.action_tooltip)
        self.advanced_group.setVisible(state.segmentation_groups_visible)

    def _empty_state_action_clicked(self) -> None:
        if not self._sample_is_loaded():
            self.load_requested.emit()
            return
        self._predict_all()

    def _predict_all(self) -> None:
        """Run every prediction the sample is ready for.

        Nucleus first when ready, because the cilium runner reads the
        nucleus surface; the cilium kickoff is chained off the
        nucleus-succeeded signal so it sees the freshly-applied
        prediction. When only one runner is ready, run it directly.
        """

        nucleus_ready = self._nucleus_ready()
        cilium_ready = self._cilium_ready()
        selected_cilium_profile = self._resolver._selected_cilium_profile()
        conditioned_ready = (
            cilium_ready
            and selected_cilium_profile is not None
            and selected_cilium_profile.artifact_format
            == CONDITIONED_CILIUM_ARTIFACT_FORMAT
        )
        if conditioned_ready:
            self._run_coordinator.schedule_conditioned_predict_all()
            self.run_cilium()
            return
        if nucleus_ready and cilium_ready:
            self._run_coordinator.schedule_cilium_after_nucleus()
            self.run_nucleus()
            return
        self._run_coordinator.clear_pending_cilium()
        if nucleus_ready:
            self.run_nucleus()
            return
        if cilium_ready:
            self.run_cilium()

    def _refresh_nucleus_inference_group_visibility(self) -> None:
        """Show inference-only diameter controls only when the runner consumes them.

        The diameter itself is shown only while native resolution is off,
        the one setting under which it is used.
        """

        runner_id = self._selected_nucleus_registry_runner_id()
        visible = _runner_consumes_nucleus_diameter(runner_id)
        diameter_used = visible and not bool(
            self.state.filter_params.nucleus_inference.auto_diameter
        )
        self.nucleus_inference_diameter_row.setVisible(diameter_used)
        self.nucleus_inference_diameter_spin.setVisible(diameter_used)
        self.nucleus_inference_auto_diameter_check.setVisible(visible)
        if self.nucleus_inference_diameter_label is not None:
            self.nucleus_inference_diameter_label.setVisible(diameter_used)
        self.nucleus_diameter_options_group.refresh_title()

    def _selected_nucleus_registry_runner_id(self) -> str | None:
        profile_id = self._resolver._selected_nucleus_runner_id()
        if profile_id is None:
            return None
        return self._resolver._nucleus_runner_id_for_profile_id(profile_id)

    def _on_nucleus_inference_diameter_changed(self, value: float) -> None:
        diameter = float(value)
        self.state.filter_params.update_nucleus_inference(diameter_um=diameter)
        self.nucleus_diameter_options_group.refresh_title()
        # Persist so an imaging protocol's typical diameter survives a
        # sample switch; the per-sample working-copy YAML still wins
        # when the next sample carries its own value.
        prefs = self._load_preferences()
        if prefs.nucleus_inference_diameter_um != diameter:
            self._update_preferences(
                nucleus_inference_diameter_um=diameter,
            )
        self._queue_prediction_scope_refresh()

    def _on_nucleus_diameter_preference_changed(
        self,
        old_value: object,
        new_value: object,
    ) -> None:
        if new_value is None:
            return
        current_value = float(self.state.filter_params.nucleus_inference.diameter_um)
        if not should_reseed_default(
            override_active=False,
            current_value=current_value,
            old_default=old_value,
            editor=self.nucleus_inference_diameter_spin,
        ):
            return
        self.nucleus_inference_diameter_spin.setValue(float(new_value))

    def _on_nucleus_inference_auto_diameter_toggled(self, checked: bool) -> None:
        auto = bool(checked)
        self.state.filter_params.update_nucleus_inference(auto_diameter=auto)
        self.nucleus_inference_diameter_spin.setEnabled(not auto)
        self._refresh_nucleus_inference_group_visibility()
        prefs = self._load_preferences()
        if prefs.nucleus_inference_auto_diameter != auto:
            self._update_preferences(
                nucleus_inference_auto_diameter=auto,
            )
        self._queue_prediction_scope_refresh()

    def _on_nucleus_auto_diameter_preference_changed(
        self,
        old_value: object,
        new_value: object,
    ) -> None:
        if not should_reseed_default(
            override_active=False,
            current_value=bool(self.state.filter_params.nucleus_inference.auto_diameter),
            old_default=(
                DEFAULT_NUCLEUS_AUTO_DIAMETER if old_value is None else bool(old_value)
            ),
            editor=self.nucleus_inference_auto_diameter_check,
        ):
            return
        self.nucleus_inference_auto_diameter_check.setChecked(
            DEFAULT_NUCLEUS_AUTO_DIAMETER if new_value is None else bool(new_value)
        )

    def _nucleus_diameter_options_group_title(self) -> str:
        """Dynamic title for the collapsible nucleus-diameter group.

        When the selected runner consumes the diameter override, this
        surfaces the current diameter (or the native-resolution state) so a
        user who never expands the group still sees what value will be
        forwarded. For runners that ignore the override, the title stays
        generic and the inference-only controls are hidden.

        The diameter is sanitized through :func:`math.isfinite` because
        the registry's inference-diameter slot is mutable from outside
        the spinbox (programmatic state restore, profile load) and
        rendering ``"diameter: nan µm"`` would mislead the user about
        what the runner is going to receive.
        """

        if not _runner_consumes_nucleus_diameter(
            self._selected_nucleus_registry_runner_id()
        ):
            return "Nucleus diameter"
        inference_params = self.state.filter_params.nucleus_inference
        if bool(inference_params.auto_diameter):
            return "Nucleus diameter (native resolution)"
        try:
            diameter_um = float(inference_params.diameter_um)
        except (TypeError, ValueError):
            return "Nucleus diameter"
        if not math.isfinite(diameter_um) or diameter_um <= 0.0:
            return "Nucleus diameter"
        return f"Nucleus diameter ({diameter_um:g} µm)"

    def _nucleus_edge_recovery_available(self) -> bool:
        return True

    def _on_nucleus_edge_recovery_toggled(self, checked: bool) -> None:
        self.state.filter_params.update_nucleus_filter(recover_edge_truncated=bool(checked))
        self.nucleus_min_visible_arc_angle_spin.setEnabled(
            self._nucleus_edge_recovery_available() and bool(checked)
        )
        self._refresh_nucleus_recovery_arc_visibility()
        self._on_nucleus_filter_changed()

    def _on_nucleus_min_visible_arc_angle_changed(self, value: float) -> None:
        self.state.filter_params.update_nucleus_filter(min_visible_arc_angle_deg=float(value))
        if bool(self.state.filter_params.nucleus_filter.recover_edge_truncated):
            self._on_nucleus_filter_changed()

    def _refresh_nucleus_recovery_arc_visibility(self) -> None:
        visible = self._nucleus_edge_recovery_available() and bool(
            self.state.filter_params.nucleus_filter.recover_edge_truncated
        )
        self.nucleus_min_visible_arc_angle_spin.setVisible(visible)
        if self.nucleus_min_visible_arc_angle_label is not None:
            self.nucleus_min_visible_arc_angle_label.setVisible(visible)

    def _on_nucleus_filter_changed(self) -> None:
        self._nucleus_filter_coordinator.on_filter_changed()
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    # Nucleus run ------------------------------------------------

    def run_nucleus(self) -> None:
        self._run_coordinator.run_nucleus(merge_policy="auto")
        self._publish_prediction_busy_state()

    def replace_nucleus_prediction(self) -> None:
        self._run_coordinator.run_nucleus(merge_policy="replace_all")
        self._publish_prediction_busy_state()

    def _disable_nucleus_run_buttons(self) -> None:
        self.run_nucleus_button.setEnabled(False)
        self.replace_nucleus_button.setEnabled(False)

    def _on_nucleus_run_succeeded(
        self,
        new_prediction: np.ndarray,
        expected_shape: tuple[int, ...],
        source_model_id: str,
        device_label: str,
        elapsed_seconds: float,
        warning_messages: tuple[str, ...],
        stray_pieces_dropped: int = 0,
    ) -> None:
        self._run_coordinator.on_nucleus_succeeded(
            new_prediction,
            expected_shape,
            source_model_id,
            device_label,
            elapsed_seconds,
            warning_messages,
            stray_pieces_dropped,
        )

    def _chain_pending_cilium(self) -> None:
        self._run_coordinator.chain_pending_cilium()

    def _settle_nucleus_run(self) -> None:
        """Run nucleus-run teardown on the GUI thread.

        The execution controller is a plain object with no Qt thread
        affinity, so it routes the worker's ``finished`` signal through
        this section method: as a bound method of the section (a QObject on
        the GUI thread), Qt resolves the section as the receiver and queues
        the teardown onto the GUI thread, after the run-applied and failure
        handlers.
        """

        self._execution.finish_nucleus_run()
        self._settle_live_run(outcome=self._live_outcome())
        self._publish_prediction_busy_state()

    def _settle_cilium_run(self) -> None:
        """Run cilium-run teardown on the GUI thread; see
        :meth:`_settle_nucleus_run`."""

        self._execution.finish_cilium_run()
        self._settle_live_run(outcome=self._live_outcome())
        self._publish_prediction_busy_state()

    def _live_outcome(self) -> str:
        """``failed`` when a model run of this pass failed or was cancelled,
        else ``predicted`` when the run left a mask."""

        if self._live_run_failed:
            return "failed"
        has_mask = (
            self.state.layers.nucleus_mask_layer is not None
            or self.state.layers.mask_layer is not None
        )
        return "predicted" if has_mask else "failed"

    def _on_nucleus_run_failed_structured(
        self,
        report: InferenceFailureReport,
        log_directory: str,
    ) -> None:
        self._live_run_failed = True
        self._run_coordinator.on_nucleus_failed(report, log_directory)

    def _nucleus_run_is_running(self) -> bool:
        return self._execution.nucleus_is_running()

    def is_nucleus_running(self) -> bool:
        return self._nucleus_run_is_running()

    def _refresh_nucleus_runner_combo(self, *, preserve_current_selection: bool = True) -> None:
        previous_id = self.nucleus_runner_combo.currentData() if preserve_current_selection else None
        recorded_id = self.state.prediction.prediction_source_model_ids.get(
            _NUCLEUS_PREDICTED_COMPANION_ROLE
        )
        profile_options = self._resolver._nucleus_profile_options()
        available_options = self._resolver._available_nucleus_profile_options()
        available_ids = tuple(profile_id for profile_id, _display in available_options)
        preferred_id = self._load_preferences().nucleus_profile_id
        desired_id = self._resolver._preferred_nucleus_runner_id(
            available_ids=available_ids,
            recorded_id=recorded_id,
            preferred_id=preferred_id,
            previous_id=previous_id if isinstance(previous_id, str) else None,
        )

        self.nucleus_runner_combo.blockSignals(True)
        self.nucleus_runner_combo.clear()
        if not profile_options:
            # The disabled picker names what is missing and holds no model.
            self.nucleus_runner_combo.addItem(_NO_NUCLEUS_MODEL, None)
        for option in profile_options:
            # The name alone, so a narrow dock shortens the name and not a
            # status; the status is the entry's tooltip.
            self.nucleus_runner_combo.addItem(option.display_name, option.profile_id)
            index = self.nucleus_runner_combo.count() - 1
            self.nucleus_runner_combo.setItemData(index, profile_tooltip(
                option.display_name,
                option.model_status,
                option.unavailable_reasons,
                option.held_out_note,
            ), Qt.ItemDataRole.ToolTipRole)
            if option.unavailable_reasons:
                item = self.nucleus_runner_combo.model().item(index)
                if item is not None:
                    item.setEnabled(False)
        if desired_id is not None:
            index = self.nucleus_runner_combo.findData(desired_id)
            if index >= 0:
                self.nucleus_runner_combo.setCurrentIndex(index)
        self.nucleus_runner_combo.blockSignals(False)
        # Programmatic combo updates do not fire ``currentIndexChanged``
        # because we block signals above, so refresh the diameter UI
        # gating ourselves rather than waiting for a user click.
        self._refresh_nucleus_inference_group_visibility()

        recorded_blocker = self._resolver._recorded_nucleus_runner_blocker()
        if recorded_blocker is not None:
            self.nucleus_runner_combo.setEnabled(False)
            self._set_nucleus_combo_tooltip(recorded_blocker)
        elif available_ids:
            self.nucleus_runner_combo.setEnabled(True)
            self._set_nucleus_combo_tooltip()
        elif profile_options:
            self.nucleus_runner_combo.setEnabled(True)
            # The selected model's own entry already says why it cannot run;
            # only with nothing selected does the picker say it for them all.
            self._set_nucleus_combo_tooltip(
                None
                if self._resolver._selected_nucleus_profile_unavailable_reason()
                is not None
                else "The installed nucleus models can't run on this computer."
            )
        else:
            self.nucleus_runner_combo.setEnabled(False)
            self.nucleus_runner_combo.setToolTip("No nucleus models are installed.")
        self._refresh_filters_in_force()

    def _on_device_probe_finished(self) -> None:
        """Re-read which models can run once the background device check ends.

        While the check runs, the Cellpose-SAM models are listed disabled with
        a reason saying so, and the picker selects a model that can already
        run. When it ends, the models it allows become selectable and, unless
        the person has chosen a model, the picker moves to the default.
        """

        self._resolver.refresh_profiles()
        self._refresh_nucleus_runner_combo(
            preserve_current_selection=self._nucleus_model_chosen
        )
        self.refresh_controls()

    def _recheck_failed_device_probe(self) -> None:
        """Ask the device check again as the nucleus model list opens, if it failed.

        Opening the list is when the person wants a model the failed check
        greyed out. The entries then say the check is running, and its end
        refreshes them through :meth:`_on_device_probe_finished`.
        """

        if background_device_probe_failure() is None:
            return
        start_background_device_probe()
        self._resolver.refresh_profiles()
        self._refresh_nucleus_runner_combo(preserve_current_selection=True)

    def _mark_nucleus_model_chosen(self, _index: int = -1) -> None:
        self._nucleus_model_chosen = True

    def _on_nucleus_runner_selection_changed(self, _index: int) -> None:
        self._mark_nucleus_model_chosen()
        self._remember_nucleus_runner_selection()
        self._refresh_nucleus_button()
        self._refresh_nucleus_inference_group_visibility()
        self._set_nucleus_combo_tooltip()
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    def _set_nucleus_combo_tooltip(self, reason: str | None = None) -> None:
        """The picker's tooltip: the selected model's name and status, after
        the reason the picker or the model cannot be used, when there is one."""

        details = str(
            self.nucleus_runner_combo.currentData(Qt.ItemDataRole.ToolTipRole) or ""
        )
        tooltip = f"{reason}\n{details}" if reason and details else (reason or details)
        self.nucleus_runner_combo.setToolTip(tooltip)

    def _remember_nucleus_runner_selection(self) -> None:
        runner_id = self._resolver._selected_nucleus_runner_id()
        if runner_id is None or self._resolver._recorded_nucleus_runner_blocker() is not None:
            return
        if self._resolver._selected_nucleus_profile_unavailable_reason() is not None:
            return
        prefs = self._load_preferences()
        if prefs.nucleus_profile_id == runner_id:
            return
        self._update_preferences(
            nucleus_profile_id=runner_id,
        )

    def _refresh_nucleus_button(self) -> None:
        is_update = self._run_would_be_a_rerun("nucleus")
        is_running = self._nucleus_run_is_running()
        blocker = None if is_running else self._controller._nucleus_run_blocker()
        refresh_tooltip = ""
        if is_update and not is_running and blocker is None:
            policy_text = self._controller._nucleus_run_policy_text("auto")
            refresh_tooltip = _refresh_preservation_tooltip_text(policy_text)
        button_state = present_nucleus_run_action(
            is_update=is_update,
            is_running=is_running,
            blocker=blocker,
            refresh_tooltip=refresh_tooltip,
        )
        self._apply_run_action_button_state(self.run_nucleus_button, button_state)
        if is_running:
            # The run's own progress line is on the status label.
            return
        if button_state.ready_message is not None:
            self._set_ready_status_if_no_result(
                self.nucleus_status_label,
                button_state.ready_message,
                result_prefixes=(
                    "Nuclei refreshed",
                    "Nuclei found again",
                    "Nucleus run failed",
                    "The image changed while finding",
                    "Choose a nucleus model",
                ),
            )

    def _refresh_nucleus_replace_button(self) -> None:
        is_running = self._nucleus_run_is_running()
        button_state = present_nucleus_replace_action(
            is_running=is_running,
            blocker=None if is_running else self._controller._nucleus_run_blocker(),
            has_mask_layer=self.state.layers.nucleus_mask_layer is not None,
        )
        self._apply_run_action_button_state(
            self.replace_nucleus_button,
            button_state,
        )
        # Nothing to discard until a nucleus mask exists.
        self.replace_nucleus_button.setVisible(
            self.state.layers.nucleus_mask_layer is not None
        )

    # Cilium run -------------------------------------------------

    def run_cilium(self) -> None:
        self._run_coordinator.run_cilium(merge_policy="auto")
        self._publish_prediction_busy_state()

    def replace_cilium_prediction(self) -> None:
        self._run_coordinator.run_cilium(merge_policy="replace_all")
        self._publish_prediction_busy_state()

    def _disable_cilium_run_buttons(self) -> None:
        self.run_cilium_button.setEnabled(False)
        self.replace_cilium_button.setEnabled(False)

    def _add_cilium_labels_layer(self, data: np.ndarray, name: str):
        return self.viewer.add_labels(data, name=name)

    def _set_active_layer(self, layer) -> None:
        self.viewer.layers.selection.active = layer

    def _cilium_image_scale_translate(self) -> tuple[object, object] | None:
        cilium_image_layer = self._find_cilium_model_image_layer()
        if cilium_image_layer is None:
            return None
        return tuple(cilium_image_layer.scale), tuple(cilium_image_layer.translate)

    def _on_cilium_run_succeeded(
        self,
        new_prediction: np.ndarray,
        expected_shape: tuple[int, ...],
        source_model_id: str,
        device_label: str,
        elapsed_seconds: float,
        warning_messages: tuple[str, ...],
        input_fingerprints: object,
        result_metadata: Mapping[str, object] | None = None,
    ) -> None:
        self._run_coordinator.on_cilium_succeeded(
            new_prediction,
            expected_shape,
            source_model_id,
            device_label,
            elapsed_seconds,
            warning_messages,
            input_fingerprints,
            result_metadata,
        )

    def _cilium_input_fingerprints_are_current(
        self,
        input_fingerprints: object,
    ) -> bool:
        return self._run_coordinator._cilium_input_fingerprints_are_current(
            input_fingerprints
        )

    def _on_cilium_run_failed_structured(
        self,
        report: InferenceFailureReport,
        log_directory: str,
    ) -> None:
        self._live_run_failed = True
        self._run_coordinator.on_cilium_failed(report, log_directory)

    def _cilium_run_is_running(self) -> bool:
        return self._execution.cilium_is_running()

    def is_cilium_running(self) -> bool:
        return self._cilium_run_is_running()

    def current_cilium_thread(self) -> QThread | None:
        """The thread of the cilium run in flight, or ``None``."""
        return self._execution.cilium_thread

    def _publish_prediction_busy_state(self) -> None:
        busy = self.is_nucleus_running() or self.is_cilium_running()
        if busy == self._published_prediction_busy:
            return
        self._published_prediction_busy = busy
        self.prediction_busy_changed.emit(busy)

    def _on_prediction_busy_changed(self, _busy: bool) -> None:
        # Folder availability is evaluated while a result is applied, before
        # QThread.finished clears the live-run reference. Re-evaluate after
        # every real busy transition so "remaining" counts and blockers never
        # retain that in-flight snapshot.
        self._refresh_find_block()

    # Cancel button + structured-failure expander -------------------

    def cancel_all_runs(self) -> None:
        """Request cooperative cancellation of every active run worker.

        Safe to call from the GUI thread. Each role's worker has its own
        cancel event; setting all of them lets the corresponding child
        processes terminate independently.
        """

        self._run_coordinator.clear_pending_cilium()
        self._execution.cancel_all()

    def active_run_threads(self) -> tuple[QThread | None, QThread | None]:
        """Return the live worker threads for nucleus and cilium runs.

        Used by the dock's close handler to wait briefly for cancelled
        runs to finish before tearing down the widget. ``None`` entries
        indicate the corresponding role is not currently running.
        """

        return self._execution.active_threads()

    def _on_cancel_nucleus_clicked(self) -> None:
        self._live_run_failed = True
        self._run_coordinator.clear_pending_cilium()
        self._execution.cancel_nucleus_from_button()

    def _on_cancel_cilium_clicked(self) -> None:
        self._live_run_failed = True
        self._execution.cancel_cilium_from_button()

    def _apply_cancel_button_state(self, button, state: RunCancelButtonState) -> None:
        self._execution_controls_adapter.apply_cancel_button_state(button, state)

    def _populate_failure_panel(
        self,
        *,
        details_text: QTextEdit,
        details_button: QToolButton,
        report: InferenceFailureReport,
        log_directory: str,
    ) -> None:
        self._execution_controls_adapter.populate_failure_panel(
            details_text=details_text,
            details_button=details_button,
            report=report,
            log_directory=log_directory,
        )

    def _clear_nucleus_failure_panel(self) -> None:
        self._execution_controls_adapter.clear_failure_panel("nucleus")

    def _clear_cilium_failure_panel(self) -> None:
        self._execution_controls_adapter.clear_failure_panel("cilium")

    def _on_nucleus_show_details_toggled(self, checked: bool) -> None:
        self._execution_controls_adapter.set_failure_details_toggled(
            "nucleus",
            checked,
        )

    def _on_cilium_show_details_toggled(self, checked: bool) -> None:
        self._execution_controls_adapter.set_failure_details_toggled(
            "cilium",
            checked,
        )

    def reload_model_profiles(self) -> None:
        """Re-scan model profiles and repopulate the Run pickers.

        Called when a model is trained or installed during the session so
        the newly written pack appears in the relevant picker without a
        restart. Invalidates the resolver's discovery cache first, then
        rebuilds both role pickers from the fresh set, and with them the
        buttons and the reasons under them, which name the installed models.
        """

        # A device check that failed is asked again; its end refreshes the
        # pickers once more.
        if background_device_probe_failure() is not None:
            start_background_device_probe()
        self._resolver.refresh_profiles()
        self.model_profiles_revision += 1
        self.refresh_controls()
        self._queue_prediction_scope_refresh()

    def select_model(self, role: str, profile_id: str) -> bool:
        """Select an installed model in the picker of its role, as a click would; ``False`` when it is not selectable."""

        combo = self.cilium_model_combo if role == "cilium" else self.nucleus_runner_combo
        index = combo.findData(profile_id)
        if index < 0:
            return False
        item = combo.model().item(index)
        if item is not None and not item.isEnabled():
            return False
        combo.setCurrentIndex(index)
        if role != "cilium":
            self._mark_nucleus_model_chosen()
        # Selecting runs the picker's own refresh; report what it holds after.
        return combo.currentData() == profile_id

    def _refresh_cilium_model_combo(
        self, *, preserve_current_selection: bool = True
    ) -> None:
        self._cilium_profile_selector.refresh_model_combo(
            cilium_predicted_companion_role=_CILIUM_PREDICTED_COMPANION_ROLE,
            load_preferences=self._load_preferences,
            preserve_current_selection=preserve_current_selection,
        )
        self._refresh_filters_in_force()

    def _recorded_cilium_profile_fallback(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ) -> CiliumProfileFallback | None:
        return self._cilium_profile_selector.recorded_profile_fallback(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )

    def _recorded_cilium_profile_warning(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ) -> str | None:
        return self._cilium_profile_selector.recorded_profile_warning(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )

    def _queue_prediction_scope_refresh(self) -> None:
        """Refresh folder decisions once after a model or parameter change."""
        from qtpy.QtCore import QTimer

        if getattr(self, '_prediction_refresh_pending', False):
            return
        self._prediction_refresh_pending = True
        QTimer.singleShot(0, self._refresh_prediction_scope)

    def _refresh_prediction_scope(self) -> None:
        self._prediction_refresh_pending = False
        self._refresh_find_block()

    def _on_cilium_profile_selection_changed(self, _index: int) -> None:
        self._cilium_profile_selector.on_selection_changed(
            load_preferences=self._load_preferences,
            update_preferences=self._update_preferences,
        )
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    def _refresh_cilium_filter_summary(self) -> None:
        if not hasattr(self, "_cilium_filter_coordinator"):
            return
        self._cilium_filter_coordinator.refresh_summary()
        self.cilium_filter_options_group.setVisible(
            self._cilium_filter_coordinator.has_a_model()
        )
        self._refresh_filters_in_force()

    def _on_cilium_filter_changed(self) -> None:
        if not hasattr(self, "_cilium_filter_coordinator"):
            return
        self._cilium_filter_coordinator.on_filter_changed()
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    def _on_cilium_filter_default_preference_changed(
        self,
        model_id: str,
        threshold_name: str,
        old_value: object,
        new_value: object,
    ) -> None:
        if not hasattr(self, "_cilium_filter_coordinator"):
            return
        self._cilium_filter_coordinator.on_default_preference_changed(
            model_id,
            threshold_name,
            old_value,
            new_value,
        )
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    def _revert_cilium_filters_to_profile_defaults(self) -> None:
        if not hasattr(self, "_cilium_filter_coordinator"):
            return
        self._cilium_filter_coordinator.revert_to_profile_defaults()
        self._refresh_filters_in_force()
        self._queue_prediction_scope_refresh()

    def _cilium_filter_overrides_for_run(self) -> dict[str, object]:
        return self.cilium_filter_overrides_for_run()

    def cilium_filter_overrides_for_run(self) -> dict[str, object]:
        """Return the current physical cilium filters for any Find scope."""

        return self._cilium_filter_coordinator.overrides_for_run()

    def cilium_length_bounds_for_run(self) -> CiliumLengthBounds:
        """Return the cilium length span set here, for any Find scope."""

        return self._cilium_filter_coordinator.length_bounds_for_run()

    def _nucleus_run_blocker(self) -> str | None:
        # Section-side delegate to the controller predicate. Mirrors
        # the cilium-side delegate (``_cilium_run_blocker``) so callers
        # that hold a section reference can ask for the run-time
        # blocker without reaching across to ``self._controller``.
        return self._controller._nucleus_run_blocker()

    def selected_nucleus_runner_id(self) -> str | None:
        # Section-side delegate to the profile resolver. The smart-add
        # coordinator (and other co-section callers) holds a reference
        # to the run section, not the resolver, and asks the section
        # for the selected runner before invoking a local prompt run.
        return self._resolver._selected_nucleus_runner_id()

    def selected_cilium_profile_id(self) -> str | None:
        # Section-side delegate to the profile resolver, mirroring
        # ``selected_nucleus_runner_id``. Same external-caller story.
        return self._resolver._selected_cilium_profile_id()

    def selected_cilium_profile(self) -> AvailableCiliumProfile | None:
        """The installed cilium model the picker has selected, or ``None``."""

        return self._resolver._selected_cilium_profile()

    def has_runnable_runner_for_target(self, target: str) -> bool:
        """True iff a runner is configured for ``target`` and its deps are installed.

        Public delegate over ``CiliumProfileResolver.has_runnable_runner_for_target``.
        The Click-add palette tile asks the widget which asks this
        method; the contract is the runner-availability half of the
        Find objects's broader run-readiness check, kept separate so the
        tile does not over-block on sample-load or image-data
        prereqs unrelated to runner configuration.
        """
        return self._resolver.has_runnable_runner_for_target(target)

    def cilium_click_add_refusal(self) -> str | None:
        """Why Click cannot add a cilium with the selected cilium model, or ``None``."""

        return self._resolver.cilium_click_add_refusal()

    def _cilium_run_blocker(self) -> str | None:
        # Not a pure controller forwarder: also OR-folds the cilium-
        # filter profile error when the chosen profile cannot be loaded.
        # The filter-profile error is UI-tied state that does not belong
        # on the controller; the section composes the two sources here
        # so callers see one combined blocker.
        blocker = self._controller._cilium_run_blocker()
        if blocker is not None:
            return blocker
        return self._cilium_filter_coordinator.profile_error

    def _run_would_be_a_rerun(self, target: str) -> bool:
        """Whether predicting ``target`` on this image would be predicting it again.

        The button says "again", and its hover text says what a rerun
        keeps, only when a prediction of the target is recorded for the
        image. A mask on the canvas does not make it one: it can be drawn
        by hand, or empty (an image whose nuclei were drawn or predicted
        first is stored with an empty cilium mask and comes back with one).
        """

        prediction = self.state.prediction
        predicted_mask = (
            prediction.predicted_nucleus_mask
            if target == "nucleus"
            else prediction.predicted_cilium_mask
        )
        return predicted_mask is not None or prediction.model_id_for(target) is not None

    def _refresh_cilium_button(self) -> None:
        is_update = self._run_would_be_a_rerun("cilium")
        is_running = self._cilium_run_is_running()
        blocker = None if is_running else self._cilium_run_blocker()
        refresh_tooltip = ""
        recorded_profile_warning = None
        nucleus_mismatch_note = None
        if not is_running and blocker is None:
            available_profiles = self._resolver._available_cilium_profiles()
            recorded_profile_warning = self._recorded_cilium_profile_warning(
                recorded_id=self.state.prediction.prediction_source_model_ids.get(
                    _CILIUM_PREDICTED_COMPANION_ROLE
                ),
                available_profiles=available_profiles,
                desired_id=self._resolver._selected_cilium_profile_id(),
            )
            nucleus_mismatch_note = (
                self._resolver.conditioned_cilium_nucleus_advisory()
            )
            if is_update:
                policy_text = self._controller._cilium_run_policy_text(
                    "auto",
                    downstream_records_present=False,
                )
                refresh_tooltip = _refresh_preservation_tooltip_text(policy_text)
                if self.state.link.links or self.state.basal_body.annotations:
                    refresh_tooltip = (
                        f"{refresh_tooltip} Records for changed cilia are cleared for re-review."
                    )
            stain_caveat = self._cilium_model_stain_caveat()
        else:
            stain_caveat = None
        button_state = present_cilium_run_action(
            is_update=is_update,
            is_running=is_running,
            blocker=blocker,
            refresh_tooltip=refresh_tooltip,
            recorded_profile_warning=recorded_profile_warning,
            nucleus_mismatch_note=nucleus_mismatch_note,
            stain_caveat=stain_caveat,
        )
        self._apply_run_action_button_state(self.run_cilium_button, button_state)
        if is_running:
            # The run's own progress line is on the status label.
            return
        if button_state.ready_message is not None:
            self._set_ready_status_if_no_result(
                self.cilium_status_label,
                button_state.ready_message,
                result_prefixes=(
                    "Cilia refreshed",
                    "Cilia found again",
                    "The image changed while finding",
                    "Cilium run failed",
                ),
            )

    @staticmethod
    def _apply_run_action_button_state(button, state: RunActionButtonState) -> None:
        button.setText(state.text)
        button.setEnabled(state.enabled)
        button.setToolTip(state.tooltip)

    def _refresh_cilium_replace_button(self) -> None:
        is_running = self._cilium_run_is_running()
        downstream_records = bool(self.state.link.links or self.state.basal_body.annotations)
        button_state = present_cilium_replace_action(
            is_running=is_running,
            blocker=None if is_running else self._cilium_run_blocker(),
            has_mask_layer=self.state.layers.mask_layer is not None,
            downstream_records_present=downstream_records,
        )
        self._apply_run_action_button_state(
            self.replace_cilium_button,
            button_state,
        )
        # Nothing to discard until a cilium mask exists.
        self.replace_cilium_button.setVisible(self.state.layers.mask_layer is not None)

    # Shared helpers ---------------------------------------------------

    def _sample_available(self) -> bool:
        return self._controller._sample_available()

    def _set_ready_status_if_no_result(
        self,
        label: QLabel,
        message: str,
        *,
        result_prefixes: tuple[str, ...],
    ) -> None:
        current = label.text()
        tooltip = label.toolTip()
        if (
            tooltip.startswith("Run details:")
            or tooltip == self._RUN_ATTEMPT_RESULT_MARKER
            or any(current.startswith(prefix) for prefix in result_prefixes)
        ):
            return
        self._set_status_visual_state(label, message, tooltip="")

    def _find_image_layer_for_marker(self, marker_id: str):
        return image_layer_for_marker(self.state, marker_id)

    def _find_cilium_model_image_layer(self):
        return cilium_model_image_layer(self.state)

    def _cilium_model_stain_caveat(self) -> str | None:
        """Why a run on this image's cilium channel is outside the model's training, or None."""

        from ciliascope.inference.profiles.model_profile_store import (
            cilium_profile_supported_markers,
        )

        profile_id = self._resolver._selected_cilium_profile_id()
        return cilium_model_stain_caveat(
            self.state.cilium_model_channel(),
            self.state.marker_library(),
            supported_markers=cilium_profile_supported_markers(profile_id),
        )

    def _capture_nucleus_run_context(self) -> NucleusRunContext:
        return self._controller._capture_nucleus_run_context()

    def _capture_cilium_run_context(self) -> CiliumRunContext:
        return self._controller._capture_cilium_run_context()

    def _emit_status(
        self,
        label: QLabel,
        message: str,
        *,
        tooltip: str = "",
        details_button_text: str = "Details",
        ends_run: bool = True,
    ) -> None:
        self._set_status_visual_state(
            label,
            message,
            tooltip=tooltip,
            details_button_text=details_button_text,
        )
        if ends_run:
            # A terminal status (success, discarded result) ends the run's
            # own in-flight progress line before the confirmation toast. A
            # refusal that started no run (``ends_run=False``) must not
            # clear a line another run still owns.
            self.status_event.emit("inference_progress", "")
        self.status_event.emit("transient_action", message)

    def _emit_progress(
        self,
        label: QLabel,
        message: str,
        *,
        tooltip: str = "",
        details_button_text: str = "Details",
    ) -> None:
        """Paint an in-flight progress line and hold it in the footer.

        Unlike ``_emit_status`` this routes through ``inference_progress``,
        which persists until the run ends instead of auto-clearing after a
        few seconds, so a long prediction keeps its progress visible.
        """

        self._set_status_visual_state(
            label,
            message,
            tooltip=tooltip,
            details_button_text=details_button_text,
        )
        self.status_event.emit("inference_progress", message)

    _RUN_ATTEMPT_RESULT_MARKER = "Run attempt result."

    def _emit_failure(self, label: QLabel, message: str) -> None:
        controls = self._owned_execution_controls_for_status_label(label)
        if controls is not None:
            self._execution_controls_adapter.set_failure_status(
                label,
                message,
                tooltip=self._RUN_ATTEMPT_RESULT_MARKER,
            )
        else:
            label.setText(message)
            label.setToolTip(self._RUN_ATTEMPT_RESULT_MARKER)
            self._set_warning_details(label, "")
        # The failed run's own progress line is over; clear it before the
        # failure lands so the footer shows the failure, not a stale tick.
        self.status_event.emit("inference_progress", "")
        self.status_event.emit("runtime_error", message)

    def _set_status_visual_state(
        self,
        label: QLabel,
        message: str,
        *,
        tooltip: str = "",
        details_button_text: str = "Details",
    ) -> None:
        controls = self._owned_execution_controls_for_status_label(label)
        if controls is not None:
            self._execution_controls_adapter.set_status_visual_state(
                label,
                message,
                tooltip=tooltip,
                details_button_text=details_button_text,
            )
        else:
            label.setText(message)
            label.setToolTip(tooltip)
            self._set_warning_details(label, tooltip, button_text=details_button_text)

    def _set_status_text(self, label: QLabel, message: str) -> None:
        controls = self._owned_execution_controls_for_status_label(label)
        if controls is not None:
            self._execution_controls_adapter.set_status_text(label, message)
        else:
            label.setText(message)

    def _set_status_tooltip(self, label: QLabel, tooltip: str) -> None:
        controls = self._owned_execution_controls_for_status_label(label)
        if controls is not None:
            self._execution_controls_adapter.set_status_tooltip(label, tooltip)
        else:
            label.setToolTip(tooltip)

    def _set_warning_details(
        self,
        label: QLabel,
        details: str,
        *,
        button_text: str = "Details",
    ) -> None:
        button = self._warning_button_for_label(label)
        if button is None:
            return
        controls = self._execution_controls_for_warning_button(button)
        if controls is not None:
            controls.set_warning_details(details, button_text=button_text)

    def _execution_controls_for_status_label(
        self,
        label: QLabel,
    ) -> RunExecutionControls | None:
        if label is self.nucleus_status_label:
            return self._execution_controls_adapter.controls_for_target("nucleus")
        if label is self.cilium_status_label:
            return self._execution_controls_adapter.controls_for_target("cilium")
        return None

    def _owned_execution_controls_for_status_label(
        self,
        label: QLabel,
    ) -> RunExecutionControls | None:
        controls = self._execution_controls_for_status_label(label)
        if controls is not None and controls.status_label is label:
            return controls
        return None

    def _execution_controls_for_warning_button(
        self,
        button: QPushButton,
    ) -> RunExecutionControls | None:
        return self._execution_controls_adapter.controls_for_warning_button(button)

    def _warning_button_for_label(self, label: QLabel) -> QPushButton | None:
        if label is self.nucleus_status_label:
            return self._execution_controls_adapter.warning_button_for_target("nucleus")
        if label is self.cilium_status_label:
            return self._execution_controls_adapter.warning_button_for_target("cilium")
        return None

    def _show_warning_details(self, button: QPushButton) -> None:
        details = button.toolTip().strip()
        if not details:
            return
        QMessageBox.information(self, "Run details", details)
