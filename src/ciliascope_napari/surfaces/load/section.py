"""Sample loader section for the annotation dock widget."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, get_mask_schema
from ciliascope.contracts.sample_package import (
    PixelSizeSource,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
)
from ciliascope.io.source.channel_conventions import convention_label
from ciliascope.io.source.folder_survey import FolderSurvey
from ciliascope.io.source.loaders import channel_layer_name
from ciliascope_napari.shared.chrome import (
    DisclosureGroup,
    LabeledLineEditRow,
    SectionGroup,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import show_minimum_as_placeholder
from ciliascope_napari.shared.chrome.labeled_rows import PixelSizeSpinBox
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    center_spinbox,
    make_subsection_caption,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_status_tier,
)
from ciliascope_napari.shared.chrome.eliding_combobox import ElidingComboBox
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.layers.schema_editing import apply_schema_editing_defaults
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    apply_cilium_label_layer_style,
    apply_review_label_layer_style,
)
from ciliascope_napari.shared.overlays.object_overlap.controller import (
    ObjectOverlapController,
)
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope_napari.shared.overlays.object_projection_ui import (
    mark_nucleus_projection_layer_read_only,
)
from ciliascope_napari.shared.viewer.sample_layers import apply_contrast_and_colormap
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope.state.session_signals import SessionSignals
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.shared.copy.workspace_words import OPEN_IMAGES_REFUSAL
from ciliascope_napari.surfaces.load.workspace_choice import WorkspaceChoicePanel
from ciliascope_napari.surfaces.load.channels import SampleLoaderChannelsMixin
from ciliascope_napari.surfaces.load.controller import (
    SampleLoaderController,
    SampleLoaderControllerPorts,
    refuse_disagreeing_marker_definitions,
)
from ciliascope_napari.surfaces.load.conventions import SampleLoaderConventionMixin
from ciliascope.preferences.active_conventions import active_channel_conventions
from ciliascope_napari.surfaces.load.identity import SampleLoaderIdentityMixin
from ciliascope_napari.surfaces.load.identity_presentation import AnnotatorOrigin
from ciliascope_napari.surfaces.load.load_application import (
    SampleLoadApplicationController,
)
from ciliascope_napari.surfaces.load.metadata import SampleLoaderMetadataMixin
from ciliascope_napari.surfaces.load.navigator import SampleLoaderNavigatorMixin
from ciliascope_napari.surfaces.load.pixel_size import (
    TYPICAL_PIXEL_SIZES_LABEL,
    USE_TYPICAL_PIXEL_SIZE_TEXT,
    SampleLoaderPixelSizeMixin,
)
from ciliascope_napari.surfaces.load.view_state import (
    SampleLoaderViewState,
    default_sample_loader_view_state,
)
from ciliascope_napari.surfaces.load.widgets.channel_file_row import ChannelFileRow
from ciliascope_napari.surfaces.load.widgets.cross_source_drift_warning_row import (
    CrossSourceDriftWarningRow,
)
from ciliascope_napari.surfaces.load.widgets.typical_pixel_size_combo import (
    TypicalPixelSizeCombo,
)
from ciliascope_napari.surfaces.load.widgets.unassigned_channel_row import UnassignedChannelRow

# The largest number the pixel-size field lets through to the range check:
# one metre per pixel. It is not a limit on pixel sizes (the accepted range
# is); it only has to exceed anything a person would type, so that the
# typed value is refused in words and not replaced by the field's maximum.
_PIXEL_SIZE_FIELD_NO_CLAMP_UM = 1.0e6

class SampleLoaderSection(
    SampleLoaderMetadataMixin,
    SampleLoaderIdentityMixin,
    SampleLoaderPixelSizeMixin,
    SampleLoaderChannelsMixin,
    SampleLoaderConventionMixin,
    SampleLoaderNavigatorMixin,
    QWidget,
):
    """Pick one or two files and turn them into an Image layer.

    Owns the canonical sample-identity, annotator, and pixel-size
    controls. ExportSection reads these values through a back-reference
    so Save for training does not duplicate the editor surface.
    """

    sample_loaded = Signal(tuple, object)  # (source_paths, PixelSizeCalibration)
    package_loaded = Signal(object)  # SamplePackage
    sample_failed = Signal(str)
    # The person asked to start a new run, or to open one the workspace
    # holds. The dock asks which folder and name, or which run, because the
    # runs are the workspace's; it then loads the folder here.
    new_run_requested = Signal()
    load_prior_run_requested = Signal()
    pixel_size_suggestion_applied = Signal(float)
    # The pixel-size decisions a person made for the folder's images (a
    # value kept by hand, one source chosen where sources disagree)
    # changed. The dock plans the open folder again on it, because a folder
    # run takes each image at its decision.
    pixel_size_decisions_changed = Signal()
    # A pixel size recorded for the open image was not put in use because it
    # lies outside the accepted range, so the image has none. The field was
    # not edited, so nothing that listens to the field has heard; the dock
    # refreshes the actions that wait on a pixel size.
    stored_pixel_size_refused = Signal()
    # The sentence saying that disconnected pieces of a stored label were
    # given labels of their own, each time it is shown, extended or taken
    # down (then empty). The Masks tab shows the same sentence.
    mask_component_split_notice_changed = Signal(str)
    # The labels a load just split, by target, once the masks are on the
    # canvas: {"cilium": (SplitRecord, ...), "nucleus": (...)}.
    load_time_splits_applied = Signal(object)
    channel_marker_assignments_changed = Signal()  # emitted when user edits a channel role
    # A marker was added to the person's own markers from a channel's marker
    # list; every other marker list reads them again.
    user_markers_changed = Signal()
    packed_channel_binding_persisted = Signal()  # complete cohort map reached durable prefs
    # The open image's SpecOverrides after Role = Cilium named (or stopped
    # naming) the channel the cilium model reads; the dock refreshes every
    # surface that reads that channel.
    spec_overrides_changed = Signal(object)
    channel_color_changed = Signal(str)  # emitted (with role id) on swatch / revert
    fov_switch_requested = Signal(int)  # target FOV index
    set_annotator_in_settings_requested = Signal()
    # Source-context rows shown on Load. Annotator is still listed here
    # so the same source-presentation helpers can update its hidden
    # mirror field, but the actual editor lives in Settings.
    _TOP_IDENTITY_FORM_ROWS: tuple[tuple[str, str, str], ...] = (
        ("sample_row_label", "Name", "sample_id_edit"),
        ("annotator_row_label", "Annotator", "annotator_edit"),
        ("experiment_row_label", "Experiment", "experiment_id_edit"),
        ("slide_row_label", "Slide", "slide_id_edit"),
    )
    _OPTIONAL_METADATA_FORM_ROWS: tuple[tuple[str, str, str], ...] = (
        ("microscope_row_label", "Microscope", "microscope_edit"),
        ("objective_row_label", "Objective", "objective_edit"),
        ("protocol_row_label", "Protocol", "protocol_edit"),
        ("cell_line_row_label", "Cell line", "cell_line_edit"),
        ("acquisition_date_row_label", "Acquired", "acquisition_date_edit"),
        ("cohort_condition_row_label", "Condition", "cohort_condition_edit"),
        ("cohort_replicate_row_label", "Replicate", "cohort_replicate_edit"),
        ("cohort_position_row_label", "Image no.", "cohort_position_edit"),
        ("glucose_mM_row_label", "Glucose (mM)", "glucose_mM_edit"),
        ("insulin_nM_row_label", "Insulin (nM)", "insulin_nM_edit"),
    )
    _IDENTITY_FORM_ROWS: tuple[tuple[str, str, str], ...] = (
        _TOP_IDENTITY_FORM_ROWS + _OPTIONAL_METADATA_FORM_ROWS
    )

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        theme_broker,
        preference_signals: SessionSignals | None = None,
        load_preferences: Callable[[], UserPreferences],
        update_preferences: Callable[..., UserPreferences],
        mutate_preferences: Callable[
            [Callable[[UserPreferences], UserPreferences]], UserPreferences
        ],
        view_state: SampleLoaderViewState | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self._view_state = (
            view_state if view_state is not None else default_sample_loader_view_state()
        )
        self.viewer_layer_controller: ViewerLayerController | None = None
        self._sample_load_application_controller = SampleLoadApplicationController(
            viewer=self.viewer,
            viewer_layer_controller=lambda: self.viewer_layer_controller,
        )
        self._theme_broker = theme_broker
        self._preference_signals = preference_signals
        self._load_preferences = load_preferences
        self._update_preferences = update_preferences
        self._mutate_preferences = mutate_preferences
        self._theme_broker.theme_changed.connect(
            lambda _theme: self._reapply_channel_role_label_styles()
        )
        # Full-precision pixel size. The spinbox shows five decimals; export
        # reads this float so a metadata value is recorded exactly.
        self._pixel_size_exact_um: float | None = None
        self._pixel_size_from_metadata = False
        self.pixel_size_um_source: PixelSizeSource | None = None
        self._init_pixel_size_state()
        self._setting_identity_fields = False
        # The annotator's metadata source ("" while unset) and where the
        # current name came from; see ``AnnotatorOrigin``.
        self._annotator_identity_source = ""
        self._annotator_origin: AnnotatorOrigin = "preference"
        # The AnnotationManifest found by the latest load, if any, read
        # once for the annotator prompt and the unassigned-channel rows.
        self._pending_annotation_manifest = None
        # One row per channel whose marker is not yet established; the
        # export gate refuses while any stays unresolved.
        self._unassigned_channel_rows: list[UnassignedChannelRow] = []
        self._folder_survey: FolderSurvey | None = None
        self._fov_index: int = 0
        # Which nesting folder level (index into the field's path below the
        # loaded root) names each field's group on a recursive tree load;
        # ``None`` means no folder level is chosen as the group tag.
        self._group_tag_level: int | None = None
        self._fov_switch_has_external_handler: bool = False
        self._sample_change_guard: Callable[[str, Callable[[], None]], object] = (
            lambda _reason, _continuation: "proceed"
        )
        self._sample_retirement_started: Callable[[], None] = lambda: None
        self._sample_retirement_finished: Callable[[], None] = lambda: None
        self._after_marker_colormaps_applied: Callable[[], None] = lambda: None
        self._sample_loader_controller = SampleLoaderController(
            ports=SampleLoaderControllerPorts(
                sample_change_guard=(
                    lambda reason, continuation: self._guard_image_open(
                        reason,
                        continuation,
                    )
                ),
                clear_convention_detection=(lambda: self.convention_detect_label.setText("")),
                hide_fov_navigator=lambda: self._hide_fov_navigator(),
                sample_load_viewer=self._sample_load_viewer,
                current_marker_colormaps=self._current_marker_colormaps,
                current_marker_gamma=self._current_marker_gamma,
                current_marker_contrast_percentiles=(
                    lambda: self._current_marker_contrast_percentile_overrides()
                ),
                active_convention=self._active_convention,
                active_conventions=lambda: tuple(self._active_conventions_list()),
                resolve_folder_convention=(self._resolve_folder_convention),
                show_convention_in_force=(
                    lambda convention: self._show_convention_in_force(convention)
                ),
                reapply_annotation_manifest_roles=(
                    self._reapply_annotation_manifest_roles_if_present
                ),
                retire_previous_sample=(lambda **kwargs: self._retire_previous_sample(**kwargs)),
                apply_loaded_sample=lambda loaded: self._apply_loaded_sample(loaded),
                apply_package_payload=(lambda payload: self._apply_package_payload(payload)),
                fail=lambda message: self._fail(message),
                folder_survey=lambda: self._folder_survey,
                set_folder_survey=lambda survey: setattr(self, "_folder_survey", survey),
                set_fov_index=lambda index: setattr(self, "_fov_index", index),
                show_fov_navigator=lambda survey: self._show_fov_navigator(survey),
                update_fov_navigation_state=(lambda: self._update_nav_button_states()),
                discard_loaded_sample=(lambda loaded: self._discard_loaded_sample(loaded)),
                packed_binding_for_signature=(
                    lambda signature: self._load_preferences().packed_channel_binding_for_signature(
                        signature
                    )
                ),
                packed_cilium_model_plane_for_signature=(
                    lambda signature: self._load_preferences().packed_cilium_model_plane_for_signature(
                        signature
                    )
                ),
            ),
        )
        self._build_ui()
        self._connect_preference_signals()
        self.fov_switch_requested.connect(self._on_fov_switch_requested)
        self.sample_loaded.connect(lambda *_args: self.show_opened_groups())
        self.package_loaded.connect(lambda *_args: self.show_opened_groups())

    def _connect_preference_signals(self) -> None:
        if self._preference_signals is None:
            return
        self._preference_signals.annotator_identity_changed.connect(
            self._on_annotator_identity_preference_changed
        )
        self._preference_signals.channel_marker_defaults_changed.connect(
            self._on_channel_marker_default_preference_changed
        )
        self._preference_signals.channel_conventions_changed.connect(
            self._on_channel_convention_preferences_changed
        )
        self._preference_signals.builtin_conventions_disabled_changed.connect(
            self._on_channel_convention_preferences_changed
        )
        self._preference_signals.convention_active_changed.connect(
            self._on_channel_convention_preferences_changed
        )
        self._preference_signals.cilium_profile_id_changed.connect(
            self._on_cilium_profile_preference_changed
        )

    def _on_cilium_profile_preference_changed(self, _old: object, _new: object) -> None:
        # The remembered cilium model decides which stains it can find
        # cilia in, so the channel rows' role labels are read again.
        self._refresh_role_source_labels()

    def set_sample_change_guard(
        self,
        guard: Callable[[str, Callable[[], None]], object],
    ) -> None:
        """Set the widget-level guard for destructive sample changes."""
        self._sample_change_guard = guard

    def set_sample_retirement_callbacks(
        self,
        started: Callable[[], None],
        finished: Callable[[], None],
    ) -> None:
        """Set callbacks bracketing intentional programmatic layer retirement."""
        self._sample_retirement_started = started
        self._sample_retirement_finished = finished

    def set_marker_colormaps_applied_callback(
        self,
        callback: Callable[[], None] | None,
    ) -> None:
        self._after_marker_colormaps_applied = callback if callback is not None else (lambda: None)

    def _can_replace_current_sample(
        self,
        reason: str = "replace the current sample",
    ) -> bool:
        return self._sample_change_guard(reason, lambda: None) == "proceed"

    def _build_ui(self) -> None:
        self.source_group = SectionGroup("Source", "", parent=self)
        source_layout = self.source_group.layout()
        source_layout.setSpacing(tokens.field_gap_px)

        initial_prefs = self._load_preferences()
        load_actions = self._view_state.load_actions

        # Run actions: a run is one named folder of images. New run asks for
        # the folder and the name; Load prior run opens one the workspace
        # holds. The dock answers both, since it knows the workspace.
        self.new_run_button = set_button_role(
            QPushButton(load_actions.new_run.text, self), "primary"
        )
        self.new_run_button.setToolTip(load_actions.new_run.tooltip)
        self.new_run_button.clicked.connect(self.new_run_requested.emit)
        self.load_prior_run_button = set_button_role(
            QPushButton(load_actions.load_prior_run.text, self), "secondary"
        )
        self.load_prior_run_button.setToolTip(load_actions.load_prior_run.tooltip)
        self.load_prior_run_button.clicked.connect(self.load_prior_run_requested.emit)
        self.other_sources_button = set_button_role(
            QPushButton(load_actions.other_sources.text, self), "secondary"
        )
        self.other_sources_button.setToolTip(load_actions.other_sources.tooltip)
        self.other_sources_menu = QMenu(self.other_sources_button)
        self.open_files_action = self.other_sources_menu.addAction(load_actions.load_files.text)
        self.open_files_action.setToolTip(load_actions.load_files.tooltip)
        self.open_files_action.triggered.connect(self._browse)
        self.open_package_action = self.other_sources_menu.addAction(
            load_actions.reopen_package.text
        )
        self.open_package_action.setToolTip(load_actions.reopen_package.tooltip)
        self.open_package_action.triggered.connect(self._browse_package)
        self.other_sources_button.setMenu(self.other_sources_menu)
        for button in self._open_buttons():
            allow_narrow_width(button)

        # Asked for before any image opens, until the person has chosen the
        # workspace folder; the dock shows it and carries out the answer.
        self.workspace_choice_panel = WorkspaceChoicePanel(self)
        self.workspace_choice_panel.setVisible(False)
        self._workspace_choice_offered: Path | None = None

        # Convention picker row: only conventions not disabled by the annotator.
        self._all_conventions = active_channel_conventions(initial_prefs)
        self.convention_combo = ElidingComboBox(self)
        self.convention_combo.addItem("Detect from filenames", None)
        for conv in self._all_conventions:
            self.convention_combo.addItem(convention_label(conv), conv.name)
        self.convention_combo.setMinimumWidth(60)
        self.convention_combo.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )
        # Select the active convention from preferences
        if initial_prefs.active_convention_name:
            idx = self.convention_combo.findData(initial_prefs.active_convention_name)
            if idx >= 0:
                self.convention_combo.setCurrentIndex(idx)
        self.convention_combo.currentIndexChanged.connect(self._on_convention_changed)
        self.edit_conventions_button = set_button_role(
            QPushButton("Edit file naming…", self), "secondary"
        )
        self.edit_conventions_button.setToolTip(
            "Say which part of a file name marks each channel."
        )
        self.edit_conventions_button.clicked.connect(self._edit_conventions)
        self.edit_conventions_button.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )
        self.correct_channel_identities_button = set_button_role(
            QPushButton("Correct channel identities…", self), "secondary"
        )
        self.correct_channel_identities_button.clicked.connect(
            self.open_channel_marker_override_dialog
        )
        self.correct_channel_identities_button.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )
        self.correct_channel_identities_button.setEnabled(False)
        self.correct_channel_identities_button.setToolTip(
            "Load a sample to correct channel identities."
        )
        convention_row = QWidget(self)
        convention_row_layout = QVBoxLayout(convention_row)
        convention_row_layout.setContentsMargins(0, 0, 0, 0)
        convention_row_layout.setSpacing(tokens.dense_row_gap_px)
        convention_field_label = QLabel("File naming", convention_row)
        allow_narrow_width(convention_field_label)
        convention_controls = QVBoxLayout()
        convention_controls.setContentsMargins(0, 0, 0, 0)
        convention_controls.setSpacing(tokens.control_gap_px)
        convention_controls.addWidget(self.convention_combo)
        convention_controls.addWidget(self.edit_conventions_button)
        convention_controls.addWidget(self.correct_channel_identities_button)
        self.convention_detect_label = QLabel("", self)
        set_status_tier(self.convention_detect_label, "success")
        self.convention_detect_label.setProperty("ciliascope_text_role", "helper")
        self.convention_detect_label.setWordWrap(True)
        allow_narrow_width(self.convention_detect_label)
        convention_row_layout.addWidget(convention_field_label)
        convention_row_layout.addLayout(convention_controls)
        convention_row_layout.addWidget(self.convention_detect_label)
        allow_narrow_width(convention_row)

        self.error_label = QLabel("", self)
        set_status_tier(self.error_label, "warning")
        self.error_label.setWordWrap(True)
        allow_narrow_width(self.error_label)

        # Persistent banner shown after a load whose stored masks held an
        # object label in disconnected pieces, each of which was given a
        # label of its own. The text names the labels that kept their
        # largest piece and the new ones; the Acknowledge button dismisses
        # the banner without altering state. See instance_edit.normalize.
        self._mask_component_split_sentence = ""
        self._mask_component_split_saved = False
        self._mask_component_split_cleared_links: frozenset[int] = frozenset()
        self._mask_component_split_cleared_basal: frozenset[int] = frozenset()
        self._mask_component_split_relinked: dict[int, int] = {}
        self._mask_component_split_equally_near: frozenset[int] = frozenset()
        # The button sits under the sentence: beside it, in a dock at its
        # narrowest, the sentence takes the whole width and the button is
        # pushed out of view. The strip is the quiet one: by the time it
        # reads as complete the masks are stored with the new labels, so
        # it informs and does not refuse anything.
        self.mask_component_split_banner = InlineBanner("", parent=self, tier="neutral")
        self.mask_component_split_banner_label = self.mask_component_split_banner.message_label
        self.mask_component_split_banner_acknowledge_button = set_button_role(
            QPushButton("Acknowledge", self.mask_component_split_banner), "secondary"
        )
        self.mask_component_split_banner_acknowledge_button.clicked.connect(
            self._dismiss_mask_component_split_banner
        )
        self.mask_component_split_banner.add_widget(
            self.mask_component_split_banner_acknowledge_button,
        )
        self.mask_component_split_banner.setVisible(False)

        # Source-context editors live in Load images because sample and
        # slide usually come from the filename/folder being loaded. The
        # annotator editor is still owned by Settings; this hidden local
        # field mirrors the preference so export code keeps one access
        # path while Load avoids a redundant annotator control.
        self.identity_form = QFormLayout()
        self.identity_form.setContentsMargins(0, tokens.field_gap_px, 0, 0)
        self.identity_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.identity_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.sample_id_row = LabeledLineEditRow(
            "Name",
            "The image's name in saved and exported files.",
            parent=self,
        )
        self.sample_id_edit = self.sample_id_row.line_edit
        self.annotator_row = LabeledLineEditRow(
            "Annotator",
            "Enter your name in Settings so every export records who made the work.",
            readonly=True,
            parent=self,
        )
        self.annotator_edit = self.annotator_row.line_edit
        self.annotator_edit.setPlaceholderText("(not set)")
        self.annotator_edit.setToolTip(
            "Enter your name in Settings so every export records who made the work."
        )
        if initial_prefs.annotator_identity:
            self.annotator_edit.setText(initial_prefs.annotator_identity)
            self._annotator_identity_source = "user_supplied"
        # Container hosting one UnassignedChannelRow per channel on
        # disk whose role assignment is not authoritatively
        # established (the row widget is built lazily by
        # ``_populate_unassigned_channel_rows``). Hidden when no
        # unassigned rows are present so the loader form does not
        # carry empty padding on samples whose annotation YAML
        # enumerates every on-disk channel.
        self.unassigned_channels_container = QWidget(self)
        self._unassigned_channels_layout = QVBoxLayout(self.unassigned_channels_container)
        self._unassigned_channels_layout.setContentsMargins(0, 0, 0, 0)
        self.unassigned_channels_container.setVisible(False)
        self.experiment_row = LabeledLineEditRow(
            "Experiment",
            (
                "Container or project identity above the slide. Auto-derived "
                "from a Leica project file (.xlef) when present; otherwise from "
                "the parent directory name. Blank when neither is available."
            ),
            parent=self,
        )
        self.experiment_id_edit = self.experiment_row.line_edit
        self.experiment_id_edit.setPlaceholderText("(optional)")
        # The experiment identifier remains as a persistence mirror.  The
        # visible Metadata disclosure presents the human-readable experiment
        # label, so this unlaid legacy row must stay explicitly hidden.
        self.experiment_row.hide()
        self.slide_id_row = LabeledLineEditRow(
            "Slide",
            "Slide this image came from. Optional.",
            parent=self,
        )
        self.slide_id_edit = self.slide_id_row.line_edit
        self.slide_id_edit.setPlaceholderText("(optional)")
        # Shown while the annotator identity is unset, either because the
        # person has never recorded one in Settings or because a re-ingested
        # ``annotation.yaml`` carried ``annotator: null``; hidden as soon as
        # the field carries a name. Why it is there is its tooltip.
        self.set_annotator_in_settings_button = set_button_role(
            QPushButton("Set in Settings", self), "secondary"
        )
        self.set_annotator_in_settings_button.setToolTip(
            "No annotator name recorded yet. Enter your name in Settings "
            "before you finalize."
        )
        self.set_annotator_in_settings_button.clicked.connect(
            self.set_annotator_in_settings_requested.emit
        )
        allow_narrow_width(self.set_annotator_in_settings_button)
        # The Annotator field in Load images is read-only (the
        # editor lives in Settings), so the row itself stays hidden.
        # The Settings button is placed in the identity layout and its
        # visibility is driven by ``_refresh_annotator_required_affordance``
        # so it reflects whether the field actually carries a value.
        self.annotator_row.hide()
        for field in (
            self.sample_id_edit,
            self.annotator_edit,
            self.experiment_id_edit,
            self.slide_id_edit,
        ):
            allow_narrow_width(field)
        self.sample_id_edit.textChanged.connect(self._on_sample_id_edited)
        self.experiment_id_edit.textChanged.connect(self._on_experiment_id_edited)
        self.slide_id_edit.textChanged.connect(self._on_slide_id_edited)
        self.annotator_edit.textChanged.connect(self._on_annotator_edited)
        self.annotator_edit.editingFinished.connect(self.persist_annotator_preference)

        # Source attribution for the sample and slide ids rides on the
        # form-row label rather than a separate widget: the label reads
        # "Name" for a value taken from the file name and gains a suffix
        # only when the person entered it ("Name (entered)"),
        # with a verbose tooltip on the QLineEdit naming the source in full
        # prose. The _sample_id_source_string /
        # _slide_id_source_string instance variables hold the canonical
        # source string so a caller inspecting provenance never has to read
        # it back off a widget label.
        self._init_identity_row_labels()
        self._sample_id_source_string: str = ""
        self._slide_id_source_string: str = ""
        # True while the slide id is one the annotator typed in this folder,
        # which carries over to the next image of the folder.
        self._slide_id_entered = False
        self._experiment_id_source_string: str = ""
        self._sample_id_source_recipe_id: str | None = None
        self._slide_id_source_recipe_id: str | None = None
        self._experiment_id_source_recipe_id: str | None = None
        self._annotator_source_recipe_id: str | None = None
        self._microscope_source_string: str = ""
        self._microscope_source_recipe_id: str | None = None
        self._objective_source_string: str = ""
        self._objective_source_recipe_id: str | None = None
        self._protocol_source_string: str = ""
        self._protocol_source_recipe_id: str | None = None
        self._cell_line_source_string: str = ""
        self._cell_line_source_recipe_id: str | None = None
        self._acquisition_date_source_string: str = ""
        self._acquisition_date_source_recipe_id: str | None = None
        # Cohort-metadata fields sourced from folder-name parsing, sidecar,
        # or annotator entry. Each field carries an independent source string
        # so the export path can populate SamplePackage with complete provenance.
        self._cohort_condition_source_string: str = ""
        self._cohort_condition_source_recipe_id: str | None = None
        self._cohort_replicate_source_string: str = ""
        self._cohort_replicate_source_recipe_id: str | None = None
        self._cohort_position_source_string: str = ""
        self._cohort_position_source_recipe_id: str | None = None
        self._glucose_mM_source_string: str = ""
        self._glucose_mM_source_recipe_id: str | None = None
        self._insulin_nM_source_string: str = ""
        self._insulin_nM_source_recipe_id: str | None = None

        self.pixel_size_um_spin = PixelSizeSpinBox(
            decimals=7,
            # The field does not clamp: Qt would turn a typed value above
            # its maximum into the maximum without a word. The accepted
            # range is applied where the typed value is taken, which
            # refuses a value outside it and says so.
            min_um=PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX[0],
            max_um=_PIXEL_SIZE_FIELD_NO_CLAMP_UM,
            parent=self,
        )
        center_spinbox(self.pixel_size_um_spin)
        # The minimum, 0.0, displays as "Missing" and means no calibration.
        self.pixel_size_um_spin.setMinimum(0.0)
        self.pixel_size_um_spin.setSuffix(" µm/px")
        self.pixel_size_um_spin.setValue(0.0)
        show_minimum_as_placeholder(self.pixel_size_um_spin, "Missing")
        self.pixel_size_um_spin.setKeyboardTracking(False)
        self.pixel_size_um_spin.valueChanged.connect(self._on_pixel_size_edited)
        self.pixel_size_um_spin.editingFinished.connect(self._on_pixel_size_editing_finished)
        self.pixel_size_row_label = QLabel("Pixel size", self)
        # Under the folder's pixel size, a short muted tag saying where it
        # comes from and for how many images ("from ImageJ · 6 images",
        # "entered · 6 images"), or how many pixel sizes the folder's images
        # are measured at when there are several ("2 sizes in folder"), its
        # tooltip then listing them with their image counts. It has a line
        # of its own, at the right, under the field. Hidden when there is
        # nothing to say.
        self.folder_pixel_sizes_tag = QLabel("", self)
        self.folder_pixel_sizes_tag.setProperty("ciliascope_text_role", "helper")
        self.folder_pixel_sizes_tag.setWordWrap(False)
        self.folder_pixel_sizes_tag.setAlignment(Qt.AlignRight | Qt.AlignTop)
        allow_narrow_width(self.folder_pixel_sizes_tag)
        set_status_tier(self.folder_pixel_sizes_tag, "idle")
        self.folder_pixel_sizes_tag.setVisible(False)
        self._pixel_size_source_details_text = ""
        self.detected_pixel_size_caption = QLabel("", self)
        self.detected_pixel_size_caption.setProperty("ciliascope_text_role", "helper")
        self.detected_pixel_size_caption.setWordWrap(True)
        self.detected_pixel_size_caption.setVisible(False)
        allow_narrow_width(self.detected_pixel_size_caption)
        self.use_detected_pixel_size_button = set_button_role(
            QPushButton("Use detected", self), "secondary"
        )
        self.use_detected_pixel_size_button.setToolTip(
            "Restore the detected pixel size from loaded metadata."
        )
        self.use_detected_pixel_size_button.clicked.connect(self._use_detected_pixel_size)
        self.use_detected_pixel_size_button.setVisible(False)
        allow_narrow_width(self.use_detected_pixel_size_button)

        self.microscope_edit = QLineEdit(self)
        self.microscope_edit.setPlaceholderText("e.g. Leica SP8")
        allow_narrow_width(self.microscope_edit)
        self.microscope_edit.textChanged.connect(self._on_microscope_edited)
        self.microscope_edit.editingFinished.connect(self._on_microscope_edited)
        self.microscope_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "microscope", self.microscope_edit.text().strip()
            )
        )
        self.objective_edit = QLineEdit(self)
        self.objective_edit.setPlaceholderText("e.g. 63x/1.4 Oil")
        allow_narrow_width(self.objective_edit)
        self.objective_edit.textChanged.connect(self._on_objective_edited)
        self.objective_edit.editingFinished.connect(self._on_objective_edited)
        self.objective_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "objective", self.objective_edit.text().strip()
            )
        )
        self.protocol_edit = QLineEdit(self)
        self.protocol_edit.setPlaceholderText("e.g. IF anti-ARL13B")
        allow_narrow_width(self.protocol_edit)
        self.protocol_edit.textChanged.connect(self._on_protocol_edited)
        self.protocol_edit.editingFinished.connect(self._on_protocol_edited)
        self.protocol_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "protocol", self.protocol_edit.text().strip()
            )
        )
        self.cell_line_edit = QLineEdit(self)
        self.cell_line_edit.setPlaceholderText("e.g. RPE1")
        allow_narrow_width(self.cell_line_edit)
        self.cell_line_edit.textChanged.connect(self._on_cell_line_edited)
        self.cell_line_edit.editingFinished.connect(self._on_cell_line_edited)
        self.cell_line_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "cell_line", self.cell_line_edit.text().strip()
            )
        )
        self.acquisition_date_edit = QLineEdit(self)
        self.acquisition_date_edit.setPlaceholderText("YYYY-MM-DD")
        allow_narrow_width(self.acquisition_date_edit)
        self.acquisition_date_edit.textChanged.connect(self._on_acquisition_date_edited)
        self.acquisition_date_edit.editingFinished.connect(self._on_acquisition_date_edited)
        self.acquisition_date_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "acquisition_date", self.acquisition_date_edit.text().strip()
            )
        )
        # Cohort-metadata fields. These are blank on a fresh load and are
        # populated by folder-name parsing, sidecar reading, or annotator entry.
        self.cohort_condition_edit = QLineEdit(self)
        self.cohort_condition_edit.setPlaceholderText("e.g. control")
        allow_narrow_width(self.cohort_condition_edit)
        self.cohort_condition_edit.editingFinished.connect(self._on_cohort_condition_edited)
        self.cohort_replicate_edit = QLineEdit(self)
        self.cohort_replicate_edit.setPlaceholderText("e.g. 1")
        allow_narrow_width(self.cohort_replicate_edit)
        self.cohort_replicate_edit.editingFinished.connect(self._on_cohort_replicate_edited)
        self.cohort_position_edit = QLineEdit(self)
        self.cohort_position_edit.setPlaceholderText("e.g. 010")
        allow_narrow_width(self.cohort_position_edit)
        self.cohort_position_edit.editingFinished.connect(self._on_cohort_position_edited)
        self.glucose_mM_edit = QLineEdit(self)
        self.glucose_mM_edit.setPlaceholderText("e.g. 12.5")
        allow_narrow_width(self.glucose_mM_edit)
        self.glucose_mM_edit.textChanged.connect(self._on_glucose_mM_edited)
        self.glucose_mM_edit.editingFinished.connect(self._on_glucose_mM_edited)
        self.glucose_mM_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "glucose_mM", self.glucose_mM_edit.text().strip()
            )
        )
        self.insulin_nM_edit = QLineEdit(self)
        self.insulin_nM_edit.setPlaceholderText("e.g. 0")
        allow_narrow_width(self.insulin_nM_edit)
        self.insulin_nM_edit.textChanged.connect(self._on_insulin_nM_edited)
        self.insulin_nM_edit.editingFinished.connect(self._on_insulin_nM_edited)
        self.insulin_nM_edit.editingFinished.connect(
            lambda: self._persist_experiment_acquisition(
                "insulin_nM", self.insulin_nM_edit.text().strip()
            )
        )

        self._add_identity_form_rows()

        if self._annotator_origin == "preference" and self._annotator_identity_source:
            self._refresh_annotator_source()

        self.pixel_size_warning_badge = InlineBanner(
            "Pixel size required: enter it, or choose a typical value below.",
            parent=self,
        )
        self.pixel_size_warning_badge.setVisible(False)

        # Container that hosts a :class:`CrossSourceDriftWarningRow`
        # when the calibration probe chain returns ``verdict="warning"``
        # (one or more pairs of pixel-size sources disagree beyond
        # their parsed-precision tolerance but a higher-precision
        # winner exists). The row is rebuilt every load so a previous
        # warning does not persist into a load that resolved with
        # ``verdict="agreement"``. Hidden when no warning fires so the
        # form does not carry empty padding on agreement loads.
        self.pixel_size_drift_warning_container = QWidget(self)
        self._pixel_size_drift_warning_layout = QVBoxLayout(self.pixel_size_drift_warning_container)
        self._pixel_size_drift_warning_layout.setContentsMargins(0, 0, 0, 0)
        self.pixel_size_drift_warning_container.setVisible(False)
        self._pixel_size_drift_warning_row: CrossSourceDriftWarningRow | None = None
        allow_narrow_width(self.pixel_size_drift_warning_container)

        # The catalog's typical pixel sizes are not derived from the open
        # image, so the list starts with no value chosen and the action
        # that records one stays disabled until a person picks a row.
        self.suggested_pixel_size_label = QLabel(TYPICAL_PIXEL_SIZES_LABEL, self)
        self.suggested_pixel_size_label.setVisible(False)
        self.suggested_pixel_size_label.setWordWrap(True)
        allow_narrow_width(self.suggested_pixel_size_label)
        self.pixel_size_suggestions_combo = TypicalPixelSizeCombo(self)
        self.pixel_size_suggestions_combo.setVisible(False)
        allow_narrow_width(self.pixel_size_suggestions_combo)
        self.use_pixel_size_suggestion_button = set_button_role(
            QPushButton(USE_TYPICAL_PIXEL_SIZE_TEXT, self), "primary"
        )
        self.use_pixel_size_suggestion_button.clicked.connect(self._apply_selected_suggestion)
        self.use_pixel_size_suggestion_button.setVisible(False)
        allow_narrow_width(self.use_pixel_size_suggestion_button)
        self.pixel_size_suggestions_combo.currentIndexChanged.connect(
            self._on_typical_pixel_size_choice_changed
        )
        self._refresh_typical_pixel_size_action()

        # One pixel size for every image of the open folder: its own field,
        # apart from the open image's, so a value for the folder is never
        # mistaken for one entered for this image.
        self.folder_pixel_size_caption = QLabel("Pixel size for the folder", self)
        self.folder_pixel_size_caption.setWordWrap(True)
        allow_narrow_width(self.folder_pixel_size_caption)
        # Says why the folder's value could not be recorded, after the
        # attempt; empty and hidden otherwise.
        self.folder_pixel_size_failure_label = QLabel("", self)
        set_status_tier(self.folder_pixel_size_failure_label, "warning")
        self.folder_pixel_size_failure_label.setWordWrap(True)
        allow_narrow_width(self.folder_pixel_size_failure_label)
        self.folder_pixel_size_failure_label.setVisible(False)
        self.folder_pixel_size_spin = PixelSizeSpinBox(
            decimals=7,
            min_um=PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX[0],
            max_um=_PIXEL_SIZE_FIELD_NO_CLAMP_UM,
            parent=self,
        )
        center_spinbox(self.folder_pixel_size_spin)
        self.folder_pixel_size_spin.setMinimum(0.0)
        self.folder_pixel_size_spin.setSuffix(" µm/px")
        self.folder_pixel_size_spin.setValue(0.0)
        show_minimum_as_placeholder(self.folder_pixel_size_spin, "Missing")
        self.folder_pixel_size_spin.setAccessibleName("Pixel size for the folder")
        # Each value the field takes reads every image's pixel size; it
        # takes one when the typing is finished, not at each keystroke.
        self.folder_pixel_size_spin.setKeyboardTracking(False)
        allow_narrow_width(self.folder_pixel_size_spin)
        self.apply_folder_pixel_size_button = set_button_role(
            QPushButton("Use for the folder", self), "secondary"
        )
        allow_narrow_width(self.apply_folder_pixel_size_button)
        # A one-word action keeps the width its label needs beside the
        # one that gives up width in a narrow dock.
        self.clear_folder_pixel_size_button = set_button_role(
            QPushButton("Clear", self), "secondary"
        )
        self.clear_folder_pixel_size_button.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed
        )
        # The sources chosen, in order, for the folder's images where their
        # pixel-size sources disagree, with how many they settle, and the
        # action that removes the whole choice; shown only while one is chosen.
        self.folder_chosen_sources_label = QLabel("", self)
        self.folder_chosen_sources_label.setProperty("ciliascope_text_role", "helper")
        self.folder_chosen_sources_label.setWordWrap(True)
        allow_narrow_width(self.folder_chosen_sources_label)
        set_status_tier(self.folder_chosen_sources_label, "idle")
        self.clear_folder_chosen_sources_button = set_button_role(
            QPushButton("Clear choice", self), "secondary"
        )
        self.clear_folder_chosen_sources_button.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed
        )
        self.folder_chosen_sources_row = QWidget(self)
        folder_chosen_sources_layout = QHBoxLayout(self.folder_chosen_sources_row)
        folder_chosen_sources_layout.setContentsMargins(0, 0, 0, 0)
        folder_chosen_sources_layout.setSpacing(tokens.field_gap_px)
        folder_chosen_sources_layout.addWidget(self.folder_chosen_sources_label, 1)
        folder_chosen_sources_layout.addWidget(self.clear_folder_chosen_sources_button, 0)
        allow_narrow_width(self.folder_chosen_sources_row)
        self.folder_chosen_sources_row.setVisible(False)
        self.folder_pixel_size_block = QWidget(self)
        folder_pixel_size_layout = QVBoxLayout(self.folder_pixel_size_block)
        folder_pixel_size_layout.setContentsMargins(0, tokens.section_stack_gap_px, 0, 0)
        folder_pixel_size_layout.setSpacing(tokens.control_gap_px)
        folder_pixel_size_layout.addWidget(self.folder_pixel_size_caption)
        folder_pixel_size_layout.addWidget(self.folder_pixel_size_spin)
        folder_pixel_size_layout.addWidget(self.folder_pixel_sizes_tag)
        folder_pixel_size_actions = QHBoxLayout()
        folder_pixel_size_actions.setContentsMargins(0, 0, 0, 0)
        folder_pixel_size_actions.setSpacing(tokens.field_gap_px)
        folder_pixel_size_actions.addWidget(self.apply_folder_pixel_size_button, 1)
        folder_pixel_size_actions.addWidget(self.clear_folder_pixel_size_button, 0)
        folder_pixel_size_layout.addLayout(folder_pixel_size_actions)
        folder_pixel_size_layout.addWidget(self.folder_chosen_sources_row)
        folder_pixel_size_layout.addWidget(self.folder_pixel_size_failure_label)
        allow_narrow_width(self.folder_pixel_size_block)
        self.folder_pixel_size_block.setVisible(False)
        self.folder_pixel_size_spin.valueChanged.connect(
            lambda _value: self.refresh_folder_pixel_size_controls()
        )
        # The same number typed to more places is held to them, though the
        # field's value does not change.
        self.folder_pixel_size_spin.editingFinished.connect(
            lambda: self.refresh_folder_pixel_size_controls()
        )
        self.apply_folder_pixel_size_button.clicked.connect(self._apply_folder_pixel_size)
        self.clear_folder_pixel_size_button.clicked.connect(self._clear_folder_pixel_size)
        self.clear_folder_chosen_sources_button.clicked.connect(
            self._clear_folder_chosen_sources
        )

        self.channel_group = DisclosureGroup(
            "Channels",
            "",
            checked=True,
            parent=self,
        )
        self.channel_group_layout = self.channel_group.content_layout
        # The inner-section style drops the border and the top padding
        # only needs to clear the caption-style title. Role-row spacing
        # is added explicitly between rows in populate_channel_markers so
        # the dropdown and its source label stay flush as one unit while
        # leaving daylight at the role-row boundary.
        self.channel_group_layout.setContentsMargins(
            0, tokens.related_group_gap_px, 0, tokens.control_gap_px
        )
        self.channel_group_layout.setSpacing(tokens.related_group_gap_px)

        # Roles must be unique across channels. Keep marker overrides by
        # channel so a role change preserves the explicitly chosen stain.
        self.channel_file_rows: dict[int, ChannelFileRow] = {}
        self._channel_marker_overrides: dict[int, str] = {}
        self._role_selection: dict[str, int | None] = {}
        self._role_sources: dict[str, str] = {}
        # Channels whose inferred measurement-marker identity was reset to
        # unset at load (the contested "third channel" case). Keyed by
        # path so it survives channel reindexing; persists across rebuilds
        # of the same sample so a once-reset channel is not re-treated as a
        # genuinely-unidentified channel after its marker is cleared. The
        # unassigned-channel container and the export gate read it to keep
        # these channels soft rather than hard-blocking.
        self._contested_channel_paths: set[Path] = set()
        # The name each opened image's own metadata gives its channels, by
        # the image's files and then by channel layer path.
        self._file_channel_names_by_image: dict[
            tuple[Path, ...], dict[Path, str | None]
        ] = {}
        # Channels declared not measured, whether or not a stain was ever
        # inferred. Their declaration is read from the image or folder record,
        # or from the package's serialized deferred flag when reopened.
        self._acknowledged_unidentified_paths: set[Path] = set()
        # Those of them whose declaration came from the folder's channel
        # assignment for images of the same channel files, which reaches the
        # image again from the folder and is not kept as the image's own.
        self._folder_not_measured_paths: set[Path] = set()
        # Tracked QSpacerItems inserted between consecutive channel rows
        # so populate_channel_markers can clear them on rebuild without
        # leaking spacer items into the layout each load.
        self._role_row_spacers: list[QSpacerItem] = []
        self._setting_role_selection = False
        # The channel whose row says why Role = Cilium was not applied to it,
        # until the next change of the open image's channels.
        self._cilium_role_refused_channel: int | None = None
        self._setting_channel_override_selection = False

        self.role_conflict_banner = InlineBanner("", parent=self.channel_group)
        self.role_conflict_banner.setVisible(False)
        self.channel_group_layout.addWidget(self.role_conflict_banner)

        # Separate from the live same-channel conflict banner: this one
        # surfaces the load-time demotion when a package on disk repeats
        # a role across two channels. Without it, the first-match-wins
        # rule drops the second claim silently and the user has no
        # notice that a role recorded by a previous annotator was
        # discarded.
        self.role_demote_banner = InlineBanner("", parent=self.channel_group)
        self.role_demote_banner.setVisible(False)
        self.channel_group_layout.addWidget(self.role_demote_banner)

        # Caption shown only for packed RGB-overlay loads: it states that the
        # channels were split from an overlay export and how many empty colour
        # planes were dropped, so a scientist sees the intensities are not raw
        # acquisition before reading them. Hidden for every raw load.
        self.overlay_channels_caption = make_subsection_caption(
            "", parent=self.channel_group
        )
        self.overlay_channels_caption.setVisible(False)
        self.channel_group_layout.addWidget(self.overlay_channels_caption)

        # Visible from the start so the convention controls at the top of
        # the group are reachable before a sample is loaded; the
        # per-channel rows populate once channels exist.
        self.channel_group.setVisible(True)
        self._build_folder_channel_stains_block()

        for button in self._open_buttons():
            source_layout.addWidget(button)
        self.details_group = DisclosureGroup(
            "Details",
            "Per-image annotation overrides and imported metadata.",
            checked=False,
            parent=self,
        )
        source_layout.addWidget(self.error_label)
        source_layout.addWidget(self.mask_component_split_banner)

        self.identity_group = SectionGroup("Image", "", parent=self)
        identity_layout = self.identity_group.layout()
        identity_layout.addWidget(self.sample_id_row)
        identity_layout.addWidget(self.slide_id_row)

        # Pixel-size calibration folds into the Sample block directly
        # below the slide row. It stays a prominent, always-visible row:
        # a wrong pixel size silently biases every downstream
        # measurement, so it is never demoted into a collapsible
        # disclosure.
        self.calibration_form = QVBoxLayout()
        self.calibration_form.setContentsMargins(0, 0, 0, 0)
        self.calibration_form.setSpacing(tokens.control_gap_px)
        pixel_size_label_row = QWidget(self)
        pixel_size_label_layout = QHBoxLayout(pixel_size_label_row)
        pixel_size_label_layout.setContentsMargins(0, 0, 0, 0)
        pixel_size_label_layout.setSpacing(tokens.field_gap_px)
        pixel_size_label_layout.addWidget(self.pixel_size_row_label, 1)
        allow_narrow_width(pixel_size_label_row)
        self.calibration_form.addWidget(pixel_size_label_row)
        self.calibration_form.addWidget(self.pixel_size_um_spin)
        identity_layout.addLayout(self.calibration_form)
        identity_layout.addWidget(self.detected_pixel_size_caption)
        identity_layout.addWidget(self.use_detected_pixel_size_button)
        identity_layout.addWidget(self.pixel_size_warning_badge)
        identity_layout.addWidget(self.pixel_size_drift_warning_container)
        identity_layout.addWidget(self.suggested_pixel_size_label)
        identity_layout.addWidget(self.pixel_size_suggestions_combo)
        identity_layout.addWidget(self.use_pixel_size_suggestion_button)
        identity_layout.addWidget(self.folder_pixel_size_block)

        # The Sample block keeps only sample-identity and calibration
        # fields; the convention selector and channel-identity actions head
        # the Channels group instead. The one-click Settings action for a
        # missing annotator name sits under the sample-identity fields.
        identity_layout.addWidget(self.set_annotator_in_settings_button)

        # Experiment metadata is one borderless disclosure at the foot of
        # the Sample block and never opens merely because inference succeeded.
        identity_layout.addWidget(self.optional_metadata_group)
        # The unassigned-channel container holds one
        # ``UnassignedChannelRow`` per on-disk channel without a role
        # assignment from the annotation manifest or convention. Adding
        # it to the Channels layout keeps Save-blocker correction
        # visible next to the role-assignment rows it affects.
        self.channel_group_layout.addWidget(self.unassigned_channels_container)

        # The filename-convention selector and the channel-identity
        # correction actions head the Channels group: they govern how the
        # per-channel rows below derive their roles and markers, so they
        # sit at the top of the group's content rather than floating
        # between sections. The Channels group stays visible before a
        # sample is loaded (showing just the convention controls) so the
        # convention is pickable up front; the per-channel rows appear
        # once a sample's channels exist. The FOV navigator stays
        # anchored to Source.
        self.channel_group_layout.insertWidget(0, convention_row)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(tokens.section_stack_gap_px)
        outer.addWidget(self.workspace_choice_panel)
        outer.addWidget(self.source_group)
        outer.addWidget(self.identity_group)
        outer.addWidget(self.channel_group)
        outer.addWidget(self.details_group)
        # Until a run or an image is open the tab offers only the ways to
        # open one; the sample, channel and detail blocks have nothing to
        # describe yet. They appear with the first image or folder and stay.
        for group in self._opened_groups():
            group.setVisible(False)

        self._refresh_annotator_required_affordance()

    def _open_buttons(self) -> tuple[QPushButton, ...]:
        return (self.new_run_button, self.load_prior_run_button, self.other_sources_button)

    def _opened_groups(self) -> tuple[QWidget, ...]:
        return (self.identity_group, self.channel_group, self.details_group)

    def show_opened_groups(self) -> None:
        """Show the image, channel and detail blocks once something is open.

        New run then steps back to an ordinary button: what the tab is about
        from here on is the image open, not starting over.
        """

        for group in self._opened_groups():
            group.setVisible(True)
        set_button_role(self.new_run_button, "secondary")

    def set_navigator_row_visible(self, visible: bool) -> None:
        """The prev/next row duplicates the image list; hide it while the
        list is on screen, keeping the folder-grouping control."""

        for name in ("_prev_button", "_fov_combo", "_next_button"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(visible)

    def set_workspace_choice(self, offered: Path | None, *, reachable: bool = True) -> None:
        """Ask for the workspace folder, offering ``offered``; None once chosen.

        While asked, the controls that open images are hidden and disabled,
        and every route that opens one refuses with the reason.
        ``reachable`` is false for a folder recorded earlier that cannot be
        reached now; the panel then says so and offers to try it again.
        """

        self._workspace_choice_offered = offered
        pending = offered is not None
        self.workspace_choice_panel.setVisible(pending)
        if pending:
            self.workspace_choice_panel.offer(offered, reachable=reachable)
        # The ways to open images wait under the panel that asks for the
        # folder: hidden, and disabled for a route that reaches them anyway.
        self.source_group.setVisible(not pending)
        for button in self._open_buttons():
            button.setEnabled(not pending)

    def workspace_choice_pending(self) -> bool:
        return self._workspace_choice_offered is not None

    def _guard_image_open(self, reason: str, continuation: Callable[[], None]) -> object:
        """Refuse to open images until the workspace folder is chosen."""

        if self._refused_until_workspace_chosen():
            return "cancel"
        return self._sample_change_guard(reason, continuation)

    def _refused_until_workspace_chosen(self) -> bool:
        """Say why no image opens and return True while the workspace folder is to be chosen."""

        if not self.workspace_choice_pending():
            return False
        self._fail(OPEN_IMAGES_REFUSAL)
        return True

    # Calibration helpers ----------------------------------------------

    # Known source: the pill carries the provenance. The recovery
    # UI helper is responsible for hiding the badge / combo / button
    # group when a calibration arrives; no direct toggling here.

    # Pixel-size recovery UI -------------------------------------------

    # Channel role assignment ------------------------------------------

    # Roles rendered in the Channels group, in display order. Each
    # entry is (role_id, display label, minimum channel count). The
    # Basal body is available whenever an image channel exists; some
    # annotation packages carry a cilium and a centrosome channel without
    # a separate nucleus channel. The row's id is "pericentrin", the marker
    # it writes when picked; basal-body review itself needs no such row.
    _ROLE_AXIS_ORDER: tuple[tuple[str, str, int], ...] = (
        ("nucleus", "Nucleus", 1),
        ("cilium", "Cilium", 1),
        ("pericentrin", "Basal body", 1),
    )

    # Channel-color helpers --------------------------------------------

    # Sample-load entry points -----------------------------------------

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open image files",
            "",
            "TIFF images (*.tif *.tiff)",
        )
        if not paths:
            return
        self.load_paths(tuple(Path(p) for p in paths))

    def _browse_package(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Open saved annotation folder",
            "",
        )
        if not chosen:
            return
        self.load_package(Path(chosen))

    def _apply_loaded_sample(self, loaded) -> None:
        """Populate widget state from a LoadedSample result."""
        self._note_file_channel_names(loaded)
        self._note_stains_read_from_file_names(loaded)
        self._note_stains_a_written_convention_gave(
            getattr(loaded, "source_paths", None), getattr(loaded, "channels", None)
        )
        loaded = self._apply_recorded_channel_stains(loaded)
        logger = session_log.get_session_logger()
        sample_id = getattr(loaded, "sample_id_suggestion", None)
        paths = tuple(getattr(loaded, "source_paths", ()) or ())
        logical_paths = tuple(
            getattr(loaded, "channel_layer_paths", None) or paths
        )
        path_strs = [str(p) for p in paths]
        logger.info(
            f"sample-load begin sample_id={sample_id!r} "
            f"source_count={len(paths)} logical_channel_count={len(logical_paths)} "
            f"paths={path_strs}"
        )
        try:
            self._sample_load_application_controller.apply_loaded_sample(
                loaded,
                state=self.state,
                clear_error=lambda: self.error_label.setText(""),
                discover_and_apply_pixel_size_calibration=(
                    self._discover_and_apply_pixel_size_calibration
                ),
                show_pixel_size_recovery_ui=self._show_pixel_size_recovery_ui,
                clear_summary=lambda: None,
                apply_layer_names_from_state=self._apply_layer_names_from_state,
                apply_annotation_manifest_annotator_claim=(
                    self._apply_annotation_manifest_annotator_claim
                ),
                populate_unassigned_channel_rows=self._populate_unassigned_channel_rows,
                emit_sample_loaded=self.sample_loaded.emit,
            )
            session_log.log_sample_load_layers(self.state, "post-apply")
        finally:
            logger.info(f"sample-load end sample_id={sample_id!r}")

    def _add_image_layer(
        self,
        data,
        *,
        name,
        transaction: LayerTransaction,
        **kwargs,
    ):
        return self._sample_load_application_controller.add_image_layer(
            data,
            name=name,
            transaction=transaction,
            **kwargs,
        )

    def _sample_load_viewer(self) -> object:
        return self._sample_load_application_controller.sample_load_viewer()

    def _add_labels_layer(
        self,
        data,
        *,
        name: str,
        transaction: LayerTransaction,
        schema_id: str | None = None,
        **kwargs,
    ):
        return self._sample_load_application_controller.add_labels_layer(
            data,
            name=name,
            transaction=transaction,
            schema_id=schema_id,
            **kwargs,
        )

    def _remove_layer(
        self,
        layer,
        *,
        transaction: LayerTransaction,
        reason: str,
    ) -> None:
        self._sample_load_application_controller.remove_layer(
            layer,
            transaction=transaction,
            reason=reason,
        )

    def _clear_layers(
        self,
        *,
        transaction: LayerTransaction,
        reason: str,
    ) -> None:
        self._sample_load_application_controller.clear_layers(
            transaction=transaction,
            reason=reason,
        )

    # ---- FOV Navigator -------------------------------------------------------

    def load_paths(self, paths: tuple[Path, ...]) -> None:
        """Resolve a loader for the paths and populate state on success.

        A successful second load in the same widget lifetime retires the
        previous sample's image and mask layers from the viewer and
        clears the schema and mask on the shared state so downstream
        sections see a clean slate.

        No auto-detection ran for individual file loads, so the detect
        label is cleared to avoid showing a stale result from a previous
        folder load.
        """
        self._sample_loader_controller.load_paths(paths)

    def load_package(self, package_dir: Path, *, guard: bool = True) -> bool:
        """Open a package; ``guard=False`` for a caller that already asked about unsaved work.

        Without that question the workspace choice still applies: no package
        opens before the workspace folder is chosen.
        """

        if not guard and self._refused_until_workspace_chosen():
            return False
        return self._sample_loader_controller.load_package(
            package_dir,
            guard=guard,
        )

    def apply_restored_package_payload(self, payload) -> bool:
        """Overlay a stored package onto the current field, keeping navigation.

        Restore-on-return during a cohort FOV switch rehydrates the incoming
        field from its saved package. Unlike ``load_package`` -- the user action
        for opening a package on its own -- this does not hide the FOV navigator
        or reset the FOV index, so the field switch stays on its field with the
        stored (edited or predicted) state applied instead of the raw images.
        """

        refuse_disagreeing_marker_definitions(payload.package)
        return self._apply_package_payload(
            payload,
            accept_projection_labels=False,
        )

    def _apply_package_payload(
        self,
        payload,
        *,
        accept_projection_labels: bool = True,
    ) -> bool:
        package = payload.package
        image = payload.image
        primary_mask = payload.mask
        companion_arrays = payload.companion_masks

        logger = session_log.get_session_logger()
        sample_id = getattr(package, "sample_id", None)
        channels = int(image.shape[0]) if hasattr(image, "shape") else None
        logger.info(
            f"sample-load begin source=package sample_id={sample_id!r} "
            f"source_count=1 logical_channel_count={channels}"
        )
        try:
            self._retire_previous_sample(skip_layers=())
            self._sample_retirement_started()
            try:
                self._clear_layers(
                    transaction=LayerTransaction.SAMPLE_RETIREMENT,
                    reason="load package",
                )
            finally:
                self._sample_retirement_finished()
            self._show_mask_component_split_banner_if_any(payload)
            result = self._apply_package_payload_body(
                payload,
                package,
                image,
                primary_mask,
                companion_arrays,
                accept_projection_labels=accept_projection_labels,
            )
            if result:
                self.announce_load_time_splits(payload)
        finally:
            logger.info(f"sample-load end source=package sample_id={sample_id!r}")
        return result

    def _apply_package_payload_body(
        self,
        payload,
        package,
        image,
        primary_mask,
        companion_arrays,
        *,
        accept_projection_labels: bool,
    ) -> bool:

        # The marker definitions the package carried name its channels and
        # give them their colour maps, so they are in place before either
        # is read; a package saved from this field carries them again.
        self.state.marker_entries = tuple(package.marker_entries)
        self.state.source_lab = package.source_lab
        image_layers: list[object] = []
        arrays: list[np.ndarray] = []
        package_marker_ids: dict[int, str] = {
            a.index: a.marker_id for a in package.channels.assignments
        }
        for channel_index in range(image.shape[0]):
            channel_array = image[channel_index]
            arr_np = np.asarray(channel_array)
            role = package_marker_ids.get(channel_index)
            # Manufacture a synthetic per-channel path so the same
            # naming helper used for fresh loads can derive the
            # channel index even though the package's on-disk
            # representation is one multi-channel image rather than
            # per-channel TIFFs. The stem follows the double-dash
            # Leica MICA convention so ``channel_layer_name`` matches
            # the registered sibling pattern.
            synthetic_path = Path(f"{package.sample_id}--C{channel_index:02d}.tif")
            layer = self._add_image_layer(
                channel_array,
                name=channel_layer_name(package.sample_id, synthetic_path, role),
                transaction=LayerTransaction.SAMPLE_LOAD,
                reason="load package",
            )
            image_layers.append(layer)
            arrays.append(arr_np)
        apply_contrast_and_colormap(
            tuple(image_layers),
            arrays,
            channel_marker_ids=tuple(
                package_marker_ids.get(i) for i in range(image.shape[0])
            ),
            marker_colormaps=self._current_marker_colormaps(),
            marker_gamma=self._current_marker_gamma(),
            marker_contrast_percentiles=(
                self._current_marker_contrast_percentile_overrides()
            ),
        )

        primary_schema = get_mask_schema(package.mask_schema)
        primary_layer = self._add_labels_layer(
            np.asarray(primary_mask),
            name=f"{package.mask_schema} mask",
            transaction=LayerTransaction.SAMPLE_LOAD,
            schema_id=primary_schema.schema_id,
            reason="load package",
        )
        if primary_schema.schema_id == CILIUM_INSTANCE.schema_id:
            apply_cilium_label_layer_style(
                primary_layer, self._load_preferences(), state=self.state
            )
        else:
            apply_review_label_layer_style(primary_layer)
        apply_schema_editing_defaults(primary_layer, primary_schema.schema_id)

        nucleus_layer = None
        predicted_nucleus_mask: np.ndarray | None = None
        predicted_cilium_mask: np.ndarray | None = None
        nucleus_imported_from_prediction_mask: np.ndarray | None = None
        cilium_imported_from_prediction_mask: np.ndarray | None = None
        for role_id, array in companion_arrays.items():
            if role_id == "nucleus_predicted":
                # The unedited prediction companion survives only on
                # state (and on disk in the exported package); it is
                # not shown as a Labels layer because the user is
                # never supposed to edit it directly.
                predicted_nucleus_mask = np.asarray(array)
                continue
            if role_id == "cilium_predicted":
                predicted_cilium_mask = np.asarray(array)
                continue
            if role_id == "nucleus_imported_from_prediction":
                nucleus_imported_from_prediction_mask = np.asarray(array)
                continue
            if role_id == "cilium_imported_from_prediction":
                cilium_imported_from_prediction_mask = np.asarray(array)
                continue
            companion_layer = self._add_labels_layer(
                np.asarray(array),
                name=f"{role_id} mask",
                transaction=LayerTransaction.SAMPLE_LOAD,
                schema_id=package.companion_masks[role_id].schema_id,
                reason="load package",
            )
            apply_review_label_layer_style(companion_layer)
            entry = package.companion_masks[role_id]
            apply_schema_editing_defaults(companion_layer, entry.schema_id)
            if role_id == "nucleus":
                nucleus_layer = companion_layer
                if package.nucleus_objects:
                    mark_nucleus_projection_layer_read_only(
                        companion_layer,
                        policy=package.nucleus_object_projection_policy,
                    )

        # The package stores one multi-channel image (zarr or
        # equivalent) rather than per-channel TIFFs, but the loader-
        # section's downstream consumers (especially
        # ``_apply_layer_names_from_state``) expect a per-channel
        # ``source_paths`` tuple parallel to ``image_layers``.
        # Manufacture synthetic per-channel paths so a subsequent
        # role edit routes through the same naming helper as a fresh
        # load. The manifest path is preserved on the package contract
        # itself (``package.manifest_path``); it is not used as a
        # per-channel source path.
        synthetic_source_paths = tuple(
            Path(f"{package.sample_id}--C{i:02d}.tif") for i in range(image.shape[0])
        )
        self.state.identity.apply_package_reopen(package, source_paths=synthetic_source_paths)
        self.state.channel_layer_paths = synthetic_source_paths
        # The reopen path does NOT re-run the dispatcher (the source
        # TIFFs may not be reachable from the package location, and
        # the package's own recorded fields are authoritative). The
        # dispatcher decision is therefore absent on reopen, but the
        # export-relevant cross-check provenance is carried forward
        # verbatim from the package so a re-export records the same
        # cross-checked sources and drift-warning gap the original
        # export wrote.
        self.state.pixel_size.apply_package_reopen(
            pixel_size_um=float(package.pixel_size_um),
            pixel_size_um_source=package.pixel_size_um_source,
            cross_checked_sources=package.pixel_size_um_cross_checked_sources,
            drift_warning_absolute_um_per_px=(
                package.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            ),
            cross_checked_stated_um_per_px=(
                package.pixel_size_um_cross_checked_stated_um_per_px
            ),
            stated_by_channel=package.pixel_size_um_stated_by_channel,
        )
        # The package records no channel file names: what each channel's
        # file stated is named by the channel's position.
        self._channel_statements_read_from = ()
        self._clear_pixel_size_drift_warning_row()
        self.state.schema = primary_schema
        self.state.image_layer = image_layers[0] if image_layers else None
        self.state.image_layers = tuple(image_layers)
        self.state.layers.set_mask_layer(primary_layer)
        self.state.layers.set_nucleus_mask_layer(nucleus_layer)
        self.state.cilium_objects = {
            int(cilium_object.cilium_id): cilium_object
            for cilium_object in package.cilium_objects
        }
        persisted_cilium_ids = set(self.state.cilium_objects)
        self.state.cilium_object_masks = {
            int(cilium_id): object_mask
            for cilium_id, object_mask in payload.cilium_object_masks.items()
            if accept_projection_labels or int(cilium_id) in persisted_cilium_ids
        }
        self.state.nucleus_objects = {
            int(nucleus_object.nucleus_id): nucleus_object
            for nucleus_object in package.nucleus_objects
        }
        persisted_nucleus_ids = set(self.state.nucleus_objects)
        self.state.nucleus_object_masks = {
            int(nucleus_id): object_mask
            for nucleus_id, object_mask in payload.nucleus_object_masks.items()
            if accept_projection_labels or int(nucleus_id) in persisted_nucleus_ids
        }
        self.state.selection.set_active_nucleus_object(None)
        self.state.selection.set_active_cilium(None)
        # A package opened directly is finalized: its export gate vouched for
        # every projection label, so missing legacy object records can be lifted
        # as accepted. A cohort restore is a working package and must preserve
        # exactly the object records it persisted; projection-only labels stay
        # projection-only until an edit or export creates their object backing.
        if accept_projection_labels and nucleus_layer is not None:
            nucleus_controller = ObjectOverlapController(nucleus_target_spec())
            nucleus_controller.seed_object_backing_from_projection(
                self.state,
                review_status_for=lambda _id: nucleus_controller.spec.accepted_review_status,
            )
        if accept_projection_labels and primary_schema.schema_id == CILIUM_INSTANCE.schema_id:
            cilium_controller = ObjectOverlapController(cilium_target_spec())
            cilium_controller.seed_object_backing_from_projection(
                self.state,
                review_status_for=lambda _id: cilium_controller.spec.accepted_review_status,
            )
        self.state.object_backed_projection_read_only = False
        if nucleus_layer is not None and hasattr(nucleus_layer, "editable"):
            nucleus_layer.editable = True
        self.state.replace_channels(package.channels)
        object.__setattr__(self.state, "spec_overrides", package.spec_overrides)
        # Restore overlay-derived provenance so a reopened packed-overlay
        # package still reports its origin (and the Channels caption renders).
        self.state.overlay_derived = bool(
            getattr(package, "overlay_derived", False)
        )
        self.state.overlay_source_plane_indices = getattr(
            package, "overlay_source_planes", None
        )
        self.state.overlay_source_plane_count = getattr(
            package, "overlay_source_plane_count", None
        )
        # A reopened package's stains are the ones it was saved with.
        self.state.stains_read_from_file_names = False
        self.state.link.apply_package_reopen(package.parent_links)
        self.state.basal_body.replace_annotations(package.basal_body_annotations)
        self.state.cilium_polylines = tuple(package.cilium_polylines)
        self.state.confirmed_no_cilia = package.confirmed_no_cilia
        self.state.confirmed_no_nuclei = package.confirmed_no_nuclei
        self.state.object_cardinality = package.object_cardinality
        self.state.prediction.apply_package_reopen(
            SimpleNamespace(
                predicted_nucleus_mask=predicted_nucleus_mask,
                predicted_cilium_mask=predicted_cilium_mask,
                nucleus_imported_from_prediction_mask=(nucleus_imported_from_prediction_mask),
                cilium_imported_from_prediction_mask=(cilium_imported_from_prediction_mask),
                cilium_imported_from_prediction_preserves_on_rerun=True,
                prediction_source_model_ids=dict(package.prediction_source_model_ids),
                prediction_source_model_identities=dict(
                    package.prediction_source_model_identities
                ),
                imported_prediction_sources=dict(
                    package.imported_prediction_sources
                ),
                nucleus_instance_provenance=tuple(package.nucleus_instance_provenance),
                cilium_length_bounds=package.cilium_length_bounds,
                cilium_length_bounds_objects_edited_by_hand=(
                    package.cilium_length_bounds_objects_edited_by_hand
                ),
                # The cilia the record was saved beside; a later save is
                # marked edited when the cilia differ from these.
                cilium_mask=(
                    np.asarray(primary_mask).copy()
                    if primary_schema.schema_id == CILIUM_INSTANCE.schema_id
                    else None
                ),
            )
        )
        self.state.cohort_metadata.apply_package_reopen(package)

        self.error_label.setText("")
        session_log.log_sample_load_layers(self.state, "post-package-load")
        self.package_loaded.emit(package)
        return True

    def on_sample_loaded(
        self,
        *,
        preserve_identity: bool = False,
        preserve_annotator: bool = False,
        preserve_pixel_size_evidence: bool = False,
    ) -> None:
        """Refresh identity and calibration after the parent widget reloads.

        One entry point for identity and calibration re-population,
        whichever way the new sample arrived: the loader's own
        ``load_paths`` / ``load_package``, or the drag-drop path that
        bypasses both.
        """
        self._populate_identity_for_raw_load(
            preserve_identity=preserve_identity,
            preserve_annotator=preserve_annotator,
        )
        pixel_size_snapshot = (
            self.state.pixel_size.record_snapshot() if preserve_pixel_size_evidence else None
        )
        stored_value_refused = False
        if self.state.pixel_size.calibration is not None:
            self.apply_calibration(self.state.pixel_size.calibration)
        elif self.state.pixel_size.value is not None and self.state.pixel_size.source is not None:
            stored_value_refused = not self.apply_loaded_pixel_size(
                pixel_size_um=float(self.state.pixel_size.value),
                pixel_size_um_source=self.state.pixel_size.source,
            )
        else:
            # A conflict between the image's sources that nobody resolved
            # leaves the image without a pixel size; it is still a conflict
            # after this refresh, and the prompt goes on saying so.
            conflict_open = self.state.pixel_size.conflict_unresolved
            self.reset_calibration(message="no calibration")
            if conflict_open:
                self.state.pixel_size.mark_conflict_unresolved()
                self._show_pixel_size_recovery_ui(True)
        if pixel_size_snapshot is not None and not stored_value_refused:
            # A recorded value outside the accepted range was not put in
            # use; restoring the evidence would put it back.
            self.state.pixel_size.restore_snapshot(pixel_size_snapshot)
        probe_result = self.state.pixel_size.probe_result
        if (
            probe_result is not None
            and probe_result.resolved is not None
            and probe_result.resolved == self.state.pixel_size.calibration
        ):
            # Applying the calibration rewrites the source details, so what
            # the resolver left unused is named under it again.
            self._name_unused_sources_in_details(probe_result)
        # The source details name what each channel's file stated, as the
        # package records it.
        self._show_pixel_size_source_details()
        self._refresh_pixel_size_detected_controls()

    def _retire_previous_sample(
        self,
        *,
        skip_layers: tuple[object, ...],
        include_untracked: bool = False,
    ) -> None:
        """Remove the prior sample's image and mask layers from the viewer."""
        prior_sample_id = self.state.identity.sample_id
        logger = session_log.get_session_logger()
        logger.info(f"sample-unload begin sample_id={prior_sample_id!r}")
        try:
            self._sample_load_application_controller.retire_previous_sample(
                image_layers=tuple(self.state.image_layers or ()),
                mask_layer=self.state.layers.mask_layer,
                nucleus_mask_layer=self.state.layers.nucleus_mask_layer,
                skip_layers=skip_layers,
                include_untracked=include_untracked,
                started=self._sample_retirement_started,
                finished=self._sample_retirement_finished,
            )
        finally:
            logger.info(f"sample-unload end sample_id={prior_sample_id!r}")

    def _discard_loaded_sample(self, loaded) -> None:
        self._sample_load_application_controller.discard_loaded_sample(loaded)

    def _fail(self, message: str) -> None:
        self.error_label.setText(message)
        self.sample_failed.emit(message)


_apply_schema_editing_defaults = apply_schema_editing_defaults
