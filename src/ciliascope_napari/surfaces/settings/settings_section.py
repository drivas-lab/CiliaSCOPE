"""Settings tab for workspace and annotator defaults."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.workspace.ciliaml_workspace import is_unconverted_ciliaml_workspace
from ciliascope.preferences.workspace_layout import (
    normalize_workspace_child_choice,
    normalize_workspace_choice,
)
from ciliascope.runtime.model_cache import (
    cellpose_model_cache_info,
    resolve_cellpose_model_cache_dir,
)
from ciliascope_napari.shared.chrome import LabeledLineEditRow, SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.wrapping_controls import WrappingCheckBox
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_compact_action_text,
    set_status_tier,
)
from ciliascope_napari.shared.copy.sizes import human_size
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.debug import session_log
from ciliascope.knowledge.markers import MarkerLibraryEntry
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope.preferences.sync_folder_detection import detect_sync_folder_name
from ciliascope.io.source.sample_identity import DEFAULT_FILENAME_PATTERNS
from ciliascope_napari.surfaces.settings.channel_display import ChannelDisplayGroup
from ciliascope_napari.surfaces.settings.markers import MarkersSection
from ciliascope_napari.surfaces.settings.patterns import PatternRegistryEditor
from ciliascope_napari.surfaces.settings.updates import UpdatesGroup
from ciliascope_napari.surfaces.settings.workspace_space import WorkspaceSpaceBlock


# Shown in an empty Measurements or Packages field: with no folder chosen, the
# folder of that name inside the workspace is used.
_UNSET_FOLDER_PLACEHOLDER = "Not set: inside the workspace."


# The longest run of characters a location on this page shows without a place
# to wrap at. The page is 178 px wide in a 360 px dock, less the group's
# padding, and the widest letters of the font take 11.3 px each, so fourteen
# of them are 158 px.
_LONGEST_RUN_IN_PAGE = 14


class SettingsSection(QWidget):
    """Central editor for per-user dock defaults."""

    workspace_chosen = Signal()
    """The person chose a workspace folder, here or from the Load images tab."""

    def __init__(
        self,
        *,
        session,
        preference_signals=None,
        status: Callable[[str], None] | None = None,
        load_preferences: Callable[[], UserPreferences],
        update_preferences: Callable[..., UserPreferences],
        dock_geometry: Callable[[], dict] | None = None,
        training_hidden_reason: str | None = None,
        object_cardinality_changed: Callable[[bool], None] | None = None,
        workspace_change_refusal: Callable[[], str | None] | None = None,
        cleanup_refusal: Callable[[], str | None] | None = None,
        open_sample_markers: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPESettingsSection")
        self._session = session
        # Why the workspace folder cannot be changed right now (an image or a
        # folder of images is open), as a sentence for the page, or ``None``;
        # the host widget supplies it.
        self._workspace_change_refusal = workspace_change_refusal or (lambda: None)
        # Why superseded copies cannot be removed right now (a folder run is
        # writing into the workspace), or ``None``; the host widget supplies it.
        self._cleanup_refusal = cleanup_refusal or (lambda: None)
        self._signals = preference_signals
        self._status = status
        # Reads the dock as shown (width, current surface, visible controls)
        # for the bug-report bundle; the host widget supplies it.
        self._dock_geometry = dock_geometry
        # Why the Training band is absent from the rail on this install, or
        # None when it is shown.
        self._training_hidden_reason = training_hidden_reason
        self._object_cardinality_changed = object_cardinality_changed or (
            lambda _enabled: None
        )
        self._load_preferences = load_preferences
        self._update_preferences = update_preferences
        self._prefs = self._load_preferences()
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(self._build_workspace_group())
        layout.addWidget(self._build_model_cache_group())
        layout.addWidget(self._build_annotator_group())
        layout.addWidget(self._build_patterns_group())
        layout.addWidget(self._build_object_type_group())
        # The marker definitions the open image's package carried; a user
        # marker is not saved with a definition differing from one of them.
        self.markers_section = MarkersSection(
            open_sample_markers=open_sample_markers, status=self._status, parent=self
        )
        layout.addWidget(self.markers_section)
        self.channel_display_group = ChannelDisplayGroup(
            signals=self._signals,
            load_preferences=self._load_preferences,
            update_preferences=self._update_preferences,
            parent=self,
        )
        layout.addWidget(self.channel_display_group)
        layout.addWidget(self._build_diagnostics_group())
        self.updates_group = UpdatesGroup(status=self._status, parent=self)
        layout.addWidget(self.updates_group)
        # Why the Training band is not on the rail is said with what this
        # copy of CiliaSCOPE is: its version and its updates.
        self.training_note = QLabel("", self.updates_group)
        self.training_note.setProperty("ciliascope_text_role", "helper")
        self.training_note.setWordWrap(True)
        allow_narrow_width(self.training_note)
        if self._training_hidden_reason:
            self.training_note.setText(
                "Training is hidden: " + self._training_hidden_reason
            )
        self.training_note.setVisible(bool(self._training_hidden_reason))
        self.updates_group.layout().addWidget(self.training_note)
        layout.addStretch(1)

    def refresh_workspace_root(self, path: Path | str) -> None:
        self.workspace_root_row.line_edit.setText(str(path))
        if self.isVisible():
            self.workspace_space.measure()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        # The space the workspace takes changes as the person works, so it is
        # measured again each time the page is shown.
        super().showEvent(event)
        self.workspace_space.measure()
        self.workspace_space.refresh_enabled()

    def _measurement_roots(self) -> tuple[Path, ...]:
        """The folder automatic measurements go under, when one is set."""

        chosen = (self._load_preferences().measurement_output_dir or "").strip()
        return (Path(chosen),) if chosen else ()

    def _build_workspace_group(self) -> SectionGroup:
        group = SectionGroup("Workspace", "", self)
        group.setObjectName("CiliaSCOPESettingsWorkspaceGroup")
        layout = group.layout()
        # The row keeps the workspace folder as text; its label would repeat
        # the group's title, so the row is not shown and the folder is read
        # from the wrapped label under the title.
        self.workspace_root_row = LabeledLineEditRow(
            "Workspace",
            "Folder where CiliaSCOPE keeps its working files.",
            browse_button=False,
            readonly=True,
            parent=group,
        )
        self.workspace_root_row.setObjectName("CiliaSCOPESettingsWorkspaceRootRow")
        self.workspace_path_label = self._readonly_location_label(
            self.workspace_root_row, group, "CiliaSCOPESettingsWorkspacePathLabel"
        )
        self.workspace_root_row.setVisible(False)
        self.workspace_root_row.line_edit.setText(str(self._session.workspace_root))
        layout.addWidget(self.workspace_root_row)
        layout.addWidget(self.workspace_path_label)

        self.choose_workspace_button = set_button_role(
            QPushButton("Choose workspace...", group), "secondary"
        )
        self.choose_workspace_button.setObjectName(
            "CiliaSCOPESettingsChooseWorkspaceButton"
        )
        self.choose_workspace_button.setToolTip(
            "Choose the folder where CiliaSCOPE keeps its working files."
        )
        self.choose_workspace_button.clicked.connect(self.choose_workspace_root)
        layout.addWidget(self.choose_workspace_button)
        # Why the workspace folder was not changed at the last attempt;
        # hidden once a folder has been taken.
        self.workspace_not_taken_label = set_status_tier(QLabel("", group), "warning")
        self.workspace_not_taken_label.setObjectName("CiliaSCOPESettingsWorkspaceNotTaken")
        self.workspace_not_taken_label.setWordWrap(True)
        allow_narrow_width(self.workspace_not_taken_label)
        self.workspace_not_taken_label.setVisible(False)
        layout.addWidget(self.workspace_not_taken_label)
        # The space the workspace takes, and the step that removes what no
        # run needs, follow the control that chooses which workspace it is.
        self.workspace_space = WorkspaceSpaceBlock(
            workspace_root=lambda: Path(self._session.workspace_root),
            measurement_roots=self._measurement_roots,
            refusal=self._cleanup_refusal,
            status=self._status,
            parent=group,
        )
        layout.addWidget(self.workspace_space)

        self.measurement_output_row = LabeledLineEditRow(
            "Measurements",
            "Folder for measurement CSV output. If not set, the measurements "
            "folder inside the workspace is used.",
            browse_button=True,
            parent=group,
        )
        measurements_edit = self._folder_field_on_its_own_line(
            self.measurement_output_row, group, "CiliaSCOPESettingsMeasurementsFolderEdit"
        )
        measurements_edit.setPlaceholderText(_UNSET_FOLDER_PLACEHOLDER)
        self.measurement_output_row.line_edit.setText(
            self._prefs.measurement_output_dir or ""
        )
        self.measurement_output_row.text_submitted.connect(
            lambda text: self._submit_output_folder(
                "measurement_output_dir",
                self.measurement_output_row,
                text,
            )
        )
        self.measurement_output_row.browse_requested.connect(
            lambda: self._choose_output_folder(
                "Choose measurement output folder",
                "measurement_output_dir",
                self.measurement_output_row,
            )
        )
        layout.addWidget(self.measurement_output_row)
        layout.addWidget(measurements_edit)

        self.package_export_root_row = LabeledLineEditRow(
            "Training images",
            "Folder for images saved for training. If not set, the packages "
            "folder inside the workspace is used.",
            browse_button=True,
            parent=group,
        )
        packages_edit = self._folder_field_on_its_own_line(
            self.package_export_root_row, group, "CiliaSCOPESettingsPackagesFolderEdit"
        )
        packages_edit.setPlaceholderText(_UNSET_FOLDER_PLACEHOLDER)
        self.package_export_root_row.line_edit.setText(
            self._prefs.package_export_root_override or ""
        )
        self.package_export_root_row.text_submitted.connect(
            lambda text: self._submit_output_folder(
                "package_export_root_override",
                self.package_export_root_row,
                text,
            )
        )
        self.package_export_root_row.browse_requested.connect(
            lambda: self._choose_output_folder(
                "Choose the folder for images saved for training",
                "package_export_root_override",
                self.package_export_root_row,
            )
        )
        layout.addWidget(self.package_export_root_row)
        layout.addWidget(packages_edit)
        return group

    @staticmethod
    def _folder_field_on_its_own_line(
        row: LabeledLineEditRow, group: QWidget, object_name: str
    ) -> QLineEdit:
        """Take the field of a folder row out of the row, to be laid out under it.

        Beside its label, and its Browse button where it has one, the field
        of a folder row is too narrow in the dock at its narrowest to tell
        one folder from another (two characters beside a button, about
        eleven without). On a line of its own it shows the last twenty or so,
        and its tooltip is the whole location (the row's description while no
        folder is set). The caller adds the returned field to the group's
        layout after the row.
        """
        field = row.line_edit
        row.layout().removeWidget(field)
        # The label takes the room the field leaves, so the button stays at
        # the right. The button's text is set at the compact size: at the
        # ordinary size the longest label ("Measurements") and the button do
        # not fit side by side with a gap between them.
        row.layout().setStretch(0, 1)
        if row.browse_button is not None:
            set_compact_action_text(row.browse_button)
        field.setParent(group)
        field.setObjectName(object_name)
        description = field.toolTip()
        field.textChanged.connect(
            lambda text: field.setToolTip(text.strip() or description)
        )
        return field

    @staticmethod
    def _readonly_location_label(
        row: LabeledLineEditRow, group: QWidget, object_name: str
    ) -> QLabel:
        """Show a read-only folder of ``row`` in full, wrapped under the row.

        A folder the person cannot type into is read, not edited, and a
        one-line field in the narrow dock shows only the last twenty or so
        characters of it, cut mid-name. The row's field keeps the location
        as text but is hidden; a label under the row shows the whole of it,
        wrapped after each folder separator, and follows every change.
        """
        field = row.line_edit
        field.setVisible(False)
        row.layout().setStretch(0, 1)
        label = QLabel("", group)
        label.setObjectName(object_name)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        allow_narrow_width(label)

        def follow(text: str) -> None:
            label.setText(breakable(text, longest_run=_LONGEST_RUN_IN_PAGE))
            label.setToolTip(text)

        field.textChanged.connect(follow)
        return label

    def _build_model_cache_group(self) -> SectionGroup:
        tooltip = (
            "Cellpose stores downloaded model weights in its user cache, "
            "outside CiliaSCOPE app installs and Python environments."
        )
        group = SectionGroup("Cellpose cache", tooltip, self)
        group.setObjectName("CiliaSCOPESettingsModelCacheGroup")
        layout = group.layout()

        self.model_cache_effective_row = LabeledLineEditRow(
            "Folder",
            tooltip,
            browse_button=False,
            readonly=True,
            parent=group,
        )
        self.model_cache_effective_row.setObjectName(
            "CiliaSCOPESettingsModelCacheEffectiveRow"
        )
        self.model_cache_path_label = self._readonly_location_label(
            self.model_cache_effective_row, group, "CiliaSCOPESettingsModelCachePathLabel"
        )
        layout.addWidget(self.model_cache_effective_row)
        layout.addWidget(self.model_cache_path_label)

        action_row = QWidget(group)
        action_layout = QHBoxLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(6)
        self.clear_cellpose_cache_button = set_button_role(
            QPushButton("Clear cache…", action_row), "destructive"
        )
        self.clear_cellpose_cache_button.setObjectName(
            "CiliaSCOPESettingsClearCellposeCacheButton"
        )
        self.clear_cellpose_cache_button.setToolTip(
            "Delete the models Cellpose downloaded; it downloads them again when next needed."
        )
        self.clear_cellpose_cache_button.clicked.connect(self.clear_cellpose_cache)
        action_layout.addWidget(self.clear_cellpose_cache_button)
        action_layout.addStretch(1)
        allow_narrow_width(action_row)
        layout.addWidget(action_row)

        self.model_cache_status_label = QLabel(group)
        self.model_cache_status_label.setObjectName(
            "CiliaSCOPESettingsModelCacheStatusLabel"
        )
        self.model_cache_status_label.setWordWrap(True)
        allow_narrow_width(self.model_cache_status_label)
        layout.addWidget(self.model_cache_status_label)

        self.refresh_model_cache_summary()
        return group

    def _build_annotator_group(self) -> SectionGroup:
        group = SectionGroup("Your name", "", self)
        group.setObjectName("CiliaSCOPESettingsAnnotatorGroup")
        self.annotator_identity_row = LabeledLineEditRow(
            "Annotator",
            "The name recorded with the masks you make, so results trace "
            "back to who made them.",
            parent=group,
        )
        # The group's title names the field.
        self.annotator_identity_row.label.setVisible(False)
        self.annotator_identity_row.line_edit.setText(
            self._prefs.annotator_identity or ""
        )
        self.annotator_identity_row.text_submitted.connect(
            lambda text: self._update_pref("annotator_identity", text.strip() or None)
        )
        group.layout().addWidget(self.annotator_identity_row)
        return group

    def _build_patterns_group(self) -> SectionGroup:
        group = SectionGroup(
            "File/folder patterns",
            "Your own rules for reading metadata out of file and folder names.",
            self,
        )
        group.setObjectName("CiliaSCOPESettingsPatternsGroup")
        self.leica_example_checkbox = WrappingCheckBox(
            "Read the slide from Leica names (Slide1-Image001.tif)",
            group,
        )
        leica_explanation = (
            "Takes the slide name from a Leica file name such as "
            "Slide1-Image001.tif (the part before -Image). Your own patterns "
            "below are tried first."
        )
        self.leica_example_checkbox.setToolTip(leica_explanation)
        allow_narrow_width(self.leica_example_checkbox)
        self.leica_example_checkbox.setChecked(
            "leica_image_stem" not in self._prefs.disabled_builtin_filename_patterns
        )
        self.leica_example_checkbox.toggled.connect(self._set_leica_example_enabled)
        group.layout().addWidget(self.leica_example_checkbox)

        self.filename_pattern_editor = PatternRegistryEditor(
            title="Filename patterns",
            preference_field="filename_patterns",
            initial_patterns=self._prefs.filename_patterns,
            preference_signals=self._signals,
            update_preferences=self._update_preferences,
            status=self._status,
            parent=group,
        )
        self.folder_pattern_editor = PatternRegistryEditor(
            title="Folder patterns",
            preference_field="folder_patterns",
            initial_patterns=self._prefs.folder_patterns,
            preference_signals=self._signals,
            update_preferences=self._update_preferences,
            status=self._status,
            parent=group,
        )
        group.layout().addWidget(self.filename_pattern_editor)
        group.layout().addWidget(self.folder_pattern_editor)
        return group

    def _build_object_type_group(self) -> SectionGroup:
        group = SectionGroup("Object type", "", self)
        group.setObjectName("CiliaSCOPESettingsObjectTypeGroup")
        self.allow_multiple_cilia_checkbox = WrappingCheckBox(
            "Cells can have many cilia (airway, ependymal)",
            group,
        )
        self.allow_multiple_cilia_checkbox.setObjectName(
            "CiliaSCOPESettingsAllowMultipleCiliaCheckbox"
        )
        # Saved with each image, so the ciliation rate is read under the
        # object type its links were made under. No rate is defined for
        # multiciliated cells, so measurement refuses such an image rather
        # than counting one cilium per nucleus.
        self._object_cardinality_tooltip = (
            "Lets several cilia link to one nucleus. Images saved this way are not measured yet."
        )
        self.allow_multiple_cilia_checkbox.setToolTip(
            self._object_cardinality_tooltip
        )
        self.allow_multiple_cilia_checkbox.setChecked(
            self._prefs.allow_multiple_cilia_per_nucleus
        )
        self.allow_multiple_cilia_checkbox.toggled.connect(
            self._set_allow_multiple_cilia_per_nucleus
        )
        allow_narrow_width(self.allow_multiple_cilia_checkbox)
        group.layout().addWidget(self.allow_multiple_cilia_checkbox)
        return group

    def present_object_cardinality(self, cardinality: str | None) -> None:
        """Make the checkbox describe the active field, or the raw-data default."""

        self._prefs = self._load_preferences()
        checked = (
            self._prefs.allow_multiple_cilia_per_nucleus
            if cardinality is None
            else cardinality == "multiple_per_nucleus"
        )
        was_blocked = self.allow_multiple_cilia_checkbox.blockSignals(True)
        self.allow_multiple_cilia_checkbox.setChecked(bool(checked))
        self.allow_multiple_cilia_checkbox.blockSignals(was_blocked)
        if cardinality is None:
            self.allow_multiple_cilia_checkbox.setToolTip(
                self._object_cardinality_tooltip
            )
            return
        active_words = (
            "many cilia per nucleus" if checked else "one cilium per nucleus"
        )
        self.allow_multiple_cilia_checkbox.setToolTip(
            self._object_cardinality_tooltip
            + "\n"
            + f"The open image has {active_words}; changing this changes it "
            "and the default for new images."
        )

    def _build_diagnostics_group(self) -> SectionGroup:
        group = SectionGroup(
            "Diagnostics",
            "Logs the plugin writes, to attach to a bug report.",
            self,
        )
        group.setObjectName("CiliaSCOPESettingsDiagnosticsGroup")
        layout = group.layout()
        self.reveal_session_log_button = set_button_role(
            QPushButton("Reveal session log", group), "secondary"
        )
        self.reveal_session_log_button.setObjectName(
            "CiliaSCOPESettingsRevealSessionLogButton"
        )
        path = session_log.session_log_path()
        if path is None:
            self.reveal_session_log_button.setEnabled(False)
            self.reveal_session_log_button.setToolTip(
                "Session log has not opened yet."
            )
        else:
            self.reveal_session_log_button.setToolTip(
                f"Open {path} in the system file browser."
            )
        self.reveal_session_log_button.clicked.connect(self._reveal_session_log)
        layout.addWidget(self.reveal_session_log_button)

        self.bundle_for_report_button = set_button_role(
            QPushButton("Save bug-report bundle…", group), "secondary"
        )
        self.bundle_for_report_button.setObjectName(
            "CiliaSCOPESettingsBundleForReportButton"
        )
        self.bundle_for_report_button.setToolTip(
            "Save a zip with the current session log and installed package "
            "versions; attach it to your bug report email."
        )
        self.bundle_for_report_button.clicked.connect(self._bundle_for_report)
        layout.addWidget(self.bundle_for_report_button)
        return group

    def _reveal_session_log(self) -> None:
        revealed = session_log.reveal_session_log()
        if revealed is None:
            self.reveal_session_log_button.setEnabled(False)
            self.reveal_session_log_button.setToolTip(
                "Session log has not opened yet."
            )

    def _bundle_for_report(self) -> None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        default_path = Path.home() / f"ciliascope-bug-report-{timestamp}.zip"
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            "Save bug-report bundle",
            str(default_path),
            "Zip archives (*.zip)",
        )
        if not chosen:
            return
        target = Path(chosen)
        try:
            session_log.bundle_session_log_for_report(
                target,
                workspace_root=self._session.workspace_root,
                dock_geometry=self._dock_geometry,
            )
        except OSError as exc:
            if self._status is not None:
                self._status(user_facing_failure("Bundle", exc))
            return
        if self._status is not None:
            self._status(
                f"Bundle saved to {target}. Attach it to your bug report email."
            )

    def choose_workspace_root(self) -> None:
        """Choose and persist the workspace root from the Settings tab."""

        refusal = self._workspace_change_refusal()
        if refusal is not None:
            # Said before a folder is asked for: what is open keeps writing
            # into the workspace it was opened in, so a change now would
            # leave two workspaces in use at once.
            self._say_workspace_unchanged(refusal, "Workspace unchanged: images are open.")
            return
        current = str(self._session.workspace_root)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose CiliaSCOPE workspace folder",
            current,
        )
        if not chosen:
            return
        chosen_path = Path(chosen)
        sync_name = detect_sync_folder_name(chosen_path)
        if sync_name is not None:
            result = QMessageBox.warning(
                self,
                "Sync folder detected",
                f'"{sync_name}" can corrupt files CiliaSCOPE is writing. '
                "Use this folder anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if result != QMessageBox.Yes:
                return
        normalized = normalize_workspace_choice(chosen_path)
        if is_unconverted_ciliaml_workspace(normalized):
            # Not switched to at all: a working folder CiliaML wrote and that
            # was never converted cannot be used without writing into it
            # (opening, measuring and finalizing each rewrite records at its
            # root), and it is not written to. The workspace stays what it
            # was and the page says why.
            self._show_workspace_not_taken(normalized)
            return
        self.workspace_not_taken_label.setVisible(False)
        if normalized != chosen_path:
            self._show_redirect_message(
                f"Using {normalized} for CiliaSCOPE workspace data."
            )
        if not self._update_prefs(workspace_root=str(normalized), workspace_chosen=True):
            return
        self.refresh_workspace_root(normalized)
        self.workspace_chosen.emit()

    def refresh_model_cache_summary(self) -> None:
        info = cellpose_model_cache_info()
        self.model_cache_effective_row.line_edit.setText(str(info.path))
        self.model_cache_effective_row.line_edit.setToolTip(str(info.path))
        if info.exists:
            count = info.direct_file_count
            noun = "file" if count == 1 else "files"
            self.model_cache_status_label.setText(
                f"Cellpose: {count} {noun}, {human_size(info.direct_size_bytes)}"
            )
        else:
            self.model_cache_status_label.setText("No Cellpose models are stored yet.")

    def clear_cellpose_cache(self) -> None:
        target = resolve_cellpose_model_cache_dir()
        if not target.exists():
            if self._status is not None:
                self._status("The Cellpose model cache is already empty.")
            self.refresh_model_cache_summary()
            return
        result = QMessageBox.question(
            self,
            "Clear Cellpose cache",
            f"Delete cached Cellpose weights at {target}?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if result != QMessageBox.Yes:
            return
        try:
            shutil.rmtree(target)
        except OSError as exc:
            if self._status is not None:
                self._status(user_facing_failure("Clearing the Cellpose cache", exc))
            return
        self.refresh_model_cache_summary()
        if self._status is not None:
            self._status("Cellpose model cache cleared.")

    def _choose_output_folder(
        self,
        title: str,
        field_name: str,
        row: LabeledLineEditRow,
    ) -> None:
        current = row.line_edit.text().strip() or str(self._session.workspace_root)
        chosen = QFileDialog.getExistingDirectory(self, title, current)
        if not chosen:
            return
        self._submit_output_folder(field_name, row, chosen)

    def _submit_output_folder(
        self,
        field_name: str,
        row: LabeledLineEditRow,
        text: str,
    ) -> None:
        raw = text.strip()
        if not raw:
            if self._update_pref(field_name, None):
                row.line_edit.setText("")
            return
        normalized = self._normalize_output_folder(field_name, Path(raw))
        if normalized != Path(raw):
            noun = (
                "images saved for training"
                if field_name == "package_export_root_override"
                else "measurement exports"
            )
            self._show_redirect_message(f"Using {normalized} for CiliaSCOPE {noun}.")
        if self._update_pref(field_name, str(normalized)):
            row.line_edit.setText(str(normalized))

    def _normalize_output_folder(self, field_name: str, path: Path) -> Path:
        child_name = (
            "packages"
            if field_name == "package_export_root_override"
            else "exports"
        )
        return normalize_workspace_child_choice(path, child_name=child_name)

    def _show_workspace_not_taken(self, folder: Path) -> None:
        """Say under the Workspace row that ``folder`` was not taken, and why."""
        # A folder CiliaML wrote and that was never converted is not read.
        # The folder is on hover.
        self._say_workspace_unchanged(
            "That folder is from CiliaML, an older version, and can't be used. "
            "Choose another.",
            "Workspace unchanged: that folder was written by CiliaML.",
            detail=str(folder),
        )

    def _say_workspace_unchanged(self, sentence: str, footer: str, *, detail: str = "") -> None:
        """Show under the Workspace row why the workspace folder was not changed."""
        self.workspace_not_taken_label.setText(breakable(sentence))
        self.workspace_not_taken_label.setToolTip(detail)
        self.workspace_not_taken_label.setVisible(True)
        if self._status is not None:
            self._status(footer)

    def _show_redirect_message(self, message: str) -> None:
        QMessageBox.information(
            self,
            "CiliaSCOPE workspace folder",
            message,
        )

    def _set_leica_example_enabled(self, enabled: bool) -> None:
        disabled = set(self._prefs.disabled_builtin_filename_patterns)
        if enabled:
            disabled.discard(DEFAULT_FILENAME_PATTERNS[0][0])
        else:
            disabled.add(DEFAULT_FILENAME_PATTERNS[0][0])
        self._update_pref(
            "disabled_builtin_filename_patterns",
            frozenset(disabled),
        )

    def _set_allow_multiple_cilia_per_nucleus(self, enabled: bool) -> None:
        if self._update_pref(
            "allow_multiple_cilia_per_nucleus",
            bool(enabled),
        ):
            self._object_cardinality_changed(bool(enabled))

    def _update_pref(self, field_name: str, value: object) -> bool:
        return self._update_prefs(**{field_name: value})

    def _update_prefs(self, **values: object) -> bool:
        try:
            self._prefs = self._update_preferences(**values)
        except (OSError, RuntimeError, ValueError) as exc:
            # A corrupt preferences file raises PreferencesCorruptedError (a
            # RuntimeError subclass) when the existing values are read back
            # to merge the update; surface it rather than crashing the save.
            if self._status is not None:
                self._status(user_facing_failure("Settings save", exc))
            return False
        if self._status is not None:
            self._status("Settings saved.")
        return True
