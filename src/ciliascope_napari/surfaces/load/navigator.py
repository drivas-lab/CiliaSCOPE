"""FOV navigation behavior for the sample-loader section."""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.source.folder_survey import (
    FolderSurvey,
    field_source_folder,
    group_tag_for_field,
    grouping_level_names,
)
from ciliascope.name_lists import some_names
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_status_tier,
)
from ciliascope_napari.shared.chrome.elided_line import ElidedLine


class _ClickableWarningLabel(QLabel):
    """Small status label that opens details on click."""

    clicked = Signal()

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.set_click_affordance(True)

    def set_click_affordance(self, enabled: bool) -> None:
        """Underline and hand cursor only when a click opens something.

        A warning with nothing behind it reads as plain text, so the user
        is never invited to click a line that cannot answer.
        """

        self.setCursor(Qt.PointingHandCursor if enabled else Qt.ArrowCursor)
        font = self.font()
        font.setUnderline(enabled)
        self.setFont(font)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            event.accept()
            self.clicked.emit()
            return
        super().mousePressEvent(event)


class SampleLoaderNavigatorMixin:
    def _on_fov_switch_requested(self, index: int) -> None:
        """Fallback FOV switch when no widget-level guard is connected."""
        if self._fov_switch_has_external_handler:
            return
        outcome = self._sample_change_guard(
            "switch FOV",
            lambda: self._load_fov_after_guard(index),
        )
        if outcome == "proceed":
            self._load_fov_after_guard(index)

    def _load_fov_after_guard(self, index: int) -> None:
        if not self._load_fov_at_index(index):
            self._update_nav_button_states()
    def _load_fov_at_index(self, index: int) -> bool:
        """Load a specific FOV from the stored survey."""
        return self._sample_loader_controller.load_fov_at_index(index)
    def _fov_navigator_visible(self) -> bool:
        return hasattr(self, "_navigator_group") and not self._navigator_group.isHidden()
    def _show_fov_navigator(self, survey: FolderSurvey) -> None:
        if not hasattr(self, "_navigator_group"):
            self._build_navigator_widgets()
        self._folder_survey = survey
        self.show_opened_groups()
        self._fov_combo.clear()
        for i, group in enumerate(survey.fov_groups):
            self._fov_combo.addItem(
                f"{group.prefix} ({group.channel_count} ch)", i
            )
        # The folder that is open, with how many images it holds and, for a
        # tree, across how many folders: the header names the run and counts
        # its images, but not where they are on disk.
        field_count = len(survey.fov_groups)
        folder_count = len({field_source_folder(g) for g in survey.fov_groups})
        image_word = "image" if field_count == 1 else "images"
        count = f"{field_count} {image_word}"
        if folder_count > 1:
            count += f" in {folder_count} folders"
        self._fov_count_label.set_full_text(str(survey.folder), kept=f"{count} · ")
        self._populate_group_level_combo(survey)
        if survey.unmatched:
            count = len(survey.unmatched)
            file_word = "file" if count == 1 else "files"
            self._unmatched_link.setText(
                f"{count} {file_word} left out (names not recognised)"
            )
            self._unmatched_link.setVisible(True)
        else:
            self._unmatched_link.setVisible(False)
        # The plan for the new survey arrives after the load settles.
        self.set_skip_report("", [])
        self._navigator_group.setVisible(True)
        self._update_nav_button_states()

    def set_skip_report(self, summary: str, lines: list[str]) -> None:
        """Show the folder plan's count-first skip line, or hide it when clean."""

        if not hasattr(self, "_skip_report_link"):
            # A lone image has no folder navigator; its own pixel-size
            # controls already say when it cannot be measured.
            return
        self._skip_report_lines = list(lines)
        self._skip_report_link.setText(summary)
        # A planning refusal has no per-field list: it shows as a plain
        # warning, not as a link that opens nothing.
        self._skip_report_link.set_click_affordance(bool(lines))
        self._skip_report_link.setToolTip(
            "Show which images cannot be measured, and why." if lines else ""
        )
        self._skip_report_link.setVisible(bool(summary))

    def _show_skip_report(self) -> None:
        if not self._skip_report_lines:
            return
        skipped_fields_dialog(self, self._skip_report_lines).show()

    def _hide_fov_navigator(self) -> None:
        if hasattr(self, "_navigator_group"):
            self._navigator_group.setVisible(False)
        self._folder_survey = None
        self._group_tag_level = None

    def _populate_group_level_combo(self, survey: FolderSurvey) -> None:
        levels = grouping_level_names(survey.folder, survey)
        self._group_tag_level = None
        combo = self._group_level_combo
        combo.blockSignals(True)
        combo.clear()
        if not levels:
            combo.blockSignals(False)
            self._group_level_row_widget.setVisible(False)
            return
        combo.addItem("None, enter by hand", -1)
        for depth, names in enumerate(levels):
            combo.addItem(f"Folders {some_names(names)}", depth)
        combo.setCurrentIndex(0)
        combo.blockSignals(False)
        self._group_level_row_widget.setVisible(True)

    def _on_group_level_changed(self, _combo_index: int) -> None:
        data = self._group_level_combo.currentData()
        self._group_tag_level = None if data in (None, -1) else int(data)
        tag = self._current_grouping_tag()
        if tag is not None and hasattr(self, "apply_grouping_tag"):
            self.apply_grouping_tag(tag)

    def _current_grouping_tag(self) -> str | None:
        """The group tag for the current field at the chosen folder level."""
        survey = getattr(self, "_folder_survey", None)
        level = getattr(self, "_group_tag_level", None)
        if survey is None or level is None:
            return None
        index = self._fov_index
        if not (0 <= index < len(survey.fov_groups)):
            return None
        return group_tag_for_field(survey.folder, survey.fov_groups[index], level)
    def _build_navigator_widgets(self) -> None:
        self._navigator_group = QWidget(self)
        allow_narrow_width(self._navigator_group)
        nav_layout = QVBoxLayout(self._navigator_group)
        nav_layout.setContentsMargins(0, 4, 0, 4)
        nav_layout.setSpacing(4)

        self._fov_count_label = ElidedLine("", self._navigator_group)
        allow_narrow_width(self._fov_count_label)
        nav_layout.addWidget(self._fov_count_label)

        # Which nesting folder level names the group each field belongs to. The
        # tree may be slide / condition / replicate deep; the user says which of
        # those folders is the condition rather than the tool guessing the
        # immediate parent. Hidden when the load is a single flat folder. The
        # label sits on its own line above the combo (the "Convention" pattern)
        # so it stays legible at the dock's narrow width rather than collapsing.
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.setSpacing(2)
        self._group_level_label = QLabel(
            "Condition from folder names", self._navigator_group
        )
        allow_narrow_width(self._group_level_label)
        self._group_level_combo = DockComboBox(self._navigator_group)
        self._group_level_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(self._group_level_combo)
        self._group_level_combo.setToolTip(
            "Pick the folders whose names are the conditions (for example "
            "control and treated). Choose None to enter conditions by hand."
        )
        self._group_level_combo.currentIndexChanged.connect(
            self._on_group_level_changed
        )
        group_layout.addWidget(self._group_level_label)
        group_layout.addWidget(self._group_level_combo)
        self._group_level_row_widget = QWidget(self._navigator_group)
        self._group_level_row_widget.setLayout(group_layout)
        allow_narrow_width(self._group_level_row_widget)
        self._group_level_row_widget.setVisible(False)
        nav_layout.addWidget(self._group_level_row_widget)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        self._prev_button = set_button_role(
            QPushButton("< Prev", self._navigator_group), "secondary"
        )
        self._prev_button.clicked.connect(self._navigate_prev)
        self._prev_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._fov_combo = DockComboBox(self._navigator_group)
        self._fov_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(self._fov_combo)
        self._fov_combo.currentIndexChanged.connect(self._on_fov_combo_changed)
        self._next_button = set_button_role(
            QPushButton("Next >", self._navigator_group), "secondary"
        )
        self._next_button.clicked.connect(self._navigate_next)
        self._next_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        controls.addWidget(self._prev_button)
        controls.addWidget(self._fov_combo, 1)
        controls.addWidget(self._next_button)
        nav_layout.addLayout(controls)

        self._unmatched_link = set_status_tier(
            _ClickableWarningLabel("", self._navigator_group), "warning"
        )
        # Wraps like the skip line below it; the count sentence is wider
        # than the page at the dock's narrow width.
        self._unmatched_link.setWordWrap(True)
        self._unmatched_link.setToolTip("Show the files whose names the file naming does not read.")
        self._unmatched_link.clicked.connect(self._show_unmatched_files)
        self._unmatched_link.setVisible(False)
        allow_narrow_width(self._unmatched_link)
        nav_layout.addWidget(self._unmatched_link)

        # Fields the folder plan declines (no pixel size, a missing channel),
        # counted here; the per-field list opens on click.
        self._skip_report_link = set_status_tier(
            _ClickableWarningLabel("", self._navigator_group), "warning"
        )
        self._skip_report_link.setWordWrap(True)
        self._skip_report_link.clicked.connect(self._show_skip_report)
        self._skip_report_link.setVisible(False)
        self._skip_report_lines: list[str] = []
        allow_narrow_width(self._skip_report_link)
        nav_layout.addWidget(self._skip_report_link)

        self._navigator_group.setVisible(False)
        # Insert before the status label in the Source layout.
        parent_layout = self.error_label.parentWidget().layout()
        idx = parent_layout.indexOf(self.error_label)
        parent_layout.insertWidget(idx, self._navigator_group)

    def _navigate_next(self) -> None:
        if self._folder_survey is None:
            return
        new_index = self._fov_index + 1
        if new_index >= len(self._folder_survey.fov_groups):
            return
        self.fov_switch_requested.emit(new_index)
    def _navigate_prev(self) -> None:
        if self._folder_survey is None:
            return
        new_index = self._fov_index - 1
        if new_index < 0:
            return
        self.fov_switch_requested.emit(new_index)
    def _on_fov_combo_changed(self, index: int) -> None:
        if self._folder_survey is None or index < 0:
            return
        if index == self._fov_index:
            return
        self.fov_switch_requested.emit(index)
    def _update_nav_button_states(self) -> None:
        if not hasattr(self, "_prev_button"):
            return
        if self._folder_survey is None:
            return
        self._prev_button.setEnabled(self._fov_index > 0)
        self._next_button.setEnabled(
            self._fov_index < len(self._folder_survey.fov_groups) - 1
        )
        self._fov_combo.blockSignals(True)
        self._fov_combo.setCurrentIndex(self._fov_index)
        self._fov_combo.blockSignals(False)
    def _fov_count(self) -> int:
        if self._folder_survey is None:
            return 0
        return len(self._folder_survey.fov_groups)
    def _current_fov_index(self) -> int:
        return self._fov_index
    def _unmatched_warning_visible(self) -> bool:
        return (
            hasattr(self, "_unmatched_link")
            and not self._unmatched_link.isHidden()
        )

    def _show_unmatched_files(self) -> None:
        survey = self._folder_survey
        if survey is None or not survey.unmatched:
            return
        unmatched_files_box(
            self, [_name_in_folder(path, survey.folder) for path in survey.unmatched]
        ).exec_()


def _name_in_folder(path: Path, folder: Path) -> str:
    """A file's path under the opened folder, so files in subfolders can be told apart."""

    try:
        return Path(path).relative_to(folder).as_posix()
    except ValueError:
        return Path(path).name


def skipped_fields_dialog(parent, lines: list[str]) -> QDialog:
    """The full per-field skip list behind a count-first summary."""

    dialog = QDialog(parent)
    # Non-modal; deleted on close so repeated clicks do not accumulate
    # hidden dialogs for the host's lifetime.
    dialog.setAttribute(Qt.WA_DeleteOnClose, True)
    dialog.setWindowTitle("Images that cannot be measured")
    layout = QVBoxLayout(dialog)
    view = QPlainTextEdit(dialog)
    view.setReadOnly(True)
    view.setPlainText("\n".join(lines))
    layout.addWidget(view)
    dialog.resize(420, 300)
    return dialog


def unmatched_files_box(parent, names: list[str]) -> QMessageBox:
    """The report of files a naming convention did not classify.

    Leads with the count and the first few names; the full list sits
    behind the box's details button.
    """

    count = len(names)
    noun = "file" if count == 1 else "files"
    box = QMessageBox(parent)
    box.setWindowTitle("Files left out")
    box.setText(
        f"{count} {noun} left out: the file naming does not read their names.\n"
        f"First: {some_names(names)}"
    )
    box.setDetailedText("\n".join(names))
    return box
