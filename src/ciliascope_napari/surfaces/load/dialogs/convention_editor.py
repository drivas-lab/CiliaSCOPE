"""Dialog for editing user-defined channel naming conventions.

A convention says which stain each file holds from text in the file's
name. The editor lists one row per channel text: the text, how it is
matched, and the marker it names. When a folder is open it previews, from
the names alone, how the folder splits into images under the convention
as typed, so a user sees a missing or doubled channel before loading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    ChannelRule,
    convention_identity_key,
    convention_label,
    packaged_builtin_conventions,
    whole_part_rule,
    whole_part_text,
)
from ciliascope.io.source.convention_preview import (
    ConventionPreview,
    preview_convention,
)
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.theme_colors import banner_colors_for_theme

_RESERVED_CONVENTION_NAMES = frozenset(
    convention_identity_key(value)
    for c in packaged_builtin_conventions()
    for value in (c.name, convention_label(c))
    if value.strip()
)

MODE_WHOLE_PART = "whole_part"
MODE_ANYWHERE = "anywhere"
MODE_REGEX = "regex"
_MODES = (
    (MODE_WHOLE_PART, "Whole name part"),
    (MODE_ANYWHERE, "Anywhere in the name"),
    (MODE_REGEX, "Regular expression"),
)
_MODE_TOOLTIPS = {
    MODE_WHOLE_PART: (
        "Matches the text only between separators (- _ . or a space) or at "
        "the start or end of the name: c1 finds img_c1 but not img_c10."
    ),
    MODE_ANYWHERE: "Matches the text anywhere in the file name.",
    MODE_REGEX: "A Python regular expression searched in the file name.",
}

# The dialog returns this from exec_() when the user asks to assign one
# image's files by hand instead of defining a convention.
MANUAL_ASSIGNMENT_RESULT = 2

_EXPLANATION = (
    "The text in a file name that marks this marker; case is ignored, "
    "and c1 does not match c10."
)

# The marker entry a channel row offers for a channel whose stain differs
# from image to image. Its rule names the unknown stain, which groups the
# file into its image without reading a stain from the name.
STAIN_VARIES_LABEL = "Varies by image"
_STAIN_VARIES_TOOLTIP = (
    "The text marks a channel of each image, but its stain differs from image "
    "to image. The channel opens with its stain not identified; name it on "
    "the channel's row in each image."
)


def _bindable_markers() -> list[tuple[str, str]]:
    """Return ``(display_name, marker_id)`` for every bindable marker.

    Pulled from this machine's marker library, the built-in markers and
    those the user declared in Settings, so a declared marker appears
    without source edits. Non-bindable identities (``unknown-stain``) are
    excluded; consumer registries refuse them.
    """
    return [
        (entry.display_name, entry.marker_id)
        for entry in local_declared_markers().library
        if entry.bindable
    ]


@dataclass(frozen=True)
class ChannelRowSeed:
    """The initial content of one channel row."""

    text: str
    marker_id: str | None
    mode: str = MODE_WHOLE_PART


def _row_for_rule(rule: ChannelRule) -> tuple[str, str]:
    """The ``(text, mode)`` a stored rule shows in the editor."""
    text = whole_part_text(rule)
    if text is not None:
        return text, MODE_WHOLE_PART
    if rule.is_regex:
        return rule.pattern, MODE_REGEX
    return rule.pattern, MODE_ANYWHERE


class _ChannelRow:
    """One channel text, its match mode and its marker, with its widgets."""

    def __init__(
        self,
        parent: QWidget,
        markers: list[tuple[str, str]],
        seed: ChannelRowSeed,
        original: ChannelRule | None,
    ) -> None:
        self.original = original
        self._seed = seed
        self.text_edit = QLineEdit(seed.text, parent)
        self.text_edit.setPlaceholderText("e.g. dapi")
        self.mode_combo = QComboBox(parent)
        for mode, label in _MODES:
            self.mode_combo.addItem(label, mode)
            self.mode_combo.setItemData(
                self.mode_combo.count() - 1, _MODE_TOOLTIPS[mode], Qt.ToolTipRole
            )
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(seed.mode))
        self.marker_combo = QComboBox(parent)
        self.marker_combo.addItem("Choose a marker…", None)
        for display_name, marker_id in markers:
            self.marker_combo.addItem(display_name, marker_id)
        self.marker_combo.insertSeparator(self.marker_combo.count())
        self.marker_combo.addItem(STAIN_VARIES_LABEL, UNKNOWN_STAIN_MARKER_ID)
        self.marker_combo.setItemData(
            self.marker_combo.count() - 1, _STAIN_VARIES_TOOLTIP, Qt.ToolTipRole
        )
        if seed.marker_id is not None:
            index = self.marker_combo.findData(seed.marker_id)
            if index < 0:
                # A stored rule naming a marker the library no longer lists
                # keeps its marker rather than silently losing it.
                self.marker_combo.addItem(seed.marker_id, seed.marker_id)
                index = self.marker_combo.count() - 1
            self.marker_combo.setCurrentIndex(index)
        self.remove_button = set_button_role(QPushButton("Remove", parent), "secondary")
        self.remove_button.setToolTip("Remove this channel")
        self.error_label = QLabel("", parent)
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        self._sync_mode_tooltip()
        self.mode_combo.currentIndexChanged.connect(self._sync_mode_tooltip)
        # A row never squeezes below one readable line, and the match mode
        # is never cut: the dialog grows instead.
        self.mode_combo.setMinimumContentsLength(
            max(len(label) for _mode, label in _MODES)
        )
        self.mode_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        for widget in (
            self.text_edit,
            self.mode_combo,
            self.marker_combo,
            self.remove_button,
        ):
            widget.setMinimumHeight(widget.sizeHint().height())

    def _sync_mode_tooltip(self) -> None:
        self.mode_combo.setToolTip(_MODE_TOOLTIPS[self.mode])

    @property
    def text(self) -> str:
        return self.text_edit.text()

    @property
    def mode(self) -> str:
        return self.mode_combo.currentData()

    @property
    def marker_id(self) -> str | None:
        return self.marker_combo.currentData()

    def widgets(self) -> tuple[QWidget, ...]:
        return (
            self.text_edit,
            self.mode_combo,
            self.marker_combo,
            self.remove_button,
            self.error_label,
        )

    def problem(self) -> str | None:
        """Why this row cannot become a rule, or ``None``."""
        if not self.text.strip():
            return "Enter the text that marks this channel."
        if self.marker_id is None:
            return f"Choose the marker that “{self.text.strip()}” marks."
        if self.mode == MODE_WHOLE_PART and not self.text.strip("-_. "):
            return "The text cannot be only separators."
        if self.mode == MODE_REGEX:
            try:
                re.compile(self.text)
            except re.error as err:
                return f"Not a valid regular expression: {err.msg}."
        return None

    def to_rule(self) -> ChannelRule | None:
        if self.problem() is not None:
            return None
        if (
            self.original is not None
            and self.text == self._seed.text
            and self.mode == self._seed.mode
            and self.marker_id == self._seed.marker_id
        ):
            # An untouched row keeps the stored rule byte for byte.
            return self.original
        marker_id = self.marker_id
        assert marker_id is not None
        if self.mode == MODE_WHOLE_PART:
            return whole_part_rule(marker_id, self.text)
        if self.mode == MODE_REGEX:
            return ChannelRule(marker_id=marker_id, pattern=self.text, is_regex=True)
        return ChannelRule(marker_id=marker_id, pattern=self.text.strip())


class _ConventionForm(QWidget):
    """Editor for one convention: its name and its channel rows."""

    changed = Signal()

    def __init__(
        self,
        convention: ChannelConvention,
        seeds: tuple[ChannelRowSeed, ...] | None = None,
        theme_name: str = "dark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._original = convention
        self._markers = _bindable_markers()
        self._theme_name = theme_name
        self.rows: list[_ChannelRow] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        name_row = QHBoxLayout()
        name_label = QLabel("Name", self)
        self.name_edit = QLineEdit(convention.name, self)
        self.name_edit.setPlaceholderText("e.g. Lab widefield export")
        name_tip = "The name this convention has in the Load images tab's Convention list."
        name_label.setToolTip(name_tip)
        self.name_edit.setToolTip(name_tip)
        name_label.setBuddy(self.name_edit)
        name_row.addWidget(name_label)
        name_row.addWidget(self.name_edit, 1)
        layout.addLayout(name_row)

        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(4)
        for column, heading in enumerate(("Text in file name", "Match", "Marker")):
            heading_label = QLabel(heading, self)
            if column == 0:
                # How a file name's text is matched is told where the text
                # is entered.
                heading_label.setToolTip(_EXPLANATION)
            self._grid.addWidget(heading_label, 0, column)
        self._grid.setColumnStretch(0, 4)
        self._grid.setColumnStretch(1, 0)
        self._grid.setColumnStretch(2, 3)
        layout.addLayout(self._grid)

        self.add_row_button = set_button_role(
            QPushButton("Add channel", self), "secondary"
        )
        self.add_row_button.clicked.connect(lambda: self.add_row(ChannelRowSeed("", None)))
        add_row = QHBoxLayout()
        add_row.addWidget(self.add_row_button)
        add_row.addStretch(1)
        layout.addLayout(add_row)

        if seeds is None:
            for rule in convention.rules:
                text, mode = _row_for_rule(rule)
                self.add_row(ChannelRowSeed(text, rule.marker_id, mode), original=rule)
        else:
            for seed in seeds:
                self.add_row(seed)
        if not self.rows:
            self.add_row(ChannelRowSeed("", None))
        self.name_edit.textChanged.connect(lambda _text: self.changed.emit())

    def add_row(
        self, seed: ChannelRowSeed, original: ChannelRule | None = None
    ) -> _ChannelRow:
        row = _ChannelRow(self, self._markers, seed, original)
        row.error_label.setStyleSheet(
            f"color: {banner_colors_for_theme(self._theme_name).error_text};"
        )
        row.text_edit.textChanged.connect(lambda _text: self._on_row_edited())
        row.mode_combo.currentIndexChanged.connect(lambda _i: self._on_row_edited())
        row.marker_combo.currentIndexChanged.connect(lambda _i: self._on_row_edited())
        row.remove_button.clicked.connect(lambda: self.remove_row(row))
        self.rows.append(row)
        self._relayout_rows()
        self._on_row_edited()
        return row

    def remove_row(self, row: _ChannelRow) -> None:
        if row not in self.rows:
            return
        self.rows.remove(row)
        for widget in row.widgets():
            self._grid.removeWidget(widget)
            widget.deleteLater()
        self._relayout_rows()
        self._on_row_edited()

    def _relayout_rows(self) -> None:
        for index, row in enumerate(self.rows):
            grid_row = 1 + 2 * index
            self._grid.addWidget(row.text_edit, grid_row, 0)
            self._grid.addWidget(row.mode_combo, grid_row, 1)
            self._grid.addWidget(row.marker_combo, grid_row, 2)
            self._grid.addWidget(row.remove_button, grid_row, 3)
            self._grid.addWidget(row.error_label, grid_row + 1, 0, 1, 4)

    def _on_row_edited(self) -> None:
        for row in self.rows:
            problem = row.problem()
            # A blank row the user has not filled yet is not an error to
            # shout about; it is reported once, in the dialog's summary.
            visible = problem is not None and bool(row.text.strip())
            row.error_label.setText(problem or "")
            row.error_label.setVisible(visible)
        self.changed.emit()

    def row_problems(self) -> list[str]:
        return [problem for row in self.rows if (problem := row.problem())]

    def rules(self) -> tuple[ChannelRule, ...]:
        """The rules of every row that forms one, in row order."""
        return tuple(rule for row in self.rows if (rule := row.to_rule()) is not None)

    def to_convention(self) -> ChannelConvention | None:
        """The convention as typed, keeping every field the form does not show.

        Separator, sibling pattern, ignore patterns, default markers and
        vendor are carried over from the convention being edited.
        """
        name = self.name_edit.text().strip()
        if not name:
            return None
        original = self._original
        display_name = (
            original.display_name if name == original.name else name
        )
        return replace(
            original, name=name, display_name=display_name, rules=self.rules()
        )


class _PreviewPanel(QWidget):
    """How the selected convention splits the open folder into images."""

    def __init__(
        self,
        filenames: tuple[str, ...] | None,
        theme_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._filenames = filenames
        self._markers = dict(
            (marker_id, display) for display, marker_id in _bindable_markers()
        )
        self._problem_color = banner_colors_for_theme(theme_name).error_text
        self.preview: ConventionPreview | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.summary_label = QLabel("", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.table = QTableWidget(0, 0, self)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        self.unmatched_label = QLabel("", self)
        self.unmatched_label.setWordWrap(True)
        layout.addWidget(self.unmatched_label)
        layout.addStretch(1)
        if filenames is None:
            self.summary_label.setText("No run is open.")
            self.table.setVisible(False)
            self.unmatched_label.setVisible(False)

    def show_convention(
        self, convention: ChannelConvention | None, incomplete_rows: int = 0
    ) -> None:
        if self._filenames is None:
            return
        if convention is None or not convention.rules:
            self.preview = None
            self.summary_label.setText(
                "Enter a channel text and its marker to see the images."
            )
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.unmatched_label.setText("")
            return
        preview = preview_convention(self._filenames, convention)
        self.preview = preview
        summary = _summary_sentence(preview)
        if incomplete_rows:
            summary = (
                f"Leaving out {_plural(incomplete_rows, 'row')} still to fix: "
                + summary[0].lower()
                + summary[1:]
            )
        self.summary_label.setText(summary)
        columns = _preview_columns(convention, preview)
        self.table.clear()
        self.table.setColumnCount(1 + len(columns))
        self.table.setHorizontalHeaderLabels(
            [
                "Image",
                *(
                    f"{preview.open_channels[key]} (stain varies)"
                    if is_open
                    else self._markers.get(key, key)
                    for is_open, key in columns
                ),
            ]
        )
        self.table.setRowCount(len(preview.images))
        for row, image in enumerate(preview.images):
            name_item = QTableWidgetItem(image.name or "(one image)")
            name_item.setToolTip(image.name)
            self.table.setItem(row, 0, name_item)
            cells = [
                list(image.open_files[key][1])
                if is_open
                else [name for name, m in image.files if m == key]
                for is_open, key in columns
            ]
            for column, files in enumerate(cells, start=1):
                if not files:
                    item = QTableWidgetItem("missing")
                    item.setForeground(_qcolor(self._problem_color))
                elif len(files) > 1:
                    item = QTableWidgetItem(f"{len(files)} files")
                    item.setForeground(_qcolor(self._problem_color))
                else:
                    item = QTableWidgetItem(files[0])
                item.setToolTip(
                    some_names(files, shown=TOOLTIP_NAMES_SHOWN, separator="\n")
                    or "No file carries this channel."
                )
                self.table.setItem(row, column, item)
        self._fit_table_height()
        notes = []
        if any(image.repeated_markers for image in preview.images):
            notes.append(
                "When two files of an image match one marker, the second loads "
                "with no marker."
            )
        leftovers = preview.unmatched
        if leftovers:
            notes.append(f"Not loaded, no text matches: {some_names(leftovers)}.")
        self.unmatched_label.setText(" ".join(notes))
        self.unmatched_label.setToolTip(some_names(leftovers, shown=TOOLTIP_NAMES_SHOWN, separator="\n"))

    def _fit_table_height(self) -> None:
        """Size the table to its rows, up to eight, so notes sit beneath it."""
        header = self.table.horizontalHeader().sizeHint().height()
        rows = sum(
            self.table.rowHeight(row) for row in range(min(self.table.rowCount(), 8))
        )
        self.table.setFixedHeight(header + rows + 2 * self.table.frameWidth() + 2)


def _preview_columns(
    convention: ChannelConvention, preview: ConventionPreview
) -> list[tuple[bool, str | int]]:
    """The preview's channel columns in rule order, each once.

    A column is ``(False, marker_id)`` for a stain the rules name and
    ``(True, index)`` for a channel whose stain varies by image, ``index``
    being its place in :attr:`ConventionPreview.open_rules`.
    """
    columns: list[tuple[bool, str | int]] = []
    for rule in convention.rules:
        column = (
            (False, rule.marker_id)
            if rule.names_stain
            else (True, preview.open_rules.index(rule))
        )
        if column not in columns:
            columns.append(column)
    return columns


def _qcolor(color: str):
    from qtpy.QtGui import QColor

    return QColor(color)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _summary_sentence(preview: ConventionPreview) -> str:
    """The preview in one line: images, channels, and files left over."""
    images = len(preview.images)
    if images == 0:
        text = "No images: no file name contains a channel text."
    else:
        text = _plural(images, "image")
        missing = sum(
            1
            for image in preview.images
            if image.missing_markers or image.missing_open_channels
        )
        doubled = sum(
            1
            for image in preview.images
            if image.repeated_markers or image.repeated_open_channels
        )
        channels = len(preview.expected_markers) + len(preview.open_channels)
        if missing == 0 and doubled == 0:
            text += f", {_plural(channels, 'channel')} each"
        if missing:
            text += f", {missing} missing a channel"
        if doubled:
            text += f", {doubled} with two files for one channel"
    if preview.unmatched:
        text += f"; {_plural(len(preview.unmatched), 'file')} not matched"
    if preview.ignored:
        text += f"; {_plural(len(preview.ignored), 'file')} ignored"
    return text + "."


class ConventionEditorDialog(QDialog):
    """Modal dialog for managing user-defined channel conventions.

    In addition to user-defined conventions, this dialog shows a
    "Built-in conventions" section where each built-in can be toggled
    on or off. Unchecking a built-in adds its name to
    ``disabled_builtin_conventions`` in user preferences; re-checking
    removes it. The resulting disabled set is returned via
    :meth:`result_disabled_builtins`.

    ``preview_filenames`` are the file names of the open folder; when given,
    the selected convention is previewed on them on every edit.
    ``initial_selection`` names the convention selected when the dialog
    opens. ``seed_rows`` replaces the selected convention's rows with
    guessed ones, for a convention being defined from a folder no
    convention reads. ``offer_manual_assignment`` adds a button that closes
    the dialog with :data:`MANUAL_ASSIGNMENT_RESULT`.
    """

    def __init__(
        self,
        user_conventions: list[ChannelConvention],
        disabled_builtin_names: frozenset[str] | None = None,
        unavailable_builtin_names: frozenset[str] | None = None,
        reserved_convention_names: frozenset[str] | None = None,
        parent: QWidget | None = None,
        *,
        preview_filenames: tuple[str, ...] | None = None,
        initial_selection: str | None = None,
        seed_rows: tuple[ChannelRowSeed, ...] | None = None,
        offer_manual_assignment: bool = False,
        theme_name: str = "dark",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("File naming")
        self.setMinimumWidth(720)
        self._conventions = list(user_conventions)
        self._active_row: int = -1
        self._theme_name = theme_name
        self._preview_filenames = (
            tuple(preview_filenames) if preview_filenames is not None else None
        )
        self._seed_rows = seed_rows
        self._seed_name = initial_selection if seed_rows is not None else None
        self._selected: ChannelConvention | None = None
        self._reserved_convention_names = _RESERVED_CONVENTION_NAMES | frozenset(
            convention_identity_key(name)
            for name in (reserved_convention_names or frozenset())
            if name.strip()
        )
        # Checkboxes for built-in conventions: mapping name → QCheckBox
        self._builtin_checkboxes: dict[str, QCheckBox] = {}
        self._initial_disabled = frozenset(disabled_builtin_names or frozenset())
        self._unavailable_builtin_names = frozenset(
            unavailable_builtin_names or frozenset()
        )
        self._build_ui(offer_manual_assignment)
        self._refresh_list()
        start = 0
        if initial_selection is not None:
            for index, convention in enumerate(self._conventions):
                if convention.name == initial_selection:
                    start = index
                    break
        if self._conventions:
            self.convention_list.setCurrentRow(start)
        else:
            self._on_selection_changed()

    def _build_ui(self, offer_manual_assignment: bool) -> None:
        outer = QVBoxLayout(self)

        # ---- User-defined conventions section ----------------------------
        userdefined_group = QGroupBox("Your file namings", self)
        layout = QHBoxLayout(userdefined_group)

        left = QVBoxLayout()
        self.convention_list = QListWidget(userdefined_group)
        self.convention_list.setMaximumWidth(180)
        self.convention_list.currentRowChanged.connect(self._on_selection_changed)
        button_row = QHBoxLayout()
        self.add_button = set_button_role(
            QPushButton("New", userdefined_group), "secondary"
        )
        self.add_button.setToolTip("Define a new file naming")
        self.add_button.clicked.connect(self._add_convention)
        self.remove_button = set_button_role(
            QPushButton("Delete", userdefined_group), "destructive"
        )
        self.remove_button.setToolTip("Delete the selected file naming")
        self.remove_button.clicked.connect(self._remove_convention)
        button_row.addWidget(self.add_button)
        button_row.addWidget(self.remove_button)
        left.addLayout(button_row)
        left.addWidget(self.convention_list, 1)
        layout.addLayout(left)

        right = QVBoxLayout()
        self._form_container = QVBoxLayout()
        self._current_form: _ConventionForm | None = None
        right.addLayout(self._form_container)
        self.empty_label = QLabel(
            "No file namings of your own yet.",
            userdefined_group,
        )
        self.empty_label.setWordWrap(True)
        right.addWidget(self.empty_label)
        right.addStretch(1)
        layout.addLayout(right, 1)
        outer.addWidget(userdefined_group)

        # ---- Preview of the open folder ----------------------------------
        preview_group = QGroupBox("Open folder", self)
        preview_layout = QVBoxLayout(preview_group)
        self.preview_panel = _PreviewPanel(
            self._preview_filenames, self._theme_name, preview_group
        )
        preview_layout.addWidget(self.preview_panel)
        outer.addWidget(preview_group, 1)

        # ---- Built-in conventions section --------------------------------
        builtin_group = QGroupBox("Built-in file namings", self)
        builtin_layout = QVBoxLayout(builtin_group)
        builtin_grid = QGridLayout()
        builtin_grid.setHorizontalSpacing(12)
        builtin_layout.addLayout(builtin_grid)
        for index, conv in enumerate(packaged_builtin_conventions()):
            cb = QCheckBox(convention_label(conv), builtin_group)
            unavailable = conv.name in self._unavailable_builtin_names
            cb.setChecked(conv.name not in self._initial_disabled and not unavailable)
            if unavailable:
                cb.setEnabled(False)
                cb.setToolTip("Not available in this installation.")
            self._builtin_checkboxes[conv.name] = cb
            builtin_grid.addWidget(cb, index // 2, index % 2)
        outer.addWidget(builtin_group)
        builtin_group.setVisible(not offer_manual_assignment)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.button_box = buttons
        buttons.button(QDialogButtonBox.Ok).setText(
            "Save and load folder" if offer_manual_assignment else "Save"
        )
        self.manual_button: QPushButton | None = None
        if offer_manual_assignment:
            self.manual_button = set_button_role(
                QPushButton("Assign files by hand…", self), "secondary"
            )
            self.manual_button.setToolTip(
                "Choose each file's marker; the folder's files open as one image."
            )
            buttons.addButton(self.manual_button, QDialogButtonBox.ActionRole)
            self.manual_button.clicked.connect(
                lambda: self.done(MANUAL_ASSIGNMENT_RESULT)
            )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        self.validation_label = QLabel("", self)
        self.validation_label.setWordWrap(True)
        self.validation_label.setStyleSheet(
            f"color: {banner_colors_for_theme(self._theme_name).error_text};"
        )
        outer.addWidget(self.validation_label)
        outer.addWidget(self.button_box)

    def _refresh_list(self) -> None:
        self.convention_list.blockSignals(True)
        self.convention_list.clear()
        for conv in self._conventions:
            self.convention_list.addItem(convention_label(conv))
        self.convention_list.blockSignals(False)

    def _on_selection_changed(self) -> None:
        # Save the outgoing form to the *previous* row, not the
        # already-updated currentRow(). currentRowChanged fires after
        # the selection has moved, so currentRow() returns the new row.
        self._save_form_to_row(self._active_row)
        self._remove_current_form()
        new_row = self.convention_list.currentRow()
        self._active_row = new_row
        if 0 <= new_row < len(self._conventions):
            convention = self._conventions[new_row]
            seeds = None
            if self._seed_rows is not None and convention.name == self._seed_name:
                seeds = self._seed_rows
                self._seed_rows = None
            form = _ConventionForm(convention, seeds, self._theme_name, self)
            form.changed.connect(self._on_form_changed)
            self._form_container.addWidget(form)
            self._current_form = form
        self.remove_button.setEnabled(0 <= new_row < len(self._conventions))
        self.empty_label.setVisible(not self._conventions)
        self._on_form_changed()

    def _on_form_changed(self) -> None:
        self._refresh_validation()
        form = self._current_form
        self.preview_panel.show_convention(
            None if form is None else form.to_convention(),
            0 if form is None else len(form.row_problems()),
        )
        if form is not None and 0 <= self._active_row < len(self._conventions):
            item = self.convention_list.item(self._active_row)
            name = form.name_edit.text().strip()
            if item is not None and name:
                item.setText(name)

    def _remove_current_form(self) -> None:
        if self._current_form is not None:
            self._form_container.removeWidget(self._current_form)
            self._current_form.deleteLater()
            self._current_form = None

    def _save_form_to_row(self, row: int) -> None:
        if self._current_form is not None and 0 <= row < len(self._conventions):
            conv = self._current_form.to_convention()
            if conv is not None:
                self._conventions[row] = conv

    def _add_convention(self) -> None:
        self._save_form_to_row(self._active_row)
        taken = {convention_identity_key(c.name) for c in self._conventions}
        name = "New convention"
        suffix = 2
        while convention_identity_key(name) in taken:
            name = f"New convention {suffix}"
            suffix += 1
        self._conventions.append(ChannelConvention(name=name))
        self._refresh_list()
        self.convention_list.setCurrentRow(len(self._conventions) - 1)

    def _remove_convention(self) -> None:
        row = self.convention_list.currentRow()
        if 0 <= row < len(self._conventions):
            # Tear down form before mutating the list so the stale
            # widget is gone even when removing the last convention.
            self._remove_current_form()
            self._active_row = -1
            del self._conventions[row]
            self._refresh_list()
            if self._conventions:
                self.convention_list.setCurrentRow(
                    min(row, len(self._conventions) - 1)
                )
            else:
                self._on_selection_changed()
        self._refresh_validation()

    def _on_accept(self) -> None:
        self._save_form_to_row(self._active_row)
        if not self._refresh_validation():
            return
        if 0 <= self._active_row < len(self._conventions):
            self._selected = self._conventions[self._active_row]
        self.accept()

    def _refresh_validation(self) -> bool:
        valid, message = self._validation_state()
        ok_button = self.button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setEnabled(valid)
        self.validation_label.setText(message)
        return valid

    def _validation_state(self) -> tuple[bool, str]:
        candidates = list(self._conventions)
        if self._current_form is not None and 0 <= self._active_row < len(candidates):
            current = self._current_form.to_convention()
            if current is None:
                return False, "Name the convention before saving it."
            problems = self._current_form.row_problems()
            if problems:
                if len(problems) == 1:
                    return False, problems[0]
                return False, f"Fix the {len(problems)} rows marked in red."
            candidates[self._active_row] = current
        if not candidates:
            return True, ""
        names: set[str] = set()
        for convention in candidates:
            name = convention.name.strip()
            if not name:
                return False, "Name every convention before saving."
            folded = convention_identity_key(name)
            if folded in self._reserved_convention_names:
                return False, f"{name} is reserved for an active convention."
            if folded in names:
                return False, "Convention names must be unique."
            names.add(folded)
            if not convention.rules:
                return False, f"Add at least one channel to {name} before saving."
        return True, ""

    def result_conventions(self) -> list[ChannelConvention]:
        return list(self._conventions)

    def result_selected_convention(self) -> ChannelConvention | None:
        """The convention selected when OK was pressed, else ``None``."""
        return self._selected

    def result_disabled_builtins(self) -> frozenset[str]:
        """Return the names of built-in conventions the annotator disabled."""
        disabled: set[str] = set()
        for name, cb in self._builtin_checkboxes.items():
            if name in self._unavailable_builtin_names:
                if name in self._initial_disabled:
                    disabled.add(name)
                continue
            if not cb.isChecked():
                disabled.add(name)
        return frozenset(disabled)
