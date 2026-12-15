"""Dialogs for channel-convention selection and manual role assignment.

Two dialogs support the Load-tab auto-detection flow:

- :class:`MultipleConventionsDialog`: shown when the active conventions
  read the folder in more than one way, or none reads every file of it;
  the annotator picks one (or chooses manual assignment).

- :class:`ManualChannelRolesDialog`: the annotator assigns a marker to
  each file of one image by hand. Reached from the convention editor's
  "Assign files by hand instead" when no convention matches, and from
  "Correct channel identities" for the open image. Defining a convention
  that reads a whole folder is the convention editor's job.
"""

from __future__ import annotations


from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    convention_label,
)
from ciliascope.io.source.convention_detection import (
    ConventionReading,
    FolderConventionReadings,
)
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role


def _bindable_markers() -> list[tuple[str, str]]:
    """Return ``(display_name, marker_id)`` for every bindable marker.

    The display name carries the human-facing capitalization and Greek
    glyphs (``DAPI``, ``Acetylated α-tubulin``); the marker_id is the
    canonical lowercase-kebab identity bound into conventions and
    sample packages. The dialogs show the display name and carry the
    marker_id as item data, matching the Load-tab channel rows. The
    markers are this machine's: the built-in ones and those the user
    declared in Settings, since a convention belongs to the folder, not to
    one opened package.
    """
    return [
        (entry.display_name, entry.marker_id)
        for entry in local_declared_markers().library
        if entry.bindable
    ]


# ---- MultipleConventionsDialog -----------------------------------------------


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def reading_description(reading: ConventionReading) -> str:
    """Two lines saying what a convention makes of the folder.

    The first names the convention and then every file it leaves out of the
    load, every file that repeats a channel another file of the same image
    already holds, and every channel it loads without a marker, so a reading
    that drops files says so before it is chosen. The second gives the
    images it finds, their channels, and the files of the first image, so
    two readings that group the files differently can be told apart.
    """

    concerns = []
    if reading.left_out:
        concerns.append(f"{_count(len(reading.left_out), 'file')} not read")
    if reading.repeated:
        concerns.append(
            f"{_count(len(reading.repeated), 'file')} repeating a channel "
            "of the same image"
        )
    if reading.unnamed:
        concerns.append(f"{_count(len(reading.unnamed), 'channel')} without a marker")
    label = convention_label(reading.convention)
    heading = f"{label}: {', '.join(concerns)}" if concerns else label

    counts = sorted(set(reading.channel_counts))
    channels = (
        _count(counts[0], "channel")
        if len(counts) == 1
        else f"{counts[0]} to {counts[-1]} channels"
    )
    images = len(reading.fields)
    first = ", ".join(path.name for path, _marker in reading.fields[0])
    return (
        f"{heading}\n    {_count(images, 'image')}, "
        f"{channels}{' each' if images > 1 else ''}; first image: {first}"
    )


class MultipleConventionsDialog(QDialog):
    """Let the annotator choose how the folder's file names are read.

    Constructed with the readings of the folder
    (:func:`ciliascope.io.source.convention_detection.read_folder_conventions`).
    Each row describes one reading (:func:`reading_description`). Readings
    that leave out no channel file come first and the first of them is
    selected. When every reading leaves files out, nothing is selected and OK
    stays disabled until the annotator selects one, so a convention that
    drops files is never taken by pressing OK. The annotator may also choose "Assign manually" to fall
    through to :class:`ManualChannelRolesDialog`.

    ``chosen_convention()`` returns the selected :class:`ChannelConvention`
    when the dialog is accepted, or ``None`` when the annotator chose
    manual assignment.
    """

    def __init__(
        self,
        readings: FolderConventionReadings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose a file naming")
        self._chosen: ChannelConvention | None = None

        layout = QVBoxLayout(self)
        if readings.whole:
            prompt = "These file namings read the folder differently. Pick one:"
        else:
            prompt = (
                "No file naming fits every file. Pick one (files it does not "
                "read are skipped), or assign files by hand:"
            )
        prompt_label = QLabel(prompt, self)
        prompt_label.setWordWrap(True)
        layout.addWidget(prompt_label)

        self._list = QListWidget(self)
        self._list.setWordWrap(True)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for reading in readings.candidates:
            item = QListWidgetItem(reading_description(reading))
            item.setData(Qt.UserRole, reading)
            self._list.addItem(item)
        layout.addWidget(self._list)

        manual_button = set_button_role(
            QPushButton("Assign files by hand…", self), "secondary"
        )
        manual_button.clicked.connect(self._on_manual)
        layout.addWidget(manual_button)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        # Roles give OK a visibly disabled state while nothing is selected.
        self._ok_button = set_button_role(buttons.button(QDialogButtonBox.Ok), "primary")
        set_button_role(buttons.button(QDialogButtonBox.Cancel), "secondary")
        # The choice is the selected row, not the current one: the list
        # takes a current row when it gains focus, without the annotator
        # choosing anything.
        self._list.itemSelectionChanged.connect(self._sync_ok)
        if readings.whole:
            self._list.setCurrentRow(0)
        self._sync_ok()

    def _selected_reading(self) -> ConventionReading | None:
        selected = self._list.selectedItems()
        return selected[0].data(Qt.UserRole) if selected else None

    def _sync_ok(self) -> None:
        self._ok_button.setEnabled(self._selected_reading() is not None)

    def _on_accept(self) -> None:
        reading = self._selected_reading()
        if reading is None:
            return
        self._chosen = reading.convention
        self.accept()

    def _on_manual(self) -> None:
        # Treat "Assign manually" as accepted but with no chosen convention.
        self._chosen = None
        self.accept()

    def chosen_convention(self) -> ChannelConvention | None:
        """Return the selected convention, or ``None`` for manual assignment."""
        return self._chosen


# ---- ManualChannelRolesDialog ------------------------------------------------


class ManualChannelRolesDialog(QDialog):
    """Let the annotator assign a channel role to each filename.

    Shown when no convention reads the folder and the annotator chooses to
    assign its files by hand. Each row shows a filename and a role dropdown.
    The annotator can leave a file unassigned (the empty entry at the top
    of each dropdown) when it is not a channel of interest.

    ``role_assignments()`` returns a ``{filename: role_id}`` dict for
    every row where the annotator made a selection (unassigned rows are
    omitted).
    """

    def __init__(
        self,
        filenames: tuple[str, ...],
        initial_markers: tuple[str | None, ...] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Assign channel markers")
        # Open wide and tall enough that the Marker dropdown column is
        # visible without resizing, and refuse to shrink below that. The
        # dialog is resizable, but Qt's bare sizeHint collapsed the marker
        # column out of view.
        self.setMinimumSize(520, 360)
        self.resize(560, 460)
        self._markers = _bindable_markers()

        layout = QVBoxLayout(self)
        if initial_markers is None:
            intro_text = (
                "Assign a marker to each file of this image, then click OK.\n"
                "Files left unassigned are not loaded."
            )
        else:
            intro_text = "Set each channel's marker, then click OK."
        layout.addWidget(
            QLabel(
                intro_text,
                self,
            )
        )

        self._table = QTableWidget(0, 2, self)
        self._table.setHorizontalHeaderLabels(["Filename", "Marker"])
        # The filename takes the slack and elides when narrow; the marker
        # column keeps a fixed width sized for the widest marker name.
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        self._table.setColumnWidth(1, 200)

        self._combos: list[tuple[str, QComboBox]] = []
        for filename in filenames:
            row = self._table.rowCount()
            self._table.insertRow(row)
            name_item = QTableWidgetItem(filename)
            name_item.setToolTip(filename)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, 0, name_item)
            combo = QComboBox()
            combo.addItem("(unassigned)", None)
            for display_name, marker_id in self._markers:
                combo.addItem(display_name, marker_id)
            if initial_markers is not None and row < len(initial_markers):
                marker_id = initial_markers[row]
                if marker_id:
                    marker_index = combo.findData(marker_id)
                    if marker_index >= 0:
                        combo.setCurrentIndex(marker_index)
            self._table.setCellWidget(row, 1, combo)
            self._combos.append((filename, combo))

        layout.addWidget(self._table)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _current_role_assignments(self) -> dict[str, str]:
        """Return filename → role_id for rows with a selection."""
        result: dict[str, str] = {}
        for filename, combo in self._combos:
            role = combo.currentData()
            if role is not None:
                result[filename] = role
        return result

    def role_assignments(self) -> dict[str, str]:
        """Return filename → role_id for every assigned row."""
        return self._current_role_assignments()
