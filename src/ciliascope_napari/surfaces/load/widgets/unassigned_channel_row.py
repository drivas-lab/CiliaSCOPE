"""One row of the unassigned-channel UI inside the loader dock.

An image channel whose stain is undetermined appears here: a channel
omitted from annotation YAML, one no file-name rule places, or an unnamed
plane in a packed image. Its marker dropdown starts on "Choose a marker"
with no pre-selection. The person picks a stain, declares Not measured,
or clicks Skip. Channels described by their file's own metadata instead
offer their choices in the channel's Role/Marker row.

The asymmetric risk this guards against is silent marker inheritance:
a sample whose annotation YAML records only C00 and C01 but has a
C02 TIFF on disk must not silently inherit the convention's
``2 -> pericentrin`` mapping. The annotator picks the marker
explicitly, declares it not measured or skips the channel.

The row exposes three signals:

* ``marker_chosen(Path, str)``: fires when the user picks a
  marker_id from the dropdown, or ``UNKNOWN_STAIN_MARKER_ID`` for Not
  measured. The parent records a stain as ``"user_confirmed"`` or keeps
  the not-measured declaration separately from the channel's stain.
* ``skip_clicked(Path)``: fires when the user clicks the Skip
  button. The parent removes the layer from the viewer by Path
  lookup (channel indices may be non-contiguous, so position-based
  lookup is unsafe) and drops the path from the working channels
  view ``state.channel_layer_paths``. The immutable load-time
  identity record ``state.identity.source_paths`` is intentionally
  untouched: Skip lasts only while the image is open, and a
  subsequent reopen of the same sample folder re-surfaces the row.
* ``new_marker_requested(Path)``: asks the loader to create a marker and
  assign it to this channel, without choosing an existing stain.

The dropdown is keyed off the merged marker library: every
``MarkerLibraryEntry`` with ``bindable=True`` appears, sorted by
display name, followed by Not measured. A trailing "New marker…" item asks
for a marker the library does not yet carry: choosing it fires ``new_marker_requested``,
and the loader opens the creation dialog Settings › Markers uses and
gives the new marker to the channel.
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QFontMetrics, QStandardItem, QStandardItemModel
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID, MarkerLibrary
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.surfaces.load.widgets.channel_file_row import (
    NEW_MARKER_CHOICE,
    NEW_MARKER_LABEL,
    NEW_MARKER_TOOLTIP,
)



def _wrapping_filename_label(text: str, parent: QWidget | None = None) -> QLabel:
    """A label that shows a channel's whole file name, wrapping where needed.

    Two unassigned channels of one image differ only near the end of the
    name (``--C00.tif`` and ``--C02.tif``), and a name shortened in its
    middle hides which image it belongs to, so the name is shown whole: it
    wraps after the sentence's opening words, and a name too long for a line of its own
    wraps at its hyphens and underscores. The tooltip holds the plain name.
    """

    label = QLabel(breakable(text), parent)
    label.setWordWrap(True)
    label.setToolTip(text)
    allow_narrow_width(label)
    return label


class UnassignedChannelRow(QWidget):
    """Two lines: a sentence naming the file above ``[marker ▼]  [Skip]``.

    The filename and the controls do not fit side by side at the dock's
    minimum width, so one of them always collapsed. The two-line shape
    matches the channel-file rows beside it (filename above, controls
    below), so the distinguishing filename suffix and the marker
    dropdown are both always visible.
    """

    marker_chosen = Signal(object, str)  # (path, marker_id)
    skip_clicked = Signal(object)  # (path,)
    new_marker_requested = Signal(object)  # (path,)

    def __init__(
        self,
        channel_path: Path,
        parent: QWidget | None = None,
        *,
        channel_index: int | None = None,
        library: MarkerLibrary | None = None,
    ) -> None:
        super().__init__(parent)
        self._channel_path = channel_path
        # The channel's position among the image's loaded channels, the
        # number the Role/Marker rows and the per-image overrides use.
        self.channel_index = channel_index

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        named = (
            channel_path.name
            if channel_index is None
            else f"Channel {channel_index} · {channel_path.name}"
        )
        # The row names its channel; the marker list and Skip below it are
        # what there is to do, and need no sentence saying so.
        self.label = _wrapping_filename_label(named, self)
        self.label.setToolTip(channel_path.name)
        self.marker_combo = DockComboBox(self)
        resolved_library = library if library is not None else local_declared_markers().library
        model = QStandardItemModel(self.marker_combo)
        # The leading "Choose a marker" item is the dropdown's
        # no-selection state; ``setCurrentIndex(0)`` keeps it there so the
        # widget shows no pre-selection. The user picks an explicit
        # marker_id; an explicit pick fires ``marker_chosen``.
        empty_item = QStandardItem("Choose a marker")
        empty_item.setData(None, Qt.UserRole)
        model.appendRow(empty_item)
        for entry in sorted(resolved_library, key=lambda e: e.display_name.lower()):
            if not entry.bindable:
                continue
            item = QStandardItem(entry.display_name)
            item.setData(entry.marker_id, Qt.UserRole)
            model.appendRow(item)
        not_measured_item = QStandardItem("Not measured")
        not_measured_item.setData(UNKNOWN_STAIN_MARKER_ID, Qt.UserRole)
        model.appendRow(not_measured_item)
        new_marker_item = QStandardItem(NEW_MARKER_LABEL)
        new_marker_item.setData(NEW_MARKER_CHOICE, Qt.UserRole)
        new_marker_item.setToolTip(NEW_MARKER_TOOLTIP)
        model.appendRow(new_marker_item)
        self.marker_combo.setModel(model)
        self.marker_combo.setCurrentIndex(0)
        self.marker_combo.set_placeholder_index(0)
        self.marker_combo.setToolTip("Assign a marker to this channel.")
        # The dock-wide narrow-width release gives the combo an Ignored
        # size policy and a zero minimum, so the layout would hand the
        # closed combo no width
        # at all, leaving the row's primary control invisible and
        # unclickable. On its own line the combo takes the width the
        # Skip button leaves, with a floor so it never vanishes.
        metrics = QFontMetrics(self.marker_combo.font())
        self.marker_combo.setMinimumWidth(
            metrics.horizontalAdvance(NEW_MARKER_LABEL) + 36
        )
        self.marker_combo.currentIndexChanged.connect(
            self._on_marker_combo_changed
        )

        self.skip_button = set_button_role(QPushButton("Skip", self), "secondary")
        self.skip_button.setToolTip(
            "Leave this channel out of the open image. "
            "It is offered again when the image is opened again."
        )
        self.skip_button.clicked.connect(self._on_skip_clicked)

        layout.addWidget(self.label)
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.addWidget(self.marker_combo, 1)
        controls_row.addWidget(self.skip_button)
        layout.addLayout(controls_row)

    @property
    def channel_path(self) -> Path:
        return self._channel_path

    def _on_marker_combo_changed(self, _index: int) -> None:
        marker_id = self.marker_combo.currentData()
        if marker_id is None:
            # The user cleared the selection back to the "Choose a marker"
            # entry. Treat as a no-op; the row stays unresolved until a real
            # marker_id or Not measured is picked, or Skip fires.
            return
        if marker_id == NEW_MARKER_CHOICE:
            # Asking for a new marker chooses none yet: the row shows the
            # prompt again while the marker is created.
            self.marker_combo.blockSignals(True)
            self.marker_combo.setCurrentIndex(0)
            self.marker_combo.blockSignals(False)
            self.new_marker_requested.emit(self._channel_path)
            return
        self.marker_chosen.emit(self._channel_path, marker_id)

    def _on_skip_clicked(self) -> None:
        self.skip_clicked.emit(self._channel_path)
