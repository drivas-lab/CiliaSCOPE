"""One row per loaded channel in the Load images Channels group.

Each channel index gets a single row that names the file once and
carries two dropdowns: a biological-role picker and a marker picker.
The filename is shown only in :attr:`filename_label` (full text in the
tooltip); it is never repeated inside either dropdown. The row owns no
behavior of its own: the sample loader wires both combos to its own
handlers after construction so all signal connections happen in one
place once every widget exists.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.numerics.intensity.saturation import ChannelClippingShare
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.copy.wrapping import breakable

# The role dropdown's fixed item set, in display order. ``None`` data on
# the leading entry encodes "no role on this channel". The marker ids on
# the role entries are the canonical fluorophore each role binds.
ROLE_CHOICES: tuple[tuple[str, str | None], ...] = (
    ("No role", None),
    ("Nucleus", "nucleus"),
    ("Cilium", "cilium"),
    ("Basal body", "pericentrin"),
)

# The last entry of every channel's marker list: create a marker and give it
# to the channel. Its data is not a marker ID (marker IDs are lowercase
# kebab-case), so no marker can be mistaken for it.
NEW_MARKER_CHOICE = "+new-marker"
NEW_MARKER_LABEL = "New marker…"
NEW_MARKER_TOOLTIP = (
    "Create a marker, saved with your markers in Settings › Markers, and use "
    "it for this channel."
)

# On each row carrying a cilium stain while several leave the channel the
# cilium model reads unsettled; the row's own Role control settles it.
UNSETTLED_ROW_TEXT = (
    "Several channels carry cilium stains; set Role to Cilium on the one that shows the cilia."
)

CLIPPING_TOOLTIP = (
    "Pixels at the clip value were brighter than the detector could record, "
    "so any intensity read over them is a lower bound. After a measurement, "
    "Measure says how many cilia reach the clip value."
)
# Below this share the percentage would round to zero, so the line gives the
# pixel count instead.
_SMALLEST_PERCENT_SHOWN = 0.01


def _clip_value_text(level_au: float) -> str:
    """The clip value as the image stores it: whole counts without a decimal point."""

    return str(int(level_au)) if float(level_au).is_integer() else f"{level_au:.6g}"


def _percent_text(percent: float) -> str:
    """A percentage of at least 0.01 to two significant figures (``27``, ``2.7``, ``0.033``).

    Format ``g`` writes a number of this size in fixed point, never with an
    exponent.
    """

    if percent >= 10.0:
        return f"{percent:.0f}"
    return f"{percent:.2g}"


def channel_clipping_line(share: ChannelClippingShare) -> str | None:
    """The line a channel row shows about clipping, or ``None`` when it shows none.

    A channel that clipped reads ``Clips at 4095 · 0.4% of pixels``. One
    that did not clip, and one whose clipping could not be judged (the
    pile-up test needs a tail of distinct values below the brightest one),
    show nothing: there is no clipping to report.
    """

    if share.clipping is None:
        return None
    level = share.level_au
    if level is None:
        return None
    percent = 100.0 * float(share.clipped_pixel_fraction)
    count = int(share.clipped_pixel_count)
    if percent < _SMALLEST_PERCENT_SHOWN:
        noun = "pixel" if count == 1 else "pixels"
        return f"Clips at {_clip_value_text(level)} · {count:,} {noun}, under 0.01%"
    if percent >= 99.5 and count < share.pixel_count:
        return f"Clips at {_clip_value_text(level)} · over 99% of pixels"
    return f"Clips at {_clip_value_text(level)} · {_percent_text(percent)}% of pixels"


# Characters a microscope's export puts between the parts of a channel
# file name ("Image001--C00.tif", "sample_ch1.tif").
_NAME_SEPARATORS = "-_. "


def channel_file_label(filename: str, sibling_filenames: Sequence[str] = ()) -> str:
    """The part of a channel's file name that tells it apart from its siblings.

    The channel files of one image repeat the image's name and differ only
    near the end (``demo-Control-A-Image001--C00.tif`` and ``...--C01.tif``),
    and the image's name is already shown in the Sample field. In the narrow
    dock the full name wraps, so each row shows an ellipsis and the tail
    that starts at the last separator before the names differ
    (``...C00.tif``). A single channel, or names with nothing in common,
    are shown whole.
    """

    others = [name for name in sibling_filenames if name != filename]
    if not others:
        return filename
    prefix_length = len(filename)
    for other in others:
        shared = 0
        for left, right in zip(filename, other):
            if left != right:
                break
            shared += 1
        prefix_length = min(prefix_length, shared)
    cut = prefix_length
    while cut > 0 and filename[cut - 1] not in _NAME_SEPARATORS:
        cut -= 1
    if cut <= 0:
        return filename
    return "…" + filename[cut:]


class ChannelFileRow(QWidget):
    """A single channel's filename plus its role and marker dropdowns."""

    def __init__(
        self,
        *,
        channel_index: int,
        filename: str,
        marker_choices: Iterable[tuple[str, str]],
        unassigned_label: str = "No marker",
        unidentified_choice: tuple[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.channel_index = channel_index
        # The bare filename, kept apart from the label text and tooltip,
        # both of which gain provenance suffixes on refresh.
        self.filename = filename

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # The filename is the row's anchor and appears exactly once. The
        # loader shortens it to the part that differs between the image's
        # channels (``channel_file_label``); the full filename stays
        # recoverable from the tooltip.
        self.filename_label = QLabel(breakable(filename), self)
        self.filename_label.setToolTip(filename)
        self.filename_label.setWordWrap(True)
        allow_narrow_width(self.filename_label)
        # Beside the filename, a short muted tag says where the stain in the
        # marker dropdown came from ("from file name", "set by you"), set by
        # the loader. One image can take its stains from several places, so
        # each channel says its own. The tag keeps its natural width and
        # never wraps; the filename yields the room. Hidden while the channel
        # has no stain or its source is not known.
        self.stain_source_label = QLabel("", self)
        self.stain_source_label.setProperty("ciliascope_text_role", "helper")
        self.stain_source_label.setWordWrap(False)
        self.stain_source_label.setAlignment(Qt.AlignRight | Qt.AlignTop)
        set_status_tier(self.stain_source_label, "idle")
        self.stain_source_label.setVisible(False)
        title_line = QHBoxLayout()
        title_line.setContentsMargins(0, 0, 0, 0)
        title_line.setSpacing(6)
        title_line.addWidget(self.filename_label, 1)
        title_line.addWidget(self.stain_source_label, 0, Qt.AlignRight | Qt.AlignTop)
        # Leaves the channel out of the open image. Shown only where the
        # loader offers it (:meth:`offer_skip`): on a channel that carries no
        # stain and is named in this row. It sits beside the channel's name,
        # where the source of a stain is shown once the channel has one, so
        # the marker list below keeps its full width.
        self.skip_button = set_button_role(QPushButton("Skip", self), "secondary")
        self.skip_button.setVisible(False)
        title_line.addWidget(self.skip_button, 0, Qt.AlignRight | Qt.AlignTop)
        layout.addLayout(title_line)

        # Each dropdown carries a leading caption so the two controls are
        # never confused for each other, especially when several channel
        # rows stack and the placeholder text ("No role" / "No marker")
        # is the only other distinction.
        # The leading caption keeps its natural width (no
        # ``allow_narrow_width``, which would set an Ignored size policy
        # and collapse the text to nothing); only the combo is allowed to
        # shrink in a narrow dock. A shared fixed label width aligns the
        # two combos.
        self.role_combo = DockComboBox(self)
        for label, data in ROLE_CHOICES:
            self.role_combo.addItem(label, data)
        allow_narrow_width(self.role_combo)
        self.role_label = QLabel("Role", self)
        self.role_label.setFixedWidth(54)
        role_line = QHBoxLayout()
        role_line.setContentsMargins(0, 0, 0, 0)
        role_line.setSpacing(6)
        role_line.addWidget(self.role_label, 0)
        role_line.addWidget(self.role_combo, 1)
        layout.addLayout(role_line)

        self.marker_combo = DockComboBox(self)
        self.marker_combo.addItem(unassigned_label, None)
        # A contested channel offers an explicit "not measured" disclaim
        # choice right after the prompt, so leaving the channel unidentified
        # is a deliberate one-click act rather than the no-selection default.
        if unidentified_choice is not None:
            disclaim_label, disclaim_data = unidentified_choice
            self.marker_combo.addItem(disclaim_label, disclaim_data)
        # The prompt and the disclaim choice lead the list; the markers follow.
        self._leading_item_count = self.marker_combo.count()
        for display_name, marker_id in marker_choices:
            self.marker_combo.addItem(display_name, marker_id)
        self._add_new_marker_entry()
        allow_narrow_width(self.marker_combo)
        self.marker_label = QLabel("Marker", self)
        self.marker_label.setFixedWidth(54)
        marker_line = QHBoxLayout()
        marker_line.setContentsMargins(0, 0, 0, 0)
        marker_line.setSpacing(6)
        marker_line.addWidget(self.marker_label, 0)
        marker_line.addWidget(self.marker_combo, 1)
        layout.addLayout(marker_line)

        # A line about the channel the cilium model reads, set by the loader
        # only when there is something to settle or to know about it: several
        # cilium stains leave that channel to be named, Role = Cilium was
        # refused on this channel, or the model was not trained on the
        # channel's stain. Hidden otherwise.
        self.cilium_model_label = QLabel("", self)
        self.cilium_model_label.setProperty("ciliascope_text_role", "helper")
        self.cilium_model_label.setWordWrap(True)
        allow_narrow_width(self.cilium_model_label)
        self.cilium_model_label.setVisible(False)
        layout.addWidget(self.cilium_model_label)

        # Whether the channel clipped in this image and how much of it sits at
        # the clip value (:func:`channel_clipping_line`), set by the loader when
        # it builds the rows: it reads each loaded array once, on the UI thread,
        # and keeps the result for the array's lifetime. Hidden for a channel
        # that did not clip or whose clipping could not be judged.
        self.clipping_label = QLabel("", self)
        self.clipping_label.setProperty("ciliascope_text_role", "helper")
        self.clipping_label.setWordWrap(True)
        self.clipping_label.setToolTip(CLIPPING_TOOLTIP)
        allow_narrow_width(self.clipping_label)
        self.clipping_label.setVisible(False)
        layout.addWidget(self.clipping_label)

        allow_narrow_width(self)

    def _add_new_marker_entry(self) -> None:
        """End the marker list with the entry that creates a marker for the channel."""

        self.marker_combo.addItem(NEW_MARKER_LABEL, NEW_MARKER_CHOICE)
        self.marker_combo.setItemData(
            self.marker_combo.count() - 1, NEW_MARKER_TOOLTIP, Qt.ToolTipRole
        )

    def offer_skip(self, offered: bool) -> None:
        """Show or hide the button that leaves this channel out of the open image."""

        self.skip_button.setVisible(bool(offered))

    def show_stain_source(self, tag: str | None) -> None:
        """Show where the channel's stain came from, or nothing when that is not known."""

        self.stain_source_label.setText(tag or "")
        self.stain_source_label.setVisible(tag is not None)

    def show_clipping(self, clipping: ChannelClippingShare | str | None) -> None:
        """Show the channel's clipping in this image when it clipped.

        ``clipping`` is the channel's share at its clip value, the reason its
        values could not be judged at all, or ``None`` while nothing is known
        yet. Only a channel that clipped shows a line; every other case hides
        it.
        """

        label = self.clipping_label
        line = (
            channel_clipping_line(clipping)
            if isinstance(clipping, ChannelClippingShare)
            else None
        )
        if line is None:
            label.setText("")
            label.setVisible(False)
            return
        set_status_tier(label, "warning")
        label.setText(line)
        label.setVisible(True)

    def set_marker_choices(
        self, marker_choices: Iterable[tuple[str, str]], *, bound_marker_id: str | None
    ) -> None:
        """Replace the markers offered and show the channel's bound marker.

        The marker library can change while the image is open (a marker
        declared or removed in Settings). The row shows ``bound_marker_id``,
        the marker the channel is bound to, when the new list holds it, and
        otherwise keeps the choice it showed; it emits no change either way,
        since the channel's binding belongs to the image, not to the list.
        The list ends with the entry that creates a marker, as it does when
        the row is built.
        """

        combo = self.marker_combo
        previous = combo.currentData()
        combo.blockSignals(True)
        try:
            while combo.count() > self._leading_item_count:
                combo.removeItem(combo.count() - 1)
            for display_name, marker_id in marker_choices:
                combo.addItem(display_name, marker_id)
            self._add_new_marker_entry()
            position = 0
            for candidate in (bound_marker_id, previous):
                found = combo.findData(candidate) if candidate is not None else -1
                if found >= 0:
                    position = found
                    break
            combo.setCurrentIndex(position)
        finally:
            combo.blockSignals(False)
