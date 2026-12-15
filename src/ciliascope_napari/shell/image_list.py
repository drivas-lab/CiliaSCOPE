"""The folder's images as a vertical list with thumbnails, state, and counts.

One row per field from the working store's statuses: the field's short
name, the steps its masks have been through (found or drawn, edited,
measured), its object counts, and its pixel size with the source that
supplied it. Clicking a row, or moving the highlight to it with the
keyboard, opens that image; the arrows step through the folder.
"""
from __future__ import annotations

import weakref
from pathlib import Path

import numpy as np
from qtpy.compat import isalive
from qtpy.QtCore import QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ciliascope.cohort.thumbnails import ThumbnailCache, composite_thumbnail
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.io.calibration.image_pixel_size import ListedPixelSize, pixel_size_for_listing
from ciliascope.io.calibration.pixel_size_probes import (
    FolderChosenSources,
    pixel_size_decision_key,
)
from ciliascope.io.calibration.pixel_size_source_words import (
    FOLDER_CHOICE_WORD,
    pixel_size_source_word,
    pixel_size_value_text,
    same_calibration,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.status.inline_banner import InlineBanner

# The separator between a row's name and the rest of its text.
_ROW_PART_SEPARATOR = " · "
# The unit that marks a row's last part as its pixel size.
_PIXEL_SIZE_UNIT = " µm/px"
# A row's last part for an image whose files state no pixel size.
_NO_PIXEL_SIZE = "no pixel size"


class _RowNameElidingDelegate(QStyledItemDelegate):
    """Draw a row with its name shortened in the middle and the rest whole.

    A row reads ``<name> · <state> · <counts> · <pixel size>``. When it is
    wider than the list, the name loses characters from its middle, so the
    state, the counts and the pixel size after it always show; the full
    name is in the row's tooltip. When even a fully shortened name leaves
    too little room, the state and counts are cut from their end instead,
    because the pixel size is the part a person must not lose: it is the
    one number on the row that says whether the image is calibrated. A
    row that fits is drawn as it is.
    """

    def initStyleOption(self, option, index) -> None:  # noqa: N802 (Qt override)
        super().initStyleOption(option, index)
        text = option.text
        name, separator, rest = text.partition(_ROW_PART_SEPARATOR)
        if not separator:
            return
        widget = option.widget
        style = widget.style() if widget is not None else QApplication.style()
        # The style draws the text inside this rectangle less a margin on
        # each side of one more than the focus-frame margin.
        margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, None, widget) + 1
        room = (
            style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, option, widget).width()
            - 2 * margin
        )
        metrics = option.fontMetrics
        if metrics.horizontalAdvance(text) <= room:
            return
        tail = separator + rest
        name_room = room - metrics.horizontalAdvance(tail)
        shortened = metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, max(name_room, 0))
        if shortened:
            option.text = shortened + tail
            return
        head, pixel_separator, pixel_part = text.rpartition(_ROW_PART_SEPARATOR)
        if _PIXEL_SIZE_UNIT not in pixel_part and pixel_part != _NO_PIXEL_SIZE:
            return
        pixel_tail = pixel_separator + pixel_part
        head_room = max(room - metrics.horizontalAdvance(pixel_tail), 0)
        head = metrics.elidedText(head, Qt.TextElideMode.ElideRight, head_room)
        option.text = head + pixel_tail if head else pixel_part


_PREVIOUS_TOOLTIP = "Previous image"
_NEXT_TOOLTIP = "Next image"
_BLOCKED_HELPER = "Moving to another image or measuring the run retries this save."

# The list opens eight rows tall (one per image of a smaller folder), or at
# most this share of the dock's height, with the rest of a folder a scroll
# away; the splitter below it makes it taller or shorter.
THUMBNAIL_PX = 32
OPENING_ROWS = 8
_OPENING_SHARE_OF_DOCK = 0.35
# How long the highlight rests on a row moved to with the keyboard before
# that image opens, so holding an arrow key runs down the list and opens
# only the image it stops on.
KEYBOARD_OPEN_DELAY_MS = 150


def _placeholder_icon() -> QIcon:
    """A clear thumbnail-sized icon a row carries until its thumbnail is read.

    Every row then has its full height from the start: a list laid out
    before the first thumbnail arrives would otherwise keep text-high rows
    and draw the thumbnails over one another.
    """

    pixmap = QPixmap(THUMBNAIL_PX, THUMBNAIL_PX)
    pixmap.fill(QColor(0, 0, 0, 0))
    return QIcon(pixmap)


class _ImageRows(QListWidget):
    """The list itself, sized to open at :data:`OPENING_ROWS` rows, or one per
    image of a smaller folder.

    The height of a row is the one the list lays out (thumbnail, padding and
    text line at the application's font), not an assumed one, so the list
    opens showing that many rows whatever the scale. Its height is otherwise
    free: the splitter the dock places it in grows or shrinks it, down to
    one row.
    """

    def _row_height(self) -> int:
        if self.count():
            hint = self.sizeHintForRow(0)
            if hint > 0:
                return hint
        return max(THUMBNAIL_PX, self.fontMetrics().height()) + 4

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        hint = super().sizeHint()
        frame = 2 * self.frameWidth()
        row = self._row_height()
        height = row * min(OPENING_ROWS, max(self.count(), 1)) + frame
        window = self.window()
        if window is not None and window is not self and window.height() > 0:
            cap = int(window.height() * _OPENING_SHARE_OF_DOCK)
            height = max(min(height, cap), row + frame)
        return QSize(hint.width(), height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(0, self._row_height() + 2 * self.frameWidth())


class _PositionLabel(QLabel):
    """``Image 37 of 240 · w7_21mM.Pos013``, the name shortened in its middle to fit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._full_text = ""
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        allow_narrow_width(self)

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self.setToolTip(text)
        self._render()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        width = self.contentsRect().width()
        if width <= 0:
            self.setText(self._full_text)
            return
        self.setText(
            self.fontMetrics().elidedText(
                self._full_text, Qt.TextElideMode.ElideMiddle, width
            )
        )


# Thumbnail pools of image lists that are gone, kept until their last job
# ends. A pool is never a child of its image list: Qt destroys a widget's
# children on the GUI thread, often inside a Python ``event`` override that
# holds the interpreter lock, and a pool destroyed there waits without limit
# for its running job, which needs that lock to finish. The application owns
# every pool instead, and one is deleted only once it runs nothing.
_ORPHANED_THUMBNAIL_POOLS: set[QThreadPool] = set()


def _new_thumbnail_pool() -> QThreadPool:
    _delete_idle_orphaned_pools()
    pool = QThreadPool(QApplication.instance())
    pool.setMaxThreadCount(1)
    return pool


def _release_thumbnail_pool(pool: QThreadPool) -> None:
    """Drop queued jobs; delete the pool now if idle, else once it is."""

    pool.clear()
    _ORPHANED_THUMBNAIL_POOLS.add(pool)
    _delete_idle_orphaned_pools()


def _delete_idle_orphaned_pools() -> None:
    for pool in tuple(_ORPHANED_THUMBNAIL_POOLS):
        if not isalive(pool):
            _ORPHANED_THUMBNAIL_POOLS.discard(pool)
        elif pool.activeThreadCount() == 0:
            _ORPHANED_THUMBNAIL_POOLS.discard(pool)
            pool.deleteLater()


def field_state_word(status) -> str:
    """The words a row shows for an image's state, each step it has been through.

    ``no masks`` before any mask exists. Otherwise where the masks came
    from, ``masks found`` by a model or ``masks drawn`` by a person, then
    ``edited`` when a person changed found masks, then ``measured`` when
    the masks as they are now were measured: ``masks found · edited ·
    measured``. The record keeps the masks' origin and the edit apart from
    the measurement, so measuring an image does not hide how its masks
    were made. Model masks found under other settings or on another input
    channel, which nobody edited, are stale: the row reads
    ``masks to find again`` until a folder run finds
    them again, a model finds the whole cilium mask of the image open in
    the dock again, or the channel is named back
    (:attr:`~ciliascope.cohort.CohortFieldStatus.masks_to_find_again`).
    """

    if not status.has_package:
        return "no masks"
    drawn = status.origin == "drawn" and not status.prediction_roles
    from ciliascope.batch.object_scope import prediction_targets_for_status

    missing = prediction_targets_for_status(status)
    if any(
        ((status.nucleus_count if target == "nucleus" else status.cilium_count) or 0) > 0
        or f"{target}_predicted" in status.prediction_roles
        for target in missing
    ):
        return "masks to find again"
    if missing == ("nucleus", "cilium"):
        return "no masks"
    objects = {("nucleus",): "cilia", ("cilium",): "nuclei"}.get(missing, "masks")
    words = [f"{objects} drawn" if drawn else f"{objects} found"]
    if status.edited and not drawn:
        words.append("edited")
    if status.phase == "measured":
        words.append("measured")
    return _ROW_PART_SEPARATOR.join(words)


def row_label(status, statuses) -> str:
    """The field's short name, qualified when the same prefix appears under
    several folders of the tree by the folder component that tells them apart."""

    prefix = status.prefix
    twins = [s for s in statuses if s.prefix == prefix]
    if len(twins) <= 1:
        return prefix
    parts = [Path(s.source_folder).parts for s in twins]
    depth = min(len(p) for p in parts)
    own = Path(status.source_folder).parts
    # Walk from the leaf upward and take the first component that differs
    # among the twins; the deepest one is the most specific.
    for level in range(1, depth + 1):
        values = {p[-level] for p in parts}
        if len(values) > 1:
            return f"{own[-level]}/{prefix}"
    return f"{Path(status.source_folder).name}/{prefix}"


def row_labels(statuses) -> dict[str, str]:
    """Every field's short name, keyed by id, so run-status rows and the
    folder results table read like the image list."""

    statuses = tuple(statuses)
    return {s.sample_id: row_label(s, statuses) for s in statuses}


def _resolved_calibration(status, probed) -> tuple[float, str] | None:
    """The calibration a row would show, with the word said after it: package first, probed file second.

    A value one of the sources chosen for the folder's conflicts settled is
    said to be the folder's choice, as the Load images tab says it.
    """

    if status.pixel_size_um is not None:
        return (float(status.pixel_size_um), pixel_size_source_word(status.pixel_size_source))
    if probed is None:
        return None
    word = (
        FOLDER_CHOICE_WORD
        if probed.settled_by_the_folders_choice
        else pixel_size_source_word(probed.source)
    )
    return (float(probed.pixel_size_um), word)


def folder_shared_calibration(statuses, probed_by_id) -> float | None:
    """The pixel size every image of the folder resolves to, or ``None``.

    ``None`` when any image has none, when an image's files have not been
    read yet, or when two
    images are not the same calibration (:func:`same_calibration`). Only a
    value this returns is the folder's; any other pixel size shown is one
    image's own.
    """

    shared: float | None = None
    for status in statuses:
        calibration = _resolved_calibration(status, probed_by_id.get(status.sample_id))
        if calibration is None:
            return None
        value = float(calibration[0])
        if shared is None:
            shared = value
        elif not same_calibration(shared, value):
            return None
    return shared


def folder_calibration_varies(statuses, probed_by_id) -> bool:
    """Whether the folder's images resolve to more than one calibration.

    Per-row pixel size earns its place in the list only when it disagrees
    within the folder, because a drifting calibration is a real signal the user
    must see per image. When every image shares one calibration the folder
    header already states it once, and repeating it on every row is noise.
    An image probed and found uncalibrated counts as its own state: beside
    calibrated siblings it must stand out as the one row missing a pixel
    size, because measuring it would be a scientific error. An image whose
    probe has not completed contributes nothing: its calibration is unknown,
    not absent, and treating unknown as absent would make every folder read
    as varying until the probe sweep finished.

    Two values are one calibration when they agree to the six significant
    digits every surface shows (:func:`same_calibration`), the rule by which
    a typed pixel size is matched to a stated one. Rows that would read the
    same are therefore never called different, and 0.0913 beside 0.0914
    µm/px (about 1.1e-3 apart) is a drift the list shows.
    """

    values: list[float] = []
    saw_uncalibrated = False
    for status in statuses:
        calibration = _resolved_calibration(
            status, probed_by_id.get(status.sample_id)
        )
        if calibration is not None:
            values.append(float(calibration[0]))
        elif (
            status.pixel_size_um is not None
            or status.sample_id in probed_by_id
        ):
            saw_uncalibrated = True
    if saw_uncalibrated and values:
        return True
    values.sort()
    return any(
        not same_calibration(low, high) for low, high in zip(values, values[1:])
    )


def folder_common_calibration(statuses, probed_by_id) -> float | None:
    """The pixel size most of a varying folder's images share, or ``None``.

    When a folder's calibrations differ, a row repeats its pixel size only
    when it differs from the one most images share, so the name that tells
    the rows apart keeps its room and the odd image stands out. A value is
    the common one when at least two images share it and more images share
    it than any other value; otherwise there is none, and every row says
    its own.
    """

    groups: list[tuple[float, int]] = []
    for status in statuses:
        calibration = _resolved_calibration(status, probed_by_id.get(status.sample_id))
        if calibration is None:
            continue
        value = float(calibration[0])
        for position, (shared, count) in enumerate(groups):
            if same_calibration(shared, value):
                groups[position] = (shared, count + 1)
                break
        else:
            groups.append((value, 1))
    if not groups:
        return None
    groups.sort(key=lambda group: group[1], reverse=True)
    top_value, top_count = groups[0]
    if top_count < 2 or (len(groups) > 1 and groups[1][1] == top_count):
        return None
    return top_value


def row_text(
    status,
    statuses=(),
    *,
    probed=None,
    with_pixel_size: bool = True,
    common_pixel_size: float | None = None,
    known_uncalibrated: bool = False,
    state_known: bool = True,
) -> str:
    """``probed`` is the pixel size the image's files and the folder's
    decisions give it
    (:class:`~ciliascope.io.calibration.image_pixel_size.ListedPixelSize`),
    used when the field has no package to carry its calibration yet. ``with_pixel_size`` is False when the folder's images
    share one calibration and the header already states it. When they do
    not, ``common_pixel_size`` is the value most of them share
    (:func:`folder_common_calibration`): a row with that value leaves it
    out, a row with another says its own, and a row whose files were read
    and state none (``known_uncalibrated``) says ``no pixel size``.
    ``state_known`` is False when the folder's record was not read: the row
    then names the image and says nothing of masks or measurement."""

    parts = [row_label(status, statuses) if statuses else status.prefix]
    if state_known:
        parts.append(field_state_word(status))
    if status.has_package:
        if status.nucleus_count is not None:
            count = status.nucleus_count
            parts.append(f"{count} {'nucleus' if count == 1 else 'nuclei'}")
        if status.cilium_count is not None:
            count = status.cilium_count
            parts.append(f"{count} {'cilium' if count == 1 else 'cilia'}")
    calibration = _resolved_calibration(status, probed) if with_pixel_size else None
    if calibration is not None:
        value, source = calibration
        if common_pixel_size is None or not same_calibration(common_pixel_size, value):
            value_text = pixel_size_value_text(value)
            parts.append(
                f"{value_text}{_PIXEL_SIZE_UNIT} ({source})"
                if source
                else f"{value_text}{_PIXEL_SIZE_UNIT}"
            )
    elif with_pixel_size and known_uncalibrated:
        parts.append(_NO_PIXEL_SIZE)
    return _ROW_PART_SEPARATOR.join(parts)


def _icon_from_thumbnail(thumb: np.ndarray) -> QIcon:
    rgb = np.ascontiguousarray(thumb.astype(np.uint8))
    height, width, _ = rgb.shape
    image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    return QIcon(QPixmap.fromImage(image))


class _ThumbnailJob(QRunnable):
    """Read a field's channel files and build its composite off the GUI thread."""

    def __init__(
        self,
        sample_id: str,
        paths: tuple[Path, ...],
        cache: ThumbnailCache,
        receiver: ImageList,
        *,
        generation: int,
        pixel_size_decisions: dict[str, float] | None = None,
        folder_chosen_sources: FolderChosenSources | None = None,
        channel_conventions=None,
        file_reads: PixelSizeFileReads | None = None,
    ) -> None:
        super().__init__()
        self._sample_id = sample_id
        self._paths = paths
        # How the folder resolves its files: the convention its images were
        # grouped by, and its shared readings of them.
        self._channel_conventions = channel_conventions
        self._file_reads = file_reads
        # A copy of the pixel-size decisions made when the job was queued,
        # and the sources chosen for the folder's conflicts then.
        self._pixel_size_decisions = dict(pixel_size_decisions or {})
        self._folder_chosen_sources = folder_chosen_sources
        self._cache = cache
        # A bound signal would keep the child widget alive and could emit after
        # its C++ object was deleted. The weak receiver plus the shutdown flag
        # makes late delivery a no-op.
        self._receiver = weakref.ref(receiver)
        # The folder the job was queued for; a result from an earlier
        # folder must not land on a row of the next one that shares its id.
        self._generation = generation
        self.setAutoDelete(True)

    def run(self) -> None:
        # Whatever a bad file does, the row hears back: a job that never
        # reports leaves its row blank and unrequestable for the folder's
        # whole life, and an exception escaping a Qt runnable can take the
        # process with it.
        probed = None
        thumb = None
        try:
            probed, thumb = self._build()
        except Exception:
            pass
        receiver = self._receiver()
        if (
            receiver is None
            or not isalive(receiver)
            or not receiver._accept_thumbnail_results
        ):
            return
        receiver._thumbnail_ready.emit(
            self._sample_id, thumb, probed, self._generation
        )

    def _build(self) -> tuple[tuple[float, str] | None, np.ndarray | None]:
        import tifffile

        channels: dict[str, np.ndarray] = {}
        roles = ("nucleus", "cilium")
        # The value and source the image will carry when it is opened: the
        # resolver every entry point shares. A field whose sources contradict
        # each other, or whose metadata cannot be read, shows no pixel size
        # in the list; opening it is where the user is asked to choose or
        # told what is wrong. A sidecar that was found and left out does not
        # change the row; the load form names it. A decision a person made
        # for the image or its folder resolves here as it does in the folder
        # plan.
        probed = pixel_size_for_listing(
            self._paths,
            self._pixel_size_decisions,
            folder_chosen_sources=self._folder_chosen_sources,
            channel_conventions=self._channel_conventions,
            file_reads=self._file_reads,
        )
        for index, path in enumerate(self._paths):
            try:
                data = np.asarray(tifffile.imread(str(path)))
            except (OSError, ValueError):
                continue
            while data.ndim > 2:
                data = data[0]
            role = roles[index] if index < len(roles) else f"channel{index}"
            channels[role] = data
        if not channels:
            return probed, None
        thumb = composite_thumbnail(channels, size=THUMBNAIL_PX)
        try:
            self._cache.put(self._sample_id, thumb)
        except OSError:
            pass  # a read-only store still shows the picture this once
        return probed, thumb


class ImageList(QWidget):
    row_activated = Signal(int)
    """The folder index of the row the user clicked."""
    shared_calibration_changed = Signal(object)
    """The pixel size every image of the folder resolves to, or ``None``
    (see :func:`folder_shared_calibration`), each time that changes."""
    _thumbnail_ready = Signal(str, object, object, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEImageList")
        allow_narrow_width(self)
        self._sample_ids: list[str] = []
        self._statuses: tuple = ()
        # What the thumbnail job read from each file: the calibration, or
        # ``None`` once the file was probed and carried none. Keyed per
        # folder; a new folder starts it over.
        self._probed: dict[str, ListedPixelSize | None] = {}
        # Each row's channel files, and the pixel-size decisions the user
        # has made (see ``set_pixel_size_decisions``).
        self._paths_by_id: dict[str, tuple[Path, ...]] = {}
        self._pixel_size_decisions: dict[str, float] = {}
        self._folder_chosen_sources: FolderChosenSources | None = None
        # How the open folder resolves its files (see ``set_folder``).
        self._channel_conventions = None
        self._file_reads: PixelSizeFileReads | None = None
        # Whether the folder's images resolve to more than one calibration;
        # rows carry their pixel size only while this is True.
        self._calibration_varies = False
        # The pixel size most of a varying folder's images share; rows with
        # it leave it out (``folder_common_calibration``).
        self._common_calibration: float | None = None
        self._shared_calibration: float | None = None
        self._cache: ThumbnailCache | None = None
        self._cache_root: Path | None = None
        self._states_known = True
        self._generation = 0
        self._accept_thumbnail_results = True
        self._pool = _new_thumbnail_pool()
        pool = self._pool
        # Bound to the pool, not to ``self``: the widget's wrapper may be
        # unusable by the time ``destroyed`` is delivered.
        self.destroyed.connect(lambda *_args: _release_thumbnail_pool(pool))
        self._requested: set[str] = set()
        self._applied: set[str] = set()
        self._failed: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 4)
        layout.setSpacing(2)

        self.list = _ImageRows(self)
        self.list.setIconSize(QSize(THUMBNAIL_PX, THUMBNAIL_PX))
        self.list.setUniformItemSizes(True)
        self.list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list.itemClicked.connect(self._on_item_clicked)
        self.list.setItemDelegate(_RowNameElidingDelegate(self.list))
        allow_narrow_width(self.list)
        layout.addWidget(self.list, 1)
        # Moving the highlight with the keyboard opens the image it rests on,
        # as a click does, so the highlighted row and the canvas never name
        # two different images. A refused move puts the highlight back.
        self._keyboard_open_timer = QTimer(self)
        self._keyboard_open_timer.setSingleShot(True)
        self._keyboard_open_timer.setInterval(KEYBOARD_OPEN_DELAY_MS)
        self._keyboard_open_timer.timeout.connect(self._open_highlighted_row)
        self.list.currentRowChanged.connect(self._on_current_row_changed)

        # The strips saying the open image cannot be saved. They are not part
        # of this widget's layout: the dock places :attr:`strips` beside the
        # list, so that a strip never takes its height from the rows.
        self.strips = QWidget(self)
        self.strips.setObjectName("CiliaSCOPEImageListStrips")
        allow_narrow_width(self.strips)
        strips_layout = QVBoxLayout(self.strips)
        strips_layout.setContentsMargins(8, 0, 8, 2)
        strips_layout.setSpacing(2)
        # While the current image cannot be written to the folder, every
        # click on the list and on the arrows is refused. The footer's
        # message fades; this strip stays until a write succeeds.
        self.blocked_banner = InlineBanner("", parent=self.strips)
        # Said only under a failed write, which the next move or folder
        # measure tries again; a refusal for something the image lacks is
        # not cured by trying again.
        self._blocked_helper = self.blocked_banner.add_helper_label(_BLOCKED_HELPER)
        # The retry sentence completes the failure above it, so it is read at
        # the same size rather than as a footnote.
        self._blocked_helper.setProperty("ciliascope_text_role", None)
        self.blocked_banner.setVisible(False)
        strips_layout.addWidget(self.blocked_banner)
        # The working copy of the open image could not be saved. The footer
        # message fades; this strip stays until the save lands.
        self.working_copy_banner = InlineBanner("", parent=self.strips)
        self.working_copy_banner.setVisible(False)
        strips_layout.addWidget(self.working_copy_banner)
        self.strips.setVisible(False)

        # One row: the previous arrow, where the open image is in the
        # folder, the next arrow.
        arrows = QHBoxLayout()
        arrows.setContentsMargins(0, 0, 0, 0)
        arrows.setSpacing(4)
        self.prev_button = set_button_role(QPushButton("‹", self), "secondary")
        self.next_button = set_button_role(QPushButton("›", self), "secondary")
        for button in (self.prev_button, self.next_button):
            button.setFixedWidth(28)
        self.prev_button.setToolTip(_PREVIOUS_TOOLTIP)
        self.next_button.setToolTip(_NEXT_TOOLTIP)
        self.prev_button.clicked.connect(lambda: self._step(-1))
        self.next_button.clicked.connect(lambda: self._step(1))
        self.position_label = _PositionLabel(self)
        self.position_label.setProperty("ciliascope_text_role", "helper")
        arrows.addWidget(self.prev_button, 0)
        arrows.addWidget(self.position_label, 1)
        arrows.addWidget(self.next_button, 0)
        layout.addLayout(arrows)

        self._thumbnail_ready.connect(self._apply_thumbnail)
        self.setVisible(False)

    # -- population -----------------------------------------------------------

    def set_pixel_size_decisions(
        self,
        pixel_size_decisions,
        folder_chosen_sources: FolderChosenSources | None = None,
    ) -> None:
        """Adopt the pixel-size decisions the user has made, by image and for the folder.

        The mapping is the one the folder plan takes
        (``ciliascope.io.calibration.pixel_size_probes.PixelSizeDecisions``):
        a value typed by hand and kept over what the files state, or a
        source chosen where the files' sources conflict.
        ``folder_chosen_sources`` are the sources chosen, in order, for every
        image of the folder whose sources conflict. A row already probed is read again
        whenever the decision for its image is added, withdrawn or changed,
        and every row when the folder's choice changes, so the row shows the
        same pixel size as the field and the header. The row texts are
        redrawn by the ``set_folder`` call that follows.
        """

        decisions = dict(pixel_size_decisions or {})
        if (
            decisions == self._pixel_size_decisions
            and folder_chosen_sources == self._folder_chosen_sources
        ):
            return
        previous = self._pixel_size_decisions
        choice_changed = folder_chosen_sources != self._folder_chosen_sources
        self._pixel_size_decisions = decisions
        self._folder_chosen_sources = folder_chosen_sources
        for sample_id in list(self._probed):
            paths = self._paths_by_id.get(sample_id)
            if not paths:
                continue
            key = pixel_size_decision_key(paths[0])
            if choice_changed or previous.get(key) != decisions.get(key):
                self._probed[sample_id] = pixel_size_for_listing(
                    paths,
                    decisions,
                    folder_chosen_sources=folder_chosen_sources,
                    channel_conventions=self._channel_conventions,
                    file_reads=self._file_reads,
                )

    def set_folder(
        self,
        statuses,
        *,
        groups,
        current_index: int | None,
        cache_root: Path | None,
        states_known: bool = True,
        channel_conventions=None,
        file_reads: PixelSizeFileReads | None = None,
    ) -> None:
        """Show ``statuses`` as rows; ``groups`` supply thumbnail paths.

        ``states_known`` false says that the statuses only list the images
        of a folder whose record was not read; each row then gives the
        image's name without a state word.

        ``channel_conventions`` are the conventions the folder's images
        were grouped by and ``file_reads`` the folder's shared readings of
        its files: each row's pixel size is resolved with them, as the
        folder plan resolves it, and a file already read for the folder is
        not opened again for its row.

        The same folder with fresh statuses (a run progressing, an image
        saved) updates the row texts in place and keeps the thumbnails; a
        different folder rebuilds the rows and starts the thumbnail work
        over, so an image id that repeats across folders never shows the
        other folder's picture.
        """

        if not self._accept_thumbnail_results:
            return
        statuses = tuple(statuses)
        self._states_known = states_known
        self._channel_conventions = channel_conventions
        self._file_reads = file_reads
        same_folder = cache_root == self._cache_root and cache_root is not None
        if not same_folder:
            self._pool.clear()
            self._generation += 1
            self._probed.clear()
            self._paths_by_id.clear()
            self._requested.clear()
            self._applied.clear()
            self._failed.clear()
            self._cache_root = cache_root
            self._cache = ThumbnailCache(cache_root) if cache_root is not None else None
        self._statuses = statuses
        for index, status in enumerate(statuses):
            if index < len(groups):
                self._paths_by_id[status.sample_id] = tuple(
                    Path(p) for p in getattr(groups[index], "paths", ())
                )
        self._calibration_varies = folder_calibration_varies(statuses, self._probed)
        self._common_calibration = folder_common_calibration(statuses, self._probed)
        self._refresh_shared_calibration()
        sample_ids = [s.sample_id for s in statuses]
        if same_folder and sample_ids == self._sample_ids:
            for row, status in enumerate(statuses):
                item = self.list.item(row)
                if item is not None:
                    self._apply_row(item, status)
            if current_index is not None and 0 <= current_index < len(statuses):
                self.set_current_index(current_index)
            self.setVisible(bool(statuses))
            self._refresh_arrows()
            for index, status in enumerate(statuses):
                group = groups[index] if index < len(groups) else None
                self._request_thumbnail(status.sample_id, group)
            return
        self._sample_ids = sample_ids
        if same_folder:
            self._applied.clear()
            self._failed.clear()
        self.list.blockSignals(True)
        self.list.clear()
        placeholder = _placeholder_icon()
        for status in statuses:
            item = QListWidgetItem()
            item.setIcon(placeholder)
            self._apply_row(item, status)
            self.list.addItem(item)
        if current_index is not None and 0 <= current_index < len(statuses):
            self.list.setCurrentRow(current_index)
        self.list.blockSignals(False)
        self._keyboard_open_timer.stop()
        self.list.updateGeometry()
        self.setVisible(bool(statuses))
        self._refresh_arrows()
        for index, status in enumerate(statuses):
            group = groups[index] if index < len(groups) else None
            self._request_thumbnail(status.sample_id, group)

    def set_navigation_block(self, reason: str | None, *, retry_can_cure: bool = True) -> None:
        """Show why moving to another image is refused, or clear it.

        ``reason`` is the sentence the failed folder write produced. It is
        shown in the strip beside the list, so a refused click is explained
        where it happened, not only in the fading footer.
        ``retry_can_cure`` says the save is tried again on the next move or
        folder measure and may then land; only then does the strip say so.
        """

        if reason:
            self.blocked_banner.setText(reason)
            self._blocked_helper.setVisible(retry_can_cure)
            self.blocked_banner.setVisible(True)
        else:
            self.blocked_banner.setVisible(False)
            self.blocked_banner.setText("")
        self._refresh_strips()

    def set_working_copy_refusal(self, reason: str | None) -> None:
        """Show that the open image's working copy could not be saved, or clear it.

        ``reason`` is the sentence of the refused save. It does not stop the
        person moving to another image: leaving asks about unsaved changes.
        """

        self.working_copy_banner.setText(reason or "")
        self.working_copy_banner.setVisible(bool(reason))
        self._refresh_strips()

    def setVisible(self, visible: bool) -> None:  # noqa: N802 (Qt override)
        super().setVisible(visible)
        self._refresh_strips()

    def _refresh_strips(self) -> None:
        # The strips speak for the list, so they show only while it does.
        shown = not self.isHidden() and (
            not self.blocked_banner.isHidden() or not self.working_copy_banner.isHidden()
        )
        self.strips.setVisible(shown)

    def shared_calibration(self) -> float | None:
        return self._shared_calibration

    def _refresh_shared_calibration(self) -> None:
        shared = folder_shared_calibration(self._statuses, self._probed)
        if shared != self._shared_calibration:
            self._shared_calibration = shared
            self.shared_calibration_changed.emit(shared)

    def set_current_index(self, index: int | None) -> None:
        if index is None or not (0 <= index < self.list.count()):
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(index)
        self.list.blockSignals(False)
        self._keyboard_open_timer.stop()
        self._refresh_arrows()

    def label_for(self, sample_id: str, default: str | None = None) -> str:
        """The field's list label (folder-qualified when prefixes repeat)."""

        for status in self._statuses:
            if status.sample_id == sample_id:
                return row_label(status, self._statuses)
        return default if default is not None else sample_id

    def row_texts(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def click_row(self, index: int) -> None:
        item = self.list.item(index)
        if item is not None:
            self.list.setCurrentRow(index)
            self._on_item_clicked(item)

    # -- internals ------------------------------------------------------------

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        self._keyboard_open_timer.stop()
        self.row_activated.emit(self.list.row(item))
        self._refresh_arrows()

    def _on_current_row_changed(self, row: int) -> None:
        if row >= 0:
            self._keyboard_open_timer.start()

    def _open_highlighted_row(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.row_activated.emit(row)
            self._refresh_arrows()

    def _step(self, delta: int) -> None:
        count = self.list.count()
        if count == 0:
            return
        current = self.list.currentRow()
        target = min(max(current + delta, 0), count - 1)
        if target != current:
            self.click_row(target)

    def _refresh_arrows(self) -> None:
        count = self.list.count()
        current = self.list.currentRow()
        self.prev_button.setEnabled(count > 1 and current > 0)
        self.next_button.setEnabled(count > 1 and 0 <= current < count - 1)
        if 0 <= current < len(self._statuses):
            name = row_label(self._statuses[current], self._statuses)
            self.position_label.set_full_text(
                f"Image {current + 1} of {count}{_ROW_PART_SEPARATOR}{name}"
            )
        else:
            self.position_label.set_full_text("")

    def _request_thumbnail(self, sample_id: str, group) -> None:
        if self._cache is None or not self._accept_thumbnail_results:
            return
        if sample_id in self._applied or sample_id in self._failed:
            return
        cached = self._cache.get(sample_id)
        if cached is not None and sample_id in self._probed:
            self._apply_thumbnail(sample_id, cached, self._probed[sample_id])
            return
        if group is None or sample_id in self._requested:
            return
        paths = tuple(Path(p) for p in getattr(group, "paths", ()))
        if not paths:
            return
        self._requested.add(sample_id)
        self._pool.start(
            _ThumbnailJob(
                sample_id,
                paths,
                self._cache,
                self,
                generation=self._generation,
                pixel_size_decisions=self._pixel_size_decisions,
                folder_chosen_sources=self._folder_chosen_sources,
                channel_conventions=self._channel_conventions,
                file_reads=self._file_reads,
            )
        )

    def _apply_thumbnail(
        self,
        sample_id: str,
        thumb,
        probed=None,
        generation: int | None = None,
    ) -> None:
        if not self._accept_thumbnail_results:
            return
        if generation is not None and generation != self._generation:
            return
        self._requested.discard(sample_id)
        self._probed[sample_id] = probed
        self._refresh_shared_calibration()
        varies = folder_calibration_varies(self._statuses, self._probed)
        common = folder_common_calibration(self._statuses, self._probed)
        if varies != self._calibration_varies or common != self._common_calibration:
            # A probe revealed (or resolved) a calibration disagreement, or
            # changed which value most images share; every row is said again.
            self._calibration_varies = varies
            self._common_calibration = common
            for row, status in enumerate(self._statuses):
                item = self.list.item(row)
                if item is not None:
                    self._apply_row(item, status)
        try:
            row = self._sample_ids.index(sample_id)
        except ValueError:
            return
        item = self.list.item(row)
        if item is None:
            return
        if thumb is not None:
            item.setIcon(_icon_from_thumbnail(np.asarray(thumb)))
            self._applied.add(sample_id)
        else:
            # Remember a failed decode for this folder so broken channel files
            # are not read again on every status refresh.
            self._failed.add(sample_id)
        if row < len(self._statuses):
            self._apply_row(item, self._statuses[row])

    def _apply_row(self, item: QListWidgetItem, status) -> None:
        """Say one image's row, and in its tooltip its full name and pixel size."""

        probed = self._probed.get(status.sample_id)
        item.setText(
            row_text(
                status,
                self._statuses,
                probed=probed,
                with_pixel_size=self._calibration_varies,
                common_pixel_size=self._common_calibration,
                known_uncalibrated=(
                    status.sample_id in self._probed and probed is None
                ),
                state_known=self._states_known,
            )
        )
        # The full name, which the row shortens when it is too wide, and the
        # image's pixel size, which the row leaves out when the folder shares it.
        name = row_label(status, self._statuses) if self._statuses else status.prefix
        calibration = _resolved_calibration(status, probed)
        if calibration is None:
            item.setToolTip(name)
            return
        value, source = calibration
        size = f"{pixel_size_value_text(value)}{_PIXEL_SIZE_UNIT}"
        if source:
            size = f"{size} ({source})"
        item.setToolTip(f"{name}\nPixel size: {size}")

    def has_thumbnail(self, row: int) -> bool:
        """Whether the row shows its image's picture rather than the blank
        that holds its place while the picture is built."""

        if not 0 <= row < len(self._sample_ids):
            return False
        return self._sample_ids[row] in self._applied

    def wait_for_thumbnails(self, timeout_ms: int = 5000) -> bool:
        return self._pool.waitForDone(timeout_ms)

    def shutdown_thumbnails(self, timeout_ms: int = 2000) -> bool:
        """Stop queued work and make any running result undeliverable."""

        self._accept_thumbnail_results = False
        self._generation += 1
        self._requested.clear()
        self._applied.clear()
        self._failed.clear()
        self._pool.clear()
        # A job still running when the wait ends holds only a weak reference
        # to this widget and sees the delivery flag above false, so it can
        # finish in the application-owned pool without touching the dock.
        return self._pool.waitForDone(timeout_ms)

    def closeEvent(self, event) -> None:
        self.shutdown_thumbnails()
        super().closeEvent(event)


__all__ = [
    "ImageList",
    "KEYBOARD_OPEN_DELAY_MS",
    "OPENING_ROWS",
    "THUMBNAIL_PX",
    "field_state_word",
    "folder_calibration_varies",
    "folder_common_calibration",
    "folder_shared_calibration",
    "row_text",
]
