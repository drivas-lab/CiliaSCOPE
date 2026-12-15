"""Workflow sidebar: the vertical tab rail and its content stack.

``WorkflowSidebarStrip`` pairs the painted ``WorkflowSidebar`` rail with a
``QStackedWidget`` and exposes a ``QTabWidget``-shaped API, so the dock
composes its workflow tabs through it the same way it would a tab widget.
"""

from __future__ import annotations

import html
from enum import Enum

from qtpy.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from qtpy.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from qtpy.QtWidgets import (
    QHBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QStylePainter,
    QToolTip,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.theme_colors import (
    foreground_qcolor_for_theme,
    muted_qcolor_for_theme,
)


class RowState(Enum):
    """Selectability + treatment of a single sidebar row.

    ``AVAILABLE`` is the normal usable row. ``LOCKED`` is a stage gated on a
    satisfiable precondition: it stays selectable and keyboard-reachable and is
    drawn with a lock glyph, so entering it can present a not-ready page that
    states the reason and the step that unlocks it. ``DISABLED`` rejects
    selection outright (the row is not reachable).
    """

    AVAILABLE = "available"
    LOCKED = "locked"
    DISABLED = "disabled"


def _wrapped_tooltip(text: str) -> str:
    """``text`` as a tooltip that wraps.

    Qt shows a plain-text tooltip on one line however long it is, and a row's
    tooltip can be a whole sentence (why the image is open read-only, naming
    a folder in full), wider than the screen. Rich text is word-wrapped to a
    width Qt chooses for its length.
    """

    return f"<p>{html.escape(text)}</p>"


class WorkflowSidebar(QWidget):
    """Vertical workflow sidebar painted as a single coherent column.

    The sidebar surface is a derived shade of ``QPalette.Window``,
    lightened for dark themes and darkened for light themes, so the
    panel reads as distinct from the main dock without depending on
    palette roles napari's stylesheet does not set. The active item
    is drawn as a rounded ``QPalette.Highlight`` pill; hover items
    get the same pill at low alpha.
    """

    currentChanged = Signal(int)

    # The rail sizes itself to fit the widest tab label on one line in the
    # bold font the current row is drawn in, so every label reads in full
    # rather than being clipped or dropped to an abbreviation. The minimum
    # keeps a sane floor when the labels happen to be short.
    _MIN_WIDTH_PX = 110
    _MAX_WIDTH_PX = 160
    # The width the pages beside the rail need. The dock's 360 px floor was
    # laid out with a rail of about 120 px, which leaves the pages 240 px.
    # When one-line labels would make the rail wider than _MAX_WIDTH_PX, or
    # leave the pages less than this, the rail narrows to its longest word
    # and the labels wrap onto a second line instead: every label is always
    # its full name.
    _PAGE_MIN_WIDTH_PX = 240
    _WIDTH_MARGIN_PX = 2
    _ROW_PADDING_PX = 6
    _PILL_INSET_X_PX = 3
    _PILL_INSET_Y_PX = 2
    _PILL_CORNER_RADIUS_PX = 4
    _TEXT_PADDING_PX = 7
    _TOP_OFFSET_PX = 6
    _HOVER_PILL_ALPHA = 40
    _CAPTION_MAX_LINES = 2
    _NUMERAL_GAP_PX = 6

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        theme_broker=None,
    ) -> None:
        super().__init__(parent)
        self._labels: list[str] = []
        self._tooltips: list[str] = []
        self._rects: list[QRect] = []
        self._captions: dict[int, str] = {}
        self._sub_captions: dict[int, str] = {}
        self._current_index = -1
        self._hover_index = -1
        self._states: list[RowState] = []
        # While rows are held (a Finalize is running), the state each row is
        # asked to take is kept here and the row stays disabled; ``None``
        # when no hold is in place.
        self._held_states: list[RowState] | None = None
        self._held_open_index = -1
        self._row_height = 0
        # Step numerals painted before a row's label, rows hidden from the
        # rail, and collapsible bands: a band is the run of rows from one
        # caption to the next, keyed so a caller can fold it by name.
        self._numerals: dict[int, int] = {}
        self._hidden: set[int] = set()
        self._band_keys: dict[int, str] = {}
        self._collapsed_bands: set[str] = set()
        self._layout_valid = False
        # The width of the strip the rail shares with the pages, once known.
        self._available_width: int | None = None
        self._theme_broker = theme_broker
        if theme_broker is not None:
            # Captions and the lock glyph paint with a theme-derived muted
            # color; repaint when the napari theme changes so they follow it.
            theme_broker.theme_changed.connect(lambda _theme: self.update())
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def fixed_width(self) -> int:
        if self.wraps_labels():
            return max(self._MIN_WIDTH_PX, self._width_around(self._widest_word()))
        return max(self._MIN_WIDTH_PX, self._one_line_width())

    def _width_around(self, text_width: int) -> int:
        return (
            text_width
            + self._numeral_slot_width()
            + self._TEXT_PADDING_PX * 2
            + self._WIDTH_MARGIN_PX
        )

    def _label_metrics(self) -> QFontMetrics:
        """Metrics of the bold font the current row's label is drawn in.

        Any row can become the current one, and bold is the wider of the two
        fonts a label is drawn in, so the rail's width and each row's height
        are measured in it and do not change when the selection moves.
        """

        font = self.font()
        font.setBold(True)
        return QFontMetrics(font)

    def _one_line_width(self) -> int:
        metrics = self._label_metrics()
        widest = max((metrics.horizontalAdvance(label) for label in self._labels), default=0)
        return self._width_around(widest)

    def _widest_word(self) -> int:
        metrics = self._label_metrics()
        return max(
            (metrics.horizontalAdvance(word) for label in self._labels for word in label.split()),
            default=0,
        )

    def wraps_labels(self) -> bool:
        """Whether the rail wraps its labels onto a second line.

        The rail stays a minority of the dock: when one-line labels would
        push it past ``_MAX_WIDTH_PX``, or leave the pages beside it less
        than ``_PAGE_MIN_WIDTH_PX`` of the strip, it narrows to its longest
        word and a label that no longer fits on one line takes two.
        """

        one_line = self._one_line_width()
        if one_line > self._MAX_WIDTH_PX:
            return True
        return (
            self._available_width is not None
            and self._available_width - one_line < self._PAGE_MIN_WIDTH_PX
        )

    def set_available_width(self, width: int) -> None:
        """Take the width of the strip the rail shares with the pages."""

        width = int(width)
        if width == self._available_width:
            return
        was_wrapping = self.wraps_labels()
        self._available_width = width
        if self.wraps_labels() != was_wrapping:
            self.updateGeometry()
            self._mark_layout_dirty()

    def _text_width(self) -> int:
        return max(
            1,
            self.fixed_width()
            - self._numeral_slot_width()
            - self._TEXT_PADDING_PX * 2
            - self._WIDTH_MARGIN_PX,
        )

    def _label_lines_height(self, index: int) -> int:
        """Height of row ``index``'s label, wrapped to the rail's text width."""

        metrics = self._label_metrics()
        bounds = metrics.boundingRect(
            QRect(0, 0, self._text_width(), 10_000),
            int(Qt.TextWordWrap | Qt.AlignLeft),
            self._labels[index],
        )
        return max(metrics.height(), bounds.height())

    def _numeral_slot_width(self) -> int:
        if not self._numerals:
            return 0
        font = self.font()
        font.setBold(True)
        return QFontMetrics(font).horizontalAdvance("9") + self._NUMERAL_GAP_PX

    # -- numerals, hidden rows, collapsible bands ----------------------------

    def set_numeral(self, index: int, numeral: int | None) -> None:
        if not (0 <= index < len(self._labels)):
            return
        if numeral is None:
            self._numerals.pop(index, None)
        else:
            self._numerals[index] = int(numeral)
        self._mark_layout_dirty()
        self.updateGeometry()

    def numeral(self, index: int) -> int | None:
        return self._numerals.get(index)

    def set_row_visible(self, index: int, visible: bool) -> None:
        """Show or hide one row. A hidden current row hands off to the first
        visible selectable row so the rail never points at nothing."""

        if not (0 <= index < len(self._labels)):
            return
        if visible:
            self._hidden.discard(index)
        else:
            self._hidden.add(index)
        self._mark_layout_dirty()
        self.updateGeometry()
        self._leave_hidden_current()

    def is_row_visible(self, index: int) -> bool:
        if not (0 <= index < len(self._labels)) or index in self._hidden:
            return False
        band = self._band_of(index)
        return band is None or band not in self._collapsed_bands

    def set_band_key(self, index: int, key: str) -> None:
        """Name the band that starts at ``index`` so it can be folded by key."""

        if 0 <= index < len(self._labels):
            self._band_keys[index] = key

    def _band_of(self, index: int) -> str | None:
        key = None
        for start in sorted(self._band_keys):
            if start <= index:
                key = self._band_keys[start]
        return key

    def band_collapsed(self, key: str) -> bool:
        return key in self._collapsed_bands

    def set_band_collapsed(self, key: str, collapsed: bool) -> None:
        if key not in self._band_keys.values():
            return
        if collapsed:
            self._collapsed_bands.add(key)
        else:
            self._collapsed_bands.discard(key)
        self._mark_layout_dirty()
        self.updateGeometry()
        self._leave_hidden_current()

    def _leave_hidden_current(self) -> None:
        if self.is_row_visible(self._current_index) and self.is_selectable(
            self._current_index
        ):
            return
        for candidate in range(len(self._labels)):
            if self.is_row_visible(candidate) and self.is_selectable(candidate):
                if candidate != self._current_index:
                    self._current_index = candidate
                    self.update()
                    self.currentChanged.emit(candidate)
                return

    def visible_labels(self) -> list[str]:
        return [
            self.label(i) for i in range(len(self._labels)) if self.is_row_visible(i)
        ]

    def visible_numerals(self) -> list[int | None]:
        return [self._numerals.get(i) for i in range(len(self._labels)) if self.is_row_visible(i)]

    def add_tab(self, label: str) -> None:
        self._labels.append(label)
        self._tooltips.append("")
        self._rects.append(QRect())
        self._states.append(RowState.AVAILABLE)
        if self._held_states is not None:
            self._held_states.append(RowState.AVAILABLE)
            self._states[-1] = RowState.DISABLED
        if self._current_index < 0:
            self._current_index = 0
        self._mark_layout_dirty()
        self.updateGeometry()

    def add_band_caption(self, index: int, text: str) -> None:
        if not (0 <= index < len(self._labels)):
            return
        self._captions[index] = text
        self._mark_layout_dirty()
        self.updateGeometry()

    def band_caption(self, index: int) -> str:
        return self._captions.get(index, "")

    def add_sub_caption_before(self, index: int, text: str) -> None:
        """Attach a muted intra-band sub-caption above ``index``'s row.

        Unlike a band caption, a sub-caption does not mark a band boundary: it
        subordinates a run of rows within a band under a quieter label. It adds
        no selectable row and reserves its own block of vertical space.
        """
        if not (0 <= index < len(self._labels)):
            return
        self._sub_captions[index] = text
        self._mark_layout_dirty()
        self.updateGeometry()

    def sub_caption_before(self, index: int) -> str:
        return self._sub_captions.get(index, "")

    def _caption_font(self) -> QFont:
        font = self.font()
        font.setPointSizeF(max(7.0, tokens.band_caption_font_size_px))
        # PySide6's setWeight rejects a bare int and accepts only a
        # QFont.Weight member; PyQt6 tolerates either. Wrap the token
        # (Qt6 weight scale, 600 = DemiBold) in the enum so the caption
        # font builds under either qtpy binding rather than raising on
        # PySide6.
        font.setWeight(QFont.Weight(tokens.band_caption_font_weight))
        font.setLetterSpacing(
            QFont.SpacingType.AbsoluteSpacing,
            tokens.band_caption_letter_spacing_px,
        )
        return font

    def _caption_block_height(self) -> int:
        line_height = QFontMetrics(self._caption_font()).height()
        # Captions may wrap if a future band label needs it; reserve two lines
        # uniformly so every band boundary keeps a consistent gap.
        return (
            tokens.band_caption_top_gap_px
            + line_height * self._CAPTION_MAX_LINES
            + tokens.band_caption_bottom_gap_px
        )

    def _sub_caption_font(self) -> QFont:
        font = self.font()
        font.setPointSizeF(max(7.0, tokens.sub_band_caption_font_size_px))
        # Normal weight, lighter than the DemiBold band caption above it, so a
        # sub-caption reads as subordinate rather than a second band heading.
        # Wrapped in QFont.Weight for the same PySide6/PyQt6 reason as the band
        # caption font.
        font.setWeight(QFont.Weight(tokens.sub_band_caption_font_weight))
        font.setLetterSpacing(
            QFont.SpacingType.AbsoluteSpacing,
            tokens.sub_band_caption_letter_spacing_px,
        )
        return font

    def _sub_caption_block_height(self) -> int:
        line_height = QFontMetrics(self._sub_caption_font()).height()
        return (
            tokens.band_caption_top_gap_px
            + line_height * self._CAPTION_MAX_LINES
            + tokens.band_caption_bottom_gap_px
        )

    def set_tooltip(self, index: int, tooltip: str) -> None:
        if 0 <= index < len(self._tooltips):
            self._tooltips[index] = tooltip

    def set_current_index(self, index: int) -> bool:
        if index == self._current_index:
            return False
        if not (0 <= index < len(self._labels)):
            return False
        self._current_index = index
        # A page opened inside a folded band unfolds it, so the rail shows
        # the open page highlighted instead of a folded heading over nothing.
        band = self._band_of(index)
        if band is not None and band in self._collapsed_bands:
            self._collapsed_bands.discard(band)
            self._mark_layout_dirty()
            self.updateGeometry()
        self.update()
        return True

    def set_row_state(self, index: int, state: RowState) -> None:
        """Set a row's state. LOCKED and AVAILABLE stay selectable; DISABLED does not."""
        if not (0 <= index < len(self._states)):
            return
        if self._held_states is not None:
            # The rows are held. What the caller asks for is remembered and
            # applied when the hold ends; only the row left open follows it
            # at once.
            self._held_states[index] = state
            if index != self._held_open_index:
                return
        self._states[index] = state
        self.update()

    def hold_rows(self, open_index: int) -> None:
        """Disable every row but ``open_index`` until :meth:`release_rows`.

        Used while an operation that must not be left is running. A refresh
        of the rows from their preconditions can arrive in the middle of it
        (a save landing, a timer); with the hold in place such a refresh
        changes what each row will be afterwards and nothing on screen, so
        no row can be opened until the operation ends.
        """

        if self._held_states is not None:
            return
        self._held_states = list(self._states)
        self._held_open_index = open_index
        for index in range(len(self._states)):
            if index != open_index:
                self._states[index] = RowState.DISABLED
        self.update()

    def release_rows(self) -> None:
        """End the hold: each row takes the state last asked for it."""

        if self._held_states is None:
            return
        self._states = self._held_states
        self._held_states = None
        self._held_open_index = -1
        self.update()

    def rows_held(self) -> bool:
        return self._held_states is not None

    def row_state(self, index: int) -> RowState:
        if 0 <= index < len(self._states):
            return self._states[index]
        return RowState.AVAILABLE

    def is_selectable(self, index: int) -> bool:
        return (
            0 <= index < len(self._states)
            and self._states[index] is not RowState.DISABLED
            and self.is_row_visible(index)
        )

    def set_item_enabled(self, index: int, enabled: bool) -> None:
        """Set a row AVAILABLE or DISABLED from a plain bool.

        For callers that only distinguish enabled from disabled. A
        locked-landing caller uses ``set_row_state`` with ``RowState.LOCKED``.
        """
        self.set_row_state(index, RowState.AVAILABLE if enabled else RowState.DISABLED)

    def is_item_enabled(self, index: int) -> bool:
        return 0 <= index < len(self._states) and self._states[index] is not RowState.DISABLED

    def count(self) -> int:
        return len(self._labels)

    def current_index(self) -> int:
        return self._current_index

    def label(self, index: int) -> str:
        if not (0 <= index < len(self._labels)):
            return ""
        return self._labels[index]

    def tooltip(self, index: int) -> str:
        if 0 <= index < len(self._tooltips):
            return self._tooltips[index]
        return ""

    def tab_rect(self, index: int) -> QRect:
        self._ensure_layout()
        if 0 <= index < len(self._rects):
            return QRect(self._rects[index])
        return QRect()

    def _row_height_for_metrics(self) -> int:
        if self._row_height:
            return self._row_height
        metrics = self._label_metrics()
        self._row_height = metrics.height() + self._ROW_PADDING_PX * 2
        return self._row_height

    def _row_height_of(self, index: int) -> int:
        """Row ``index``'s height: one line, or two where its label wraps."""

        if not self.wraps_labels():
            return self._row_height_for_metrics()
        return self._label_lines_height(index) + self._ROW_PADDING_PX * 2

    def _reserved_extra_before(self, index: int) -> int:
        """Vertical space reserved above a row before its own height.

        A captioned boundary and an intra-band sub-caption are mutually
        exclusive at one index, and a band caption supersedes a
        sub-caption. The layout and both size hints read this one function
        so their totals cannot drift. A band caption keeps its block while its band is
        folded (the caption is what unfolds it); any other reservation above
        a hidden row is dropped with the row.
        """
        if index in self._captions:
            return self._caption_block_height()
        if not self.is_row_visible(index):
            return 0
        if index in self._sub_captions:
            return self._sub_caption_block_height()
        return 0

    def _reserved_extra_total(self) -> int:
        return sum(
            self._reserved_extra_before(i) for i in range(len(self._labels))
        )

    def _visible_row_count(self) -> int:
        return sum(1 for i in range(len(self._labels)) if self.is_row_visible(i))

    def sizeHint(self) -> QSize:
        return QSize(
            self.fixed_width(),
            self._TOP_OFFSET_PX
            + max(
                self._row_height_for_metrics(),
                sum(
                    self._row_height_of(i)
                    for i in range(len(self._labels))
                    if self.is_row_visible(i)
                ),
            )
            + self._reserved_extra_total(),
        )

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._mark_layout_dirty()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._mark_layout_dirty()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._row_height = 0
            self._mark_layout_dirty()
            self.updateGeometry()

    def _mark_layout_dirty(self) -> None:
        for i in range(len(self._rects)):
            self._rects[i] = QRect()
        self._layout_valid = False
        self.update()

    def _ensure_layout(self) -> None:
        if self.width() <= 0 or not self._labels:
            return
        if not self._layout_valid or any(rect.isNull() for rect in self._rects):
            self._layout_items()

    def _layout_items(self) -> None:
        width = self.width()
        if width <= 0 or not self._labels:
            return
        y = self._TOP_OFFSET_PX
        for i in range(len(self._labels)):
            y += self._reserved_extra_before(i)
            if self.is_row_visible(i):
                row_height = self._row_height_of(i)
                self._rects[i] = QRect(0, y, width, row_height)
                y += row_height
            else:
                # A hidden row keeps its y so a caption painted above it
                # still lands in the right place, but takes no height and
                # answers no hit test.
                self._rects[i] = QRect(0, y, width, 0)
        self._layout_valid = True

    def _surface_color(self) -> QColor:
        window = self.palette().color(QPalette.Window)
        luminance = (
            window.red() * 299 + window.green() * 587 + window.blue() * 114
        ) / 1000
        if luminance < 128:
            return window.lighter(115)
        return window.darker(105)

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        painter.fillRect(self.rect(), self._surface_color())
        if not self._labels:
            return
        self._ensure_layout()
        for index in range(len(self._labels)):
            self._paint_band_caption(painter, index)
            self._paint_sub_caption_before(painter, index)
            self._paint_item(painter, index)

    def _paint_band_caption(self, painter: QStylePainter, index: int) -> None:
        text = self._captions.get(index)
        if not text:
            return
        rect = self._rects[index]
        if rect.isNull():
            return
        font = self._caption_font()
        line_height = QFontMetrics(font).height()
        caption_rect = QRect(
            self._TEXT_PADDING_PX,
            rect.y() - self._caption_block_height() + tokens.band_caption_top_gap_px,
            max(1, rect.width() - self._TEXT_PADDING_PX * 2),
            line_height * self._CAPTION_MAX_LINES,
        )
        painter.save()
        painter.setFont(font)
        painter.setPen(self._band_caption_qcolor())
        band = self._band_keys.get(index)
        if band is not None:
            text = f"{'▸' if band in self._collapsed_bands else '▾'} {text}"
        # Multi-word captions wrap rather than clipping at the sidebar's right
        # edge; single-word captions stay on one line and sit vertically
        # centred in the reserved block.
        painter.drawText(
            caption_rect,
            int(Qt.AlignVCenter | Qt.AlignLeft | Qt.TextWordWrap),
            text,
        )
        painter.restore()

    def _caption_rect(self, index: int) -> QRect:
        rect = self._rects[index]
        if rect.isNull() or index not in self._captions:
            return QRect()
        return QRect(
            0,
            rect.y() - self._caption_block_height(),
            rect.width(),
            self._caption_block_height(),
        )

    def _caption_band_at(self, pos: QPoint) -> str | None:
        self._ensure_layout()
        for index, key in self._band_keys.items():
            if index in self._captions and self._caption_rect(index).contains(pos):
                return key
        return None

    def _paint_sub_caption_before(
        self, painter: QStylePainter, index: int
    ) -> None:
        text = self._sub_captions.get(index)
        if not text:
            return
        rect = self._rects[index]
        if rect.isNull():
            return
        font = self._sub_caption_font()
        line_height = QFontMetrics(font).height()
        indent = self._TEXT_PADDING_PX + tokens.sub_band_caption_indent_px
        caption_rect = QRect(
            indent,
            rect.y()
            - self._sub_caption_block_height()
            + tokens.band_caption_top_gap_px,
            max(1, rect.width() - indent - self._TEXT_PADDING_PX),
            line_height * self._CAPTION_MAX_LINES,
        )
        painter.save()
        painter.setFont(font)
        # Muted theme text tone, a clear step below the band caption's full
        # brightness; the dimmer colour plus the left indent carry the
        # subordination, not weight alone (invisible at 9 px).
        painter.setPen(self._muted_qcolor())
        painter.drawText(
            caption_rect,
            int(Qt.AlignVCenter | Qt.AlignLeft | Qt.TextWordWrap),
            text,
        )
        painter.restore()

    def _muted_qcolor(self) -> QColor:
        """The theme-derived muted color captions and the lock glyph paint with.

        With a theme broker this follows the active napari theme. Without
        one, as in headless construction, it falls back to the palette role,
        which is the only color available when there is no theme source to
        read.
        """
        if self._theme_broker is not None:
            return muted_qcolor_for_theme(self._theme_broker.current_theme)
        return self.palette().color(QPalette.Disabled, QPalette.WindowText)

    def _band_caption_qcolor(self) -> QColor:
        """The brighter tone the top-level band captions paint with.

        A band caption anchors a sidebar section, so it reads in the
        theme's full-opacity text tone, a clear step above the muted,
        indented sub-band caption beneath it. Falls back to the active
        palette text role when no theme broker is present (headless
        construction).
        """
        if self._theme_broker is not None:
            return foreground_qcolor_for_theme(self._theme_broker.current_theme)
        return self.palette().color(QPalette.Active, QPalette.WindowText)

    def _muted_pen_color(self) -> QColor:
        return self._muted_qcolor()

    def _paint_item(self, painter: QStylePainter, index: int) -> None:
        rect = self._rects[index]
        if rect.isNull() or rect.height() == 0:
            return
        is_active = index == self._current_index
        state = self._states[index]
        is_disabled = state is RowState.DISABLED
        is_hover = index == self._hover_index and not is_active and not is_disabled
        pill_rect = rect.adjusted(
            self._PILL_INSET_X_PX,
            self._PILL_INSET_Y_PX,
            -self._PILL_INSET_X_PX,
            -self._PILL_INSET_Y_PX,
        )
        if is_active or is_hover:
            fill = QColor(self.palette().color(QPalette.Highlight))
            if is_hover:
                fill.setAlpha(self._HOVER_PILL_ALPHA)
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setBrush(fill)
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(
                pill_rect,
                self._PILL_CORNER_RADIUS_PX,
                self._PILL_CORNER_RADIUS_PX,
            )
            painter.restore()

        text_rect = rect.adjusted(
            self._TEXT_PADDING_PX + self._numeral_slot_width(), 0, -self._TEXT_PADDING_PX, 0
        )
        numeral = self._numerals.get(index)
        if numeral is not None:
            # The step number sits in its own slot before the label, bold
            # and muted, so the rail reads as a numbered sequence.
            numeral_rect = rect.adjusted(self._TEXT_PADDING_PX, 0, 0, 0)
            painter.save()
            font = self.font()
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(
                self.palette().color(QPalette.HighlightedText)
                if is_active
                else self._muted_pen_color()
            )
            # Level with the label's first line when the label wraps.
            painter.drawText(
                numeral_rect.adjusted(0, self._ROW_PADDING_PX, 0, 0),
                int(Qt.AlignTop | Qt.AlignLeft),
                str(numeral),
            )
            painter.restore()
        painter.save()
        if is_active:
            font = self.font()
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(self.palette().color(QPalette.HighlightedText))
        elif is_disabled:
            painter.setFont(self.font())
            painter.setPen(self._muted_pen_color())
        else:
            # A LOCKED row keeps the full-strength label of a reachable stage;
            # its lock glyph, not a dimmed name, marks it as gated. Only a
            # DISABLED (unreachable) row is muted, so the two read differently.
            painter.setFont(self.font())
            painter.setPen(self.palette().color(QPalette.WindowText))
        painter.drawText(
            text_rect.adjusted(0, self._ROW_PADDING_PX, 0, 0),
            int(Qt.AlignTop | Qt.AlignLeft | Qt.TextWordWrap),
            self.label(index),
        )
        painter.restore()

    def _item_at(self, pos: QPoint) -> int:
        self._ensure_layout()
        for index, rect in enumerate(self._rects):
            if rect.contains(pos):
                return index
        return -1

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        pos = event.pos() if hasattr(event, "pos") else event.position().toPoint()
        band = self._caption_band_at(pos)
        if band is not None:
            self.set_band_collapsed(band, not self.band_collapsed(band))
            return
        index = self._item_at(pos)
        if index < 0 or not self.is_selectable(index):
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.MouseFocusReason)
        if index != self._current_index:
            self._current_index = index
            self.update()
            self.currentChanged.emit(index)

    def keyPressEvent(self, event) -> None:
        if not self._labels:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key_Up, Qt.Key_Down):
            count = len(self._labels)
            step = -1 if key == Qt.Key_Up else 1
            # Skip past disabled items so arrow navigation never lands on one.
            new_index = (self._current_index + step) % count
            for _ in range(count):
                if self.is_selectable(new_index):
                    break
                new_index = (new_index + step) % count
            self._activate(new_index)
            return
        if key == Qt.Key_Home:
            self._activate(next((i for i in range(len(self._labels)) if self.is_selectable(i)), 0))
            return
        if key == Qt.Key_End:
            self._activate(
                next(
                    (i for i in range(len(self._labels) - 1, -1, -1) if self.is_selectable(i)),
                    len(self._labels) - 1,
                )
            )
            return
        super().keyPressEvent(event)

    def _activate(self, index: int) -> None:
        if not (0 <= index < len(self._labels)):
            return
        if not self.is_selectable(index):
            return
        if index == self._current_index:
            return
        self._current_index = index
        self.update()
        self.currentChanged.emit(index)

    def event(self, event) -> bool:
        etype = event.type()
        if etype == QEvent.ToolTip:
            pos = event.pos()
            index = self._item_at(pos)
            if index >= 0 and self._tooltips[index]:
                QToolTip.showText(
                    event.globalPos(), _wrapped_tooltip(self._tooltips[index]), self
                )
            else:
                QToolTip.hideText()
                event.ignore()
            return True
        if etype == QEvent.HoverMove:
            pos = (
                event.position().toPoint()
                if hasattr(event, "position")
                else event.pos()
            )
            index = self._item_at(pos)
            if index != self._hover_index:
                self._hover_index = index
                self.update()
        elif etype == QEvent.HoverLeave:
            if self._hover_index != -1:
                self._hover_index = -1
                self.update()
        return super().event(event)


class WorkflowSidebarStrip(QWidget):
    """Vertical sidebar + content stack, QTabWidget-shaped API."""

    currentChanged = Signal(int)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        theme_broker=None,
    ) -> None:
        super().__init__(parent)
        self._bar = WorkflowSidebar(parent=self, theme_broker=theme_broker)
        self._stack = QStackedWidget(self)
        self._keys: dict[int, str] = {}
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(tokens.workflow_sidebar_content_gap_px)
        outer.addWidget(self._bar, 0)
        outer.addWidget(self._stack, 1)
        self._bar.currentChanged.connect(self._on_bar_changed)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._bar.set_available_width(self.width())

    def _on_bar_changed(self, index: int) -> None:
        if index < 0 or index >= self._stack.count():
            return
        if self._stack.currentIndex() != index:
            self._stack.setCurrentIndex(index)
        self.currentChanged.emit(index)

    def addTab(
        self,
        widget: QWidget,
        label: str,
    ) -> int:
        index = self._stack.count()
        self._stack.addWidget(widget)
        self._bar.add_tab(label)
        if index == 0:
            self._stack.setCurrentIndex(0)
        return index

    def setBandCaption(self, index: int, text: str) -> None:
        self._bar.add_band_caption(index, text)

    def bandCaption(self, index: int) -> str:
        return self._bar.band_caption(index)

    def setSubCaptionBefore(self, index: int, text: str) -> None:
        self._bar.add_sub_caption_before(index, text)

    def subCaptionBefore(self, index: int) -> str:
        return self._bar.sub_caption_before(index)

    def setRowState(self, index: int, state) -> None:
        self._bar.set_row_state(index, state)

    def holdRows(self, open_index: int) -> None:
        self._bar.hold_rows(open_index)

    def releaseRows(self) -> None:
        self._bar.release_rows()

    def rowsHeld(self) -> bool:
        return self._bar.rows_held()

    def setNumeral(self, index: int, numeral: int | None) -> None:
        self._bar.set_numeral(index, numeral)

    def setRowVisible(self, index: int, visible: bool) -> None:
        self._bar.set_row_visible(index, visible)

    def setBandKey(self, index: int, key: str) -> None:
        self._bar.set_band_key(index, key)

    def band_collapsed(self, key: str) -> bool:
        return self._bar.band_collapsed(key)

    def set_band_collapsed(self, key: str, collapsed: bool) -> None:
        self._bar.set_band_collapsed(key, collapsed)

    def visible_titles(self) -> list[str]:
        return self._bar.visible_labels()

    def numerals(self) -> list[int | None]:
        return self._bar.visible_numerals()

    def setTabKey(self, index: int, key: str) -> None:
        self._keys[index] = key

    def current_key(self) -> str | None:
        return self._keys.get(self._bar.current_index())

    def rowState(self, index: int):
        return self._bar.row_state(index)

    def isTabSelectable(self, index: int) -> bool:
        return self._bar.is_selectable(index)

    def count(self) -> int:
        return self._stack.count()

    def widget(self, index: int) -> QWidget | None:
        return self._stack.widget(index)

    def currentIndex(self) -> int:
        return self._bar.current_index()

    def currentWidget(self) -> QWidget | None:
        return self._stack.currentWidget()

    def setCurrentIndex(self, index: int) -> None:
        if index < 0 or index >= self._stack.count():
            return
        if self._bar.current_index() == index:
            return
        changed = self._bar.set_current_index(index)
        if not changed:
            return
        self._stack.setCurrentIndex(index)
        self.currentChanged.emit(index)

    def tabText(self, index: int) -> str:
        return self._bar.label(index)

    def setTabToolTip(self, index: int, tooltip: str) -> None:
        self._bar.set_tooltip(index, tooltip)

    def setTabEnabled(self, index: int, enabled: bool) -> None:
        self._bar.set_item_enabled(index, enabled)

    def isTabEnabled(self, index: int) -> bool:
        return self._bar.is_item_enabled(index)

    def tabToolTip(self, index: int) -> str:
        return self._bar.tooltip(index)

    def tabRect(self, index: int) -> QRect:
        return self._bar.tab_rect(index)

    def usesScrollButtons(self) -> bool:
        return False

    def documentMode(self) -> bool:
        return False

    def elideMode(self):
        return Qt.ElideNone

    def bar(self) -> WorkflowSidebar:
        return self._bar
