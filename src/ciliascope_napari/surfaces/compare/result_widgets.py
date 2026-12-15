"""Structured result widgets for the Compare dock."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qtpy.QtCore import QPointF, QRect, Qt
from qtpy.QtGui import QFont, QFontMetrics, QTextLayout, QTextOption
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QListWidget,
    QSizePolicy,
    QStyle,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


class KeyValueRows(QTableWidget):
    """A compact two-column table of selectable result rows."""

    max_height_px: int | None = None
    row_height_px = 34
    # Room above and below a wrapped value beyond what its lines need, so a
    # multi-line row reads with the spacing of the one-line rows around it.
    row_vertical_padding_px = 12

    def __init__(self, parent=None) -> None:
        super().__init__(0, 2, parent)
        self._text = ""
        self._rows: tuple[tuple[str, str], ...] = ()
        self._resizing_rows = False
        self.setProperty("ciliascope_result_block", True)
        self.setWordWrap(True)
        self.setShowGrid(True)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.horizontalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.verticalHeader().setDefaultSectionSize(self.row_height_px)
        allow_narrow_width(self)
        self.setFixedHeight(0)
        # A column's width changes without the table resizing when the
        # vertical scroll bar comes or goes, and the value column stretches
        # into what is left; each such change re-wraps every row.
        self.horizontalHeader().sectionResized.connect(self._on_column_resized)

    def text(self) -> str:
        """Return the visible structured text for tests and accessibility."""

        return self._text

    def rows(self) -> tuple[tuple[str, str], ...]:
        """Return the exact displayed rows for export."""

        return self._rows

    def set_rows(self, rows: Sequence[tuple[str, str]]) -> None:
        self._rows = tuple(rows)
        self.clearContents()
        self.setRowCount(len(self._rows))
        self._text = _format_rows(self._rows)
        self.setVisible(bool(rows))
        self.setAccessibleName("Structured comparison result rows")
        self.setAccessibleDescription(self._text)
        for row_index, (label, value) in enumerate(self._rows):
            self.setItem(row_index, 0, _read_only_item(label))
            self.setItem(row_index, 1, _read_only_item(value))
        self._resize_rows_to_content()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._resize_rows_to_content()

    def _on_column_resized(self, _index: int, _old: int, _new: int) -> None:
        self._resize_rows_to_content()

    def _resize_rows_to_content(self) -> None:
        if self._resizing_rows:
            return
        self._resizing_rows = True
        try:
            # Fitting the rows can show or hide the scroll bar, which narrows
            # or widens the value column; fit again until the widths settle.
            for _ in range(3):
                widths = (self.columnWidth(0), self.columnWidth(1))
                self._fit_row_heights()
                if (self.columnWidth(0), self.columnWidth(1)) == widths:
                    break
            else:
                # Still moving after three fits: size the rows once more for
                # the widths the view has now, so no row is left sized for a
                # column width it no longer has.
                self._fit_row_heights()
        finally:
            self._resizing_rows = False

    def _fit_row_heights(self) -> None:
        for row_index in range(min(len(self._rows), self.rowCount())):
            self.setRowHeight(row_index, self._height_for_row(row_index))
        self._update_fixed_height()
        self.updateGeometries()

    def _height_for_row(self, row_index: int) -> int:
        return max(
            self._height_for_cell(row_index, 0),
            self._height_for_cell(row_index, 1),
            self.row_height_px,
        )

    def _height_for_cell(self, row_index: int, column: int) -> int:
        """The row height that shows this cell's whole text, laid out as the view draws it.

        The text is wrapped at the width the style gives the item's text
        (the cell less the stylesheet's padding) less the margin the item
        draws inside it, with the item's own font, by the same word-wrapping
        text layout the view paints with. The delegate's size hint is not
        used: under a stylesheet with cell padding it wraps at a width the
        padding has not been taken from, so a row sized from it is a line
        short and the view elides the text it no longer has room for.
        """

        index = self.model().index(row_index, column)
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        cell_height_px = 100_000
        option.rect = QRect(0, 0, self.columnWidth(column), cell_height_px)
        self.itemDelegateForIndex(index).initStyleOption(option, index)
        option.features |= QStyleOptionViewItem.ViewItemFeature.WrapText
        style = self.style()
        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, option, self)
        text_margin_px = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, None, self) + 1
        line_width_px = max(text_rect.width() - 2 * text_margin_px, 1)
        vertical_chrome_px = cell_height_px - text_rect.height()
        # The grid line is drawn inside the row, below the cell.
        grid_px = 1 if self.showGrid() else 0
        text_height_px = _wrapped_text_height(option.text, option.font, line_width_px)
        return text_height_px + vertical_chrome_px + grid_px + self.row_vertical_padding_px

    def _update_fixed_height(self) -> None:
        if self.rowCount() == 0:
            self.setFixedHeight(0)
            self.updateGeometry()
            return
        frame_px = 2 * self.frameWidth()
        rows_px = sum(self.rowHeight(index) for index in range(self.rowCount()))
        height = rows_px + frame_px + 2
        if self.max_height_px is not None:
            height = min(height, self.max_height_px)
        self.setFixedHeight(height)
        self.updateGeometry()


def _read_only_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    return item


def _wrapped_text_height(text: str, font: QFont, line_width_px: int) -> int:
    """Height of ``text`` word-wrapped at ``line_width_px``, as an item view lays it out."""

    layout = QTextLayout(text, font)
    text_option = QTextOption()
    text_option.setWrapMode(QTextOption.WrapMode.WordWrap)
    layout.setTextOption(text_option)
    height = 0.0
    layout.beginLayout()
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(line_width_px)
        line.setPosition(QPointF(0.0, height))
        height += line.height()
    layout.endLayout()
    return math.ceil(height)


def _wrap_words(text: str, width_px: int, metrics: QFontMetrics) -> str:
    """Break ``text`` between words into lines no wider than ``width_px`` where a word allows."""

    lines: list[str] = []
    for word in text.split():
        if lines and metrics.horizontalAdvance(f"{lines[-1]} {word}") <= width_px:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return "\n".join(lines)


def _format_rows(rows: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join(f"{label}\n{value}" for label, value in rows)


__all__ = ["KeyValueRows"]


class GroupTable(QTableWidget):
    """A read-only table with a header row; the per-group readout of one result."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionMode(QTableWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.verticalHeader().setVisible(False)
        self.setSizeAdjustPolicy(QTableWidget.AdjustToContents)
        self.horizontalHeader().setStretchLastSection(False)
        # Every row is shown, so the table never scrolls down; a table wider
        # than the page scrolls sideways, and its height leaves room for that
        # scroll bar so it never covers the last row.
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._headers: tuple[str, ...] = ()
        self._fitting = False

    def set_table(self, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        self.clear()
        self._headers = tuple(headers)
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column_index, text in enumerate(row):
                self.setItem(row_index, column_index, _read_only_item(text))
        self._fit_columns()
        self.resizeRowsToContents()
        self._fit_height()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_columns()
        self._fit_height()

    def _fit_columns(self) -> None:
        """Size each column to its contents, wrapping headers when the table is too wide.

        A header longer than its column's cells (the kind of interval beside
        a difference, say) would otherwise set the column's width and push
        the last columns past the page. When the one-line headers do not fit
        the view, each header is broken between words onto as many lines as
        its cells' width needs; every word of it stays.
        """

        if self._fitting or not self._headers:
            return
        self._fitting = True
        try:
            self.setHorizontalHeaderLabels(list(self._headers))
            self.resizeColumnsToContents()
            if self.horizontalHeader().length() <= self.viewport().width():
                return
            metrics = self.horizontalHeader().fontMetrics()
            self.setHorizontalHeaderLabels(
                [
                    _wrap_words(header, self.sizeHintForColumn(column), metrics)
                    for column, header in enumerate(self._headers)
                ]
            )
            self.resizeColumnsToContents()
        finally:
            self._fitting = False

    def _fit_height(self) -> None:
        header_height = self.horizontalHeader().height()
        body = sum(self.rowHeight(index) for index in range(self.rowCount()))
        frame = 2 * self.frameWidth()
        overflows = self.horizontalHeader().length() > self.width() - frame
        scroll_bar = self.horizontalScrollBar().sizeHint().height() if overflows else 0
        height = header_height + body + frame + scroll_bar
        if height != self.height():
            self.setFixedHeight(height)

    def text(self) -> str:
        """The table as tab-separated lines, each header on one line however it is drawn."""

        lines = [
            "\t".join(
                self.horizontalHeaderItem(c).text().replace("\n", " ")
                for c in range(self.columnCount())
            )
        ]
        for row in range(self.rowCount()):
            lines.append(
                "\t".join(
                    self.item(row, column).text() if self.item(row, column) else ""
                    for column in range(self.columnCount())
                )
            )
        return "\n".join(lines)


class _CurrentPageStack(QWidget):
    """Pages of which one shows, sized to the page that shows.

    Qt's stacked widget asks for the height of its tallest page at the
    current width, so one measurement with a long readout would stretch
    every other page's plot and push that page's table under the fold. Here
    the pages that are not showing are hidden, and a hidden widget takes no
    part in its layout's size.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._pages: list[QWidget] = []
        self._current = -1

    def addWidget(self, page: QWidget) -> None:
        page.setParent(self)
        page.setVisible(False)
        self._layout.addWidget(page)
        self._pages.append(page)
        if self._current < 0:
            self.setCurrentIndex(0)

    def removeWidget(self, page: QWidget) -> None:
        index = self._pages.index(page)
        shown = self.currentWidget()
        self._layout.removeWidget(page)
        self._pages.pop(index)
        page.setVisible(False)
        if shown is page:
            self._current = -1
            self.setCurrentIndex(min(index, len(self._pages) - 1))
        else:
            self._current = self._pages.index(shown) if shown is not None else -1

    def count(self) -> int:
        return len(self._pages)

    def widget(self, index: int) -> QWidget | None:
        return self._pages[index] if 0 <= index < len(self._pages) else None

    def currentIndex(self) -> int:
        return self._current

    def currentWidget(self) -> QWidget | None:
        return self.widget(self._current)

    def setCurrentIndex(self, index: int) -> None:
        # A list with nothing chosen reports row -1; the page stays as it is.
        if not 0 <= index < len(self._pages) or index == self._current:
            return
        previous = self.currentWidget()
        self._current = index
        if previous is not None:
            previous.setVisible(False)
        self._pages[index].setVisible(True)


class ResultPages(QWidget):
    """One page per measurement, picked from a list that shows every name.

    A list on the left names every measurement at once and the page on the
    right is the one chosen. A tab strip would hide the names past the
    window's width behind scroll arrows, showing four of ten measurements.
    """

    list_max_width_px = 260

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.names = QListWidget(self)
        self.names.setAccessibleName("Measurements with a result")
        self.names.setSelectionMode(QAbstractItemView.SingleSelection)
        self.names.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # A name longer than the list is wide wraps to a second line rather
        # than being cut off.
        self.names.setWordWrap(True)
        self.names.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.pages = _CurrentPageStack(self)
        self.pages.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.names)
        layout.addWidget(self.pages, 1)
        self.names.currentRowChanged.connect(self.pages.setCurrentIndex)
        self._fit_names()

    def add_page(self, page: QWidget, name: str) -> None:
        self.pages.addWidget(page)
        self.names.addItem(name)
        self.names.item(self.names.count() - 1).setToolTip(name)
        if self.names.currentRow() < 0:
            self.names.setCurrentRow(0)
        self._fit_names()

    def clear(self) -> None:
        while self.pages.count():
            page = self.pages.widget(0)
            self.pages.removeWidget(page)
            page.deleteLater()
        self.names.clear()
        self._fit_names()

    def count(self) -> int:
        return self.pages.count()

    def widget(self, index: int) -> QWidget:
        return self.pages.widget(index)

    def page_names(self) -> tuple[str, ...]:
        return tuple(self.names.item(row).text() for row in range(self.names.count()))

    def current_index(self) -> int:
        return self.pages.currentIndex()

    def set_current_index(self, index: int) -> None:
        self.names.setCurrentRow(index)

    def _fit_names(self) -> None:
        # With one measurement there is nothing to pick, and the page takes
        # the whole width.
        self.names.setVisible(self.names.count() > 1)
        # Wide enough for the longest name up to a fixed cap, past which the
        # name wraps, so the page keeps most of the width.
        content = self.names.sizeHintForColumn(0) + 2 * self.names.frameWidth() + 12
        self.names.setFixedWidth(max(120, min(self.list_max_width_px, content)))
