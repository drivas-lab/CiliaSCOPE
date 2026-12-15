"""List-item review queue widget for narrow dock panes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeyEvent, QPainter
from qtpy.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role

# The review queue is a user-resizable panel: a draggable handle at the
# bottom lets the annotator lengthen the visible list when working a long
# queue. The height is clamped so the surrounding controls can never be
# pushed out of reach (minimum) and the batch/reset actions are never
# shoved off the dock (maximum).
QUEUE_MIN_HEIGHT_PX = 170
QUEUE_MAX_HEIGHT_PX = 560
QUEUE_DEFAULT_HEIGHT_PX = 240
# Until the annotator drags the handle, the queue is only as tall as its
# rows (up to the default), so a short queue leaves no empty band below it.
_QUEUE_FIT_MIN_HEIGHT_PX = 48
_QUEUE_GRIP_HEIGHT_PX = 9


def _event_global_y(event) -> int:
    """Read a mouse event's global y across Qt5/Qt6 bindings."""
    global_position = getattr(event, "globalPosition", None)
    if global_position is not None:
        return int(global_position().toPoint().y())
    return int(event.globalPos().y())


class _QueueResizeGrip(QWidget):
    """Full-width drag handle that resizes the review queue vertically."""

    def __init__(self, view: ReviewQueueView) -> None:
        super().__init__(view)
        self._view = view
        self.setObjectName("reviewQueueResizeGrip")
        self.setFixedHeight(_QUEUE_GRIP_HEIGHT_PX)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Drag to resize the review queue.")
        self._drag_start_y: int | None = None
        self._drag_start_height: int | None = None

    def mousePressEvent(self, event) -> None:
        self._drag_start_y = _event_global_y(event)
        self._drag_start_height = self._view.queue_height()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start_y is None or self._drag_start_height is None:
            return
        delta = _event_global_y(event) - self._drag_start_y
        self._view.set_queue_height(self._drag_start_height + delta)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_start_y = None
        self._drag_start_height = None
        event.accept()

    def paintEvent(self, _event) -> None:
        # A row of grip dots centred under the list, the common sign of a
        # handle that drags, with a hairline across the full width so the
        # handle reads as the list's bottom edge.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.GlobalColor.gray)
        width = self.width()
        mid = self.height() // 2
        painter.drawRect(0, 0, width, 1)
        for index in range(5):
            painter.drawEllipse(width // 2 - 16 + index * 8, mid - 1, 3, 3)
        painter.end()


def build_review_filter_row(
    parent: QWidget,
    filters: Sequence[tuple[str, str, str]],
    *,
    active_filter: str,
) -> tuple[QHBoxLayout, QButtonGroup, dict[str, QPushButton]]:
    """One row of mutually exclusive queue filters, the active one filled.

    ``filters`` holds ``(filter_id, label, tooltip)``. The checked button
    takes the primary role and the others the secondary role, so the
    filter in force is visible at a glance, as the mask target row shows
    its active target.
    """

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(2)
    group = QButtonGroup(parent)
    group.setExclusive(True)
    buttons: dict[str, QPushButton] = {}
    for filter_id, label, tooltip in filters:
        button = set_button_role(QPushButton(label, parent), "secondary")
        button.setCheckable(True)
        button.setToolTip(tooltip)
        button.setProperty("filter_id", filter_id)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.toggled.connect(
            lambda checked, b=button: set_button_role(
                b, "primary" if checked else "secondary"
            )
        )
        group.addButton(button)
        buttons[filter_id] = button
        row.addWidget(button)
    buttons[active_filter].setChecked(True)
    return row, group, buttons


def build_review_sort_row(
    parent: QWidget, *, tooltip: str
) -> tuple[QHBoxLayout, DockComboBox]:
    """A labelled "Sort by" picker: by review state or by number."""

    combo = DockComboBox(parent)
    for sort_id, label in (("state", "Review state"), ("id", "Number")):
        combo.addItem(label, sort_id)
    combo.setToolTip(tooltip)
    combo.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    sort_label = QLabel("Sort by", parent)
    sort_label.setToolTip(tooltip)
    sort_label.setBuddy(combo)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(sort_label, 0)
    row.addWidget(combo, 0)
    row.addStretch(1)
    return row, combo


@dataclass(frozen=True)
class ReviewItem:
    """One row in a review queue."""

    item_id: int
    title: str
    state: str
    secondary: str
    values: tuple[str, ...] = field(default_factory=tuple)


class _SelectedRow:
    def __init__(self, row: int) -> None:
        self._row = int(row)

    def row(self) -> int:
        return self._row


class _SelectionModel:
    def __init__(self, view: ReviewQueueView) -> None:
        self._view = view

    def selectedRows(self) -> list[_SelectedRow]:
        return [_SelectedRow(row) for row in self._view.selected_rows()]


class _ReviewQueueRow(QFrame):
    def __init__(self, view: ReviewQueueView, row_index: int, item: ReviewItem) -> None:
        super().__init__(view)
        self._view = view
        self._row_index = int(row_index)
        self.setObjectName("reviewQueueRow")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(1)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)
        title = QLabel(item.title, self)
        title.setObjectName("reviewQueueTitle")
        title.setWordWrap(False)
        title.setMinimumWidth(0)
        state = QLabel(item.state, self)
        state.setObjectName("reviewQueueState")
        state.setWordWrap(False)
        state.setMinimumWidth(0)
        title_row.addWidget(title, 0)
        title_row.addWidget(state, 0)
        title_row.addStretch(1)
        layout.addLayout(title_row)

        secondary = QLabel(item.secondary, self)
        secondary.setObjectName("reviewQueueSecondary")
        secondary.setWordWrap(True)
        secondary.setMinimumWidth(0)
        secondary.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(secondary)
        secondary.setVisible(bool(item.secondary))

    def set_selected(self, selected: bool) -> None:
        # The fills and text colors come from the dock stylesheet, which
        # resolves them per theme; the row only flags its selection so the
        # highlight border rule applies.
        self.setProperty("selected", bool(selected))
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self.update()

    def mousePressEvent(self, event) -> None:
        modifiers = (
            event.modifiers()
            if event is not None
            else Qt.KeyboardModifier.NoModifier
        )
        self._view._row_clicked(self._row_index, modifiers=modifiers)
        super().mousePressEvent(event)


class ReviewQueueView(QWidget):
    """Width-adaptive list-item renderer with table-like compatibility."""

    cellClicked = Signal(int, int)
    itemSelectionChanged = Signal()

    def __init__(
        self,
        *,
        tooltip: str,
        headers: Sequence[str],
        empty_text: str = "No items",
        allow_multi_select: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._headers = tuple(str(header) for header in headers)
        self._empty_text = str(empty_text)
        self._allow_multi_select = bool(allow_multi_select)
        self._items: tuple[ReviewItem, ...] = ()
        self._cell_items: list[list[QTableWidgetItem]] = []
        self._row_widgets: list[_ReviewQueueRow] = []
        self._selected_ids: set[int] = set()
        self._current_row: int | None = None
        self._selection_model = _SelectionModel(self)

        self.setToolTip(tooltip)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # The view is sized by its draggable height rather than stretching to
        # fill the dock, so the annotator controls how much vertical space the
        # queue takes.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._queue_height = QUEUE_DEFAULT_HEIGHT_PX
        self._sized_by_user = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll_area = QScrollArea(self)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll_area.setFixedHeight(self._queue_height)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._rows_container = QWidget(self._scroll_area)
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 10, 0)
        self._rows_layout.setSpacing(3)
        self.empty_label = QLabel(self._empty_text, self._rows_container)
        self.empty_label.setObjectName("reviewQueueEmpty")
        self.empty_label.setWordWrap(True)
        self.empty_label.setMinimumWidth(0)
        self.empty_label.setStyleSheet(
            "QLabel#reviewQueueEmpty {"
            " background: transparent;"
            f" color: {tokens.review_queue_text};"
            " padding: 6px 4px;"
            "}"
        )
        self._rows_layout.addWidget(self.empty_label)
        self._rows_layout.addStretch(1)
        self._scroll_area.setWidget(self._rows_container)
        outer.addWidget(self._scroll_area)

        self._resize_grip = _QueueResizeGrip(self)
        outer.addWidget(self._resize_grip)

    def queue_height(self) -> int:
        """Current height of the scrollable queue area, in pixels."""
        return self._queue_height

    def set_queue_height(self, height: int) -> None:
        """Resize the scrollable queue area, clamped to the safe range.

        The lower bound keeps the surrounding controls reachable; the upper
        bound keeps the batch and reset actions on the dock.
        """
        clamped = max(QUEUE_MIN_HEIGHT_PX, min(QUEUE_MAX_HEIGHT_PX, int(height)))
        self._sized_by_user = True
        self._apply_queue_height(clamped)

    def _apply_queue_height(self, height: int) -> None:
        if height == self._queue_height:
            return
        self._queue_height = height
        self._scroll_area.setFixedHeight(height)
        self.updateGeometry()

    def _fit_queue_height_to_rows(self) -> None:
        if self._sized_by_user:
            return
        # Summed from the rows themselves: rows inserted into a shown queue
        # are not visible until the next show pass, and the layout's own
        # size hint leaves hidden widgets out.
        margins = self._rows_layout.contentsMargins()
        spacing = max(0, self._rows_layout.spacing())
        rows = [row.sizeHint().height() for row in self._row_widgets]
        rows_height = (
            sum(rows)
            + spacing * max(0, len(rows) - 1)
            + margins.top()
            + margins.bottom()
        )
        if not rows:
            rows_height = self._rows_layout.sizeHint().height()
        self._apply_queue_height(
            max(_QUEUE_FIT_MIN_HEIGHT_PX, min(QUEUE_DEFAULT_HEIGHT_PX, rows_height))
        )

    def set_items(self, items: Sequence[ReviewItem]) -> None:
        next_items = tuple(items)
        if next_items == self._items:
            return
        previous_selection = set(self._selected_ids)
        self._clear_rows()
        self._items = next_items
        self._cell_items = [
            self._table_items_for_row(item) for item in self._items
        ]
        live_ids = {item.item_id for item in self._items}
        self._selected_ids = previous_selection & live_ids
        if self._selected_ids:
            self._current_row = self.selected_rows()[0]
        elif self._current_row is not None and self._items:
            self._current_row = min(
                self._current_row,
                len(self._items) - 1,
            )
        else:
            self._current_row = None
        self.empty_label.setVisible(not self._items)
        insert_at = max(0, self._rows_layout.count() - 1)
        for row_index, item in enumerate(self._items):
            row = _ReviewQueueRow(self, row_index, item)
            row.set_selected(item.item_id in self._selected_ids)
            self._row_widgets.append(row)
            self._rows_layout.insertWidget(insert_at + row_index, row)
        self._fit_queue_height_to_rows()
        self.itemSelectionChanged.emit()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = str(text)
        self.empty_label.setText(self._empty_text)

    def items(self) -> tuple[ReviewItem, ...]:
        return self._items

    def selected_items(self) -> tuple[ReviewItem, ...]:
        return tuple(item for item in self._items if item.item_id in self._selected_ids)

    def selected_rows(self) -> list[int]:
        return [
            row_index
            for row_index, item in enumerate(self._items)
            if item.item_id in self._selected_ids
        ]

    def row_texts(self) -> tuple[str, ...]:
        return tuple(
            " ".join(part for part in (item.title, item.state, item.secondary) if part)
            for item in self._items
        )

    def click_row(
        self,
        row: int,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> None:
        self._row_clicked(row, modifiers=modifiers)

    def rowCount(self) -> int:
        return len(self._items)

    def columnCount(self) -> int:
        return len(self._headers)

    def horizontalHeaderItem(self, column: int) -> QTableWidgetItem | None:
        if column < 0 or column >= len(self._headers):
            return None
        return QTableWidgetItem(self._headers[column])

    def item(self, row: int, column: int) -> QTableWidgetItem | None:
        if row < 0 or row >= len(self._cell_items):
            return None
        columns = self._cell_items[row]
        if column < 0 or column >= len(columns):
            return None
        return columns[column]

    def selectRow(self, row: int) -> None:
        if row < 0 or row >= len(self._items):
            return
        self._current_row = int(row)
        self._selected_ids = {self._items[row].item_id}
        self._sync_row_styles()
        self._ensure_row_visible(row)
        self.itemSelectionChanged.emit()

    def clearSelection(self) -> None:
        if not self._selected_ids:
            return
        self._selected_ids.clear()
        self._sync_row_styles()
        self.itemSelectionChanged.emit()

    def selectionModel(self) -> _SelectionModel:
        return self._selection_model

    def setSortingEnabled(self, _enabled: bool) -> None:
        return

    def _row_clicked(self, row: int, *, modifiers: Qt.KeyboardModifier) -> None:
        if row < 0 or row >= len(self._items):
            return
        self.setFocus()
        self._current_row = int(row)
        item_id = self._items[row].item_id
        if self._allow_multi_select and modifiers & Qt.KeyboardModifier.ControlModifier:
            if item_id in self._selected_ids:
                self._selected_ids.remove(item_id)
            else:
                self._selected_ids.add(item_id)
        else:
            self._selected_ids = {item_id}
        self._sync_row_styles()
        self._ensure_row_visible(row)
        self.itemSelectionChanged.emit()
        self.cellClicked.emit(row, 0)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._items:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in {Qt.Key_Down, Qt.Key_Up, Qt.Key_Home, Qt.Key_End}:
            self.selectRow(self._keyboard_target_row(key))
            event.accept()
            return
        if key in {Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space}:
            row = self._current_row if self._current_row is not None else 0
            self._row_clicked(row, modifiers=event.modifiers())
            event.accept()
            return
        if key == Qt.Key_Escape:
            self.clearSelection()
            event.accept()
            return
        super().keyPressEvent(event)

    def _keyboard_target_row(self, key: int) -> int:
        current = self._current_row
        if current is None:
            if key in {Qt.Key_Down, Qt.Key_Home}:
                return 0
            return len(self._items) - 1
        if key == Qt.Key_Home:
            return 0
        if key == Qt.Key_End:
            return len(self._items) - 1
        if key == Qt.Key_Up:
            return max(0, current - 1)
        return min(len(self._items) - 1, current + 1)

    def _ensure_row_visible(self, row: int) -> None:
        if 0 <= row < len(self._row_widgets):
            self._scroll_area.ensureWidgetVisible(self._row_widgets[row])

    def _clear_rows(self) -> None:
        for row_widget in self._row_widgets:
            self._rows_layout.removeWidget(row_widget)
            row_widget.setParent(None)
            row_widget.deleteLater()
        self._row_widgets = []

    def _sync_row_styles(self) -> None:
        for item, row_widget in zip(self._items, self._row_widgets, strict=False):
            row_widget.set_selected(item.item_id in self._selected_ids)

    def _table_items_for_row(self, item: ReviewItem) -> list[QTableWidgetItem]:
        values = (item.title, item.state, *item.values)
        padded = (
            *values,
            *("" for _ in range(max(0, len(self._headers) - len(values)))),
        )
        cells: list[QTableWidgetItem] = []
        for value in padded[: len(self._headers)]:
            cell = QTableWidgetItem(str(value))
            cell.setData(Qt.ItemDataRole.UserRole, item.item_id)
            cells.append(cell)
        return cells
