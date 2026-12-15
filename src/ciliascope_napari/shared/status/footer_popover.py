"""Click-to-expand popover for the dock status footer.

The footer status label renders one elided line. A blocker or runtime
error may carry more text than fits: a full file path, a stack trace,
the underlying exception message. The annotator needs the full text
without leaving napari. Clicking the footer (only when the active
status source resolves to the warning tier) opens an anchored popover
above the label that renders the full message and offers a Copy
button. Multi-line content (tracebacks) renders in a scrollable
monospace text area; single-line content renders in a wrap-aware label.

A session-scoped ``RecentErrorsLog`` ring buffer captures each
``runtime_error`` event as it fires through ``StatusAggregator``; the
popover surfaces a ``Show recent errors`` link for traceback-shaped
runtime_error content so the annotator can walk back through prior
errors that scrolled off the footer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

from qtpy.QtCore import Qt
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_BLOCKER_POPOVER_WIDTH_PX = 320
_TRACEBACK_POPOVER_WIDTH_PX = 420
_TRACEBACK_POPOVER_MAX_HEIGHT_PX = 240
_RECENT_ERRORS_CAPACITY = 25


@dataclass(frozen=True)
class RecentErrorEntry:
    """One captured ``runtime_error`` footer event."""

    timestamp: datetime
    source: str
    message: str

    def first_line(self) -> str:
        for line in self.message.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
        return self.message.strip()


class RecentErrorsLog:
    """Session-scoped ring buffer of ``runtime_error`` footer events."""

    def __init__(self, *, capacity: int = _RECENT_ERRORS_CAPACITY) -> None:
        self._entries: deque[RecentErrorEntry] = deque(maxlen=capacity)

    def record(self, source: str, message: str) -> None:
        if not message.strip():
            return
        entry = RecentErrorEntry(
            timestamp=datetime.now(timezone.utc),
            source=source,
            message=message,
        )
        self._entries.append(entry)

    def entries(self) -> list[RecentErrorEntry]:
        """Return entries in newest-first order."""

        return list(reversed(self._entries))

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def _is_multiline(message: str) -> bool:
    return "\n" in message.strip()


class StatusFooterPopover(QFrame):
    """Anchored popover that renders a footer status message in full.

    The popover sizes itself to the message shape: a short, single-line
    message gets a compact wrap-aware label; multi-line content (a
    traceback, a stack frame list) gets a scrollable monospace text
    area capped at a readable height. A Copy button covers the
    clipboard need for both shapes. A ``Show recent errors`` button
    appears only when the popover is rendering a traceback-shaped
    runtime_error and the recent-errors log is non-empty.
    """

    def __init__(
        self,
        *,
        message: str,
        recent_errors: RecentErrorsLog | None = None,
        is_runtime_error: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        self.setObjectName("statusFooterPopover")
        self._message = message
        self._recent_errors = recent_errors
        self._recent_errors_view: _RecentErrorsView | None = None
        self._build_ui(is_runtime_error=is_runtime_error)

    def _build_ui(self, *, is_runtime_error: bool) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        multiline = _is_multiline(self._message)
        if multiline:
            self.setMinimumWidth(_TRACEBACK_POPOVER_WIDTH_PX)
            text_edit = QPlainTextEdit(self)
            text_edit.setReadOnly(True)
            text_edit.setPlainText(self._message)
            text_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
            text_edit.setMaximumHeight(_TRACEBACK_POPOVER_MAX_HEIGHT_PX)
            text_edit.setStyleSheet(
                "QPlainTextEdit { font-family: monospace; }"
            )
            self._body_widget: QWidget = text_edit
            layout.addWidget(text_edit)
        else:
            self.setMinimumWidth(_BLOCKER_POPOVER_WIDTH_PX)
            self.setMaximumWidth(_BLOCKER_POPOVER_WIDTH_PX)
            label = QLabel(self._message, self)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._body_widget = label
            layout.addWidget(label)

        button_row = QHBoxLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.setSpacing(6)
        self.copy_button = QPushButton("Copy", self)
        self.copy_button.clicked.connect(self._copy_to_clipboard)
        button_row.addWidget(self.copy_button)

        self.show_recent_errors_button: QPushButton | None = None
        if (
            is_runtime_error
            and multiline
            and self._recent_errors is not None
            and len(self._recent_errors) > 0
        ):
            self.show_recent_errors_button = QPushButton(
                "Show recent errors", self
            )
            self.show_recent_errors_button.clicked.connect(
                self._show_recent_errors
            )
            button_row.addWidget(self.show_recent_errors_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

    def _copy_to_clipboard(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._message)

    def _show_recent_errors(self) -> None:
        if self._recent_errors is None:
            return
        if self._recent_errors_view is None:
            self._recent_errors_view = _RecentErrorsView(
                self._recent_errors, parent=self
            )
        self._recent_errors_view.show()
        self._recent_errors_view.raise_()


class _RecentErrorsView(QFrame):
    """Secondary popover listing past runtime_error events."""

    def __init__(
        self,
        recent_errors: RecentErrorsLog,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        self.setObjectName("statusFooterRecentErrors")
        self._recent_errors = recent_errors
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.setMinimumWidth(_TRACEBACK_POPOVER_WIDTH_PX)
        title = QLabel("Recent errors (newest first)", self)
        layout.addWidget(title)

        self.list_widget = QListWidget(self)
        for entry in recent_errors.entries():
            label = (
                f"{entry.timestamp.isoformat(timespec='seconds')} "
                f"· {entry.first_line()}"
            )
            item = QListWidgetItem(label, self.list_widget)
            item.setData(Qt.UserRole, entry)
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.list_widget)

        self.detail_text = QPlainTextEdit(self)
        self.detail_text.setReadOnly(True)
        self.detail_text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.detail_text.setMaximumHeight(_TRACEBACK_POPOVER_MAX_HEIGHT_PX)
        self.detail_text.setStyleSheet(
            "QPlainTextEdit { font-family: monospace; }"
        )
        layout.addWidget(self.detail_text)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        entry = item.data(Qt.UserRole)
        if isinstance(entry, RecentErrorEntry):
            self.detail_text.setPlainText(entry.message)
