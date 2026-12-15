"""One line of text shortened to fit when the dock is too narrow for it.

A folder's location is long and has no spaces to wrap at; the start of it
(the drive) and the end (the folder's own name) are what tell folders apart,
so the middle gives way. A run's name in a list gives way at its end. A lead
such as an image count can be kept whole in front of the text. The full
text is on hover whenever part of it is hidden.
"""

from __future__ import annotations

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import QLabel, QWidget


class ElidedLine(QLabel):
    """A single-line label whose text gives way where ``elide`` says, the whole of it on hover.

    The size hint is that of the full text, but the minimum width is zero,
    so the label never widens the dock; its height never depends on the
    width it is given.
    """

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        elide: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle,
    ) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self._kept = ""
        self._elide = elide
        self.setTextFormat(Qt.PlainText)
        self.setWordWrap(False)

    def full_text(self) -> str:
        """The text as given, whatever part of it is shown."""

        return self._full_text

    def set_full_text(self, text: str, *, kept: str = "") -> None:
        """Show ``kept`` followed by ``text``; only ``text`` is shortened to fit."""

        self._kept = kept
        self._full_text = kept + text
        self._fit()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        metrics = self.fontMetrics()
        margins = self.contentsMargins()
        return QSize(
            metrics.horizontalAdvance(self._full_text)
            + metrics.horizontalAdvance("x")
            + margins.left()
            + margins.right(),
            super().sizeHint().height(),
        )

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        # QLabel indents its text by up to half an "x" on each side; the
        # shortened text leaves room for that so its last letter is not cut.
        metrics = self.fontMetrics()
        room = (
            self.contentsRect().width()
            - metrics.horizontalAdvance("x")
            - metrics.horizontalAdvance(self._kept)
        )
        shown = self._kept + metrics.elidedText(
            self._full_text[len(self._kept):], self._elide, max(room, 0)
        )
        if shown != self.text():
            self.setText(shown)
        self.setToolTip(self._full_text if shown != self._full_text else "")


__all__ = ["ElidedLine"]
