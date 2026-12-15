"""A push button and a checkbox whose labels wrap instead of being cut.

Qt paints a button's or a checkbox's label on one line and cuts it at the
widget's edge when the widget is narrower than the label, with nothing to
show that words are missing. In the narrow dock a label of four or five
words does not fit, so these break it between words and grow by a line.
``text()`` is the whole label, as for any button.
"""

from __future__ import annotations

from qtpy.QtCore import QRect, Qt
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QCheckBox,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QWidget,
)


def _wrapped(text: str, room: int, metrics) -> list[str]:
    """``text`` broken between words into lines no wider than ``room``."""

    lines: list[str] = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and metrics.horizontalAdvance(joined) <= room:
            lines[-1] = joined
        else:
            lines.append(word)
    return lines or [""]


class WrappingPushButton(QPushButton):
    """A push button whose label takes a second line when one line does not fit.

    A plain button paints its label on one line and cuts it at both edges
    when the button is narrower than the label, with nothing to show that
    words are missing. In the narrow dock a label of four or five words does
    not fit, so this button breaks it between words and grows by a line.
    ``text()`` is the whole label, as for any button.
    """

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _option(self) -> QStyleOptionButton:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        return option

    def _lines(self, width: int) -> list[str]:
        """The label broken between words to fit ``width`` pixels of button."""
        option = self._option()
        option.rect.setWidth(max(width, 0))
        room = self.style().subElementRect(
            QStyle.SubElement.SE_PushButtonContents, option, self
        ).width()
        return _wrapped(self.text(), room, self.fontMetrics())

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        extra_lines = len(self._lines(width)) - 1
        return super().sizeHint().height() + extra_lines * self.fontMetrics().lineSpacing()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # The number of lines follows the width the layout has just given.
        # Not every layout asks a widget for its height at a width, so the
        # height the lines need is also set as the least the button takes.
        self.setMinimumHeight(self.heightForWidth(self.width()))

    def paintEvent(self, event) -> None:
        lines = self._lines(self.width())
        painter = QStylePainter(self)
        option = self._option()
        option.text = ""
        painter.drawControl(QStyle.ControlElement.CE_PushButtonBevel, option)
        # Each line is drawn by the style as a label of its own, centred in a
        # copy of the button's rectangle moved up or down by whole lines, so
        # that colour, weight and the disabled look stay the style's.
        spacing = self.fontMetrics().lineSpacing()
        for index, line in enumerate(lines):
            label = self._option()
            label.text = line
            label.rect.translate(0, round((index - (len(lines) - 1) / 2) * spacing))
            painter.drawControl(QStyle.ControlElement.CE_PushButtonLabel, label)


class WrappingCheckBox(QCheckBox):
    """A checkbox whose label takes a second line when one line does not fit.

    The indicator is the style's; the label beside it is broken between
    words to the room the checkbox has and grows the checkbox by a line.
    """

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _option(self) -> QStyleOptionButton:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        return option

    def _text_rect(self, width: int) -> QRect:
        option = self._option()
        option.rect.setWidth(max(width, 0))
        return self.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxContents, option, self
        )

    def _lines(self, width: int) -> list[str]:
        return _wrapped(self.text(), self._text_rect(width).width(), self.fontMetrics())

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        extra_lines = len(self._lines(width)) - 1
        return super().sizeHint().height() + extra_lines * self.fontMetrics().lineSpacing()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Not every layout asks a widget for its height at a width, so the
        # height the lines need is also set as the least the checkbox takes.
        self.setMinimumHeight(self.heightForWidth(self.width()))

    def hitButton(self, pos) -> bool:  # noqa: N802 (Qt override)
        # A click on the indicator or on any line of the wrapped label
        # toggles, as a click on a one-line label does.
        metrics = self.fontMetrics()
        widest = max(metrics.horizontalAdvance(line) for line in self._lines(self.width()))
        return QRect(0, 0, self._text_rect(self.width()).left() + widest, self.height()).contains(pos)

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        option = self._option()
        option.text = ""
        painter.drawControl(QStyle.ControlElement.CE_CheckBox, option)
        lines = self._lines(self.width())
        room = self._text_rect(self.width())
        spacing = self.fontMetrics().lineSpacing()
        top = room.center().y() - (len(lines) * spacing) // 2
        for index, line in enumerate(lines):
            line_rect = QRect(room.left(), top + index * spacing, room.width(), spacing)
            self.style().drawItemText(
                painter,
                line_rect,
                int(Qt.AlignLeft | Qt.AlignVCenter),
                self.palette(),
                self.isEnabled(),
                line,
                QPalette.ColorRole.WindowText,
            )


__all__ = ["WrappingCheckBox", "WrappingPushButton"]
