"""Dock-safe input widgets for narrow napari panels."""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QPalette, QWheelEvent
from qtpy.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, center_spinbox


# Dynamic property the dock stylesheet reads to paint a spin box whose
# minimum stands for "no value yet" in the placeholder style.
PLACEHOLDER_PROPERTY = "ciliascope_placeholder"


def show_minimum_as_placeholder(
    spin: "DockSpinBox | DockDoubleSpinBox", text: str
) -> None:
    """Show ``spin`` at its minimum as ``text`` in the placeholder style.

    For a field whose minimum means the value has not been entered: Qt shows
    the special-value ``text`` there instead of a number, and the stylesheet
    paints it grey and italic like an empty line edit's placeholder, so an
    unset field never reads as a typed value such as "0.00 µm".
    """

    spin.setSpecialValueText(text)
    spin._placeholder_at_minimum = True
    spin.valueChanged.connect(lambda _value: spin._sync_placeholder())
    spin._sync_placeholder()


class _PlaceholderAtMinimum:
    """Keeps :data:`PLACEHOLDER_PROPERTY` true while the field shows its minimum.

    Updated from ``setValue`` as well as ``valueChanged``, because the forms
    set a stored value with the spin box's signals blocked.
    """

    _placeholder_at_minimum = False

    def setValue(self, value) -> None:  # noqa: N802 - Qt's name
        super().setValue(value)
        self._sync_placeholder()

    def _sync_placeholder(self) -> None:
        unset = self._placeholder_at_minimum and self.value() == self.minimum()
        if bool(self.property(PLACEHOLDER_PROPERTY)) == unset:
            return
        self.setProperty(PLACEHOLDER_PROPERTY, unset)
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self.update()


class DockSpinBox(_PlaceholderAtMinimum, QSpinBox):
    """Spinbox with dock sizing and wheel behavior defaults."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        center_spinbox(self)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setKeyboardTracking(False)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class DockDoubleSpinBox(_PlaceholderAtMinimum, QDoubleSpinBox):
    """Double spinbox with dock sizing and wheel behavior defaults."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        center_spinbox(self)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setKeyboardTracking(False)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class DockComboBox(QComboBox):
    """Combobox that does not change selection during dock scrolling.

    In the narrow dock a closed combo is often narrower than its current
    entry. Qt then cuts the text at the edge with no mark, so "Auto (local
    patch, bundle full-image)" reads as "Auto (local patch, bundle". The
    closed combo here shortens the entry with an ellipsis instead; the open
    list shows every entry whole.
    """

    # Emitted just before the list opens, so its owner can refresh the
    # entries the person is about to read.
    popup_about_to_open = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        self.setFocusPolicy(Qt.StrongFocus)
        self._placeholder_index: int | None = None

    def showPopup(self) -> None:  # noqa: N802 - Qt override
        self.popup_about_to_open.emit()
        super().showPopup()

    def set_placeholder_index(self, index: int | None) -> None:
        """Paint the entry at ``index`` as a placeholder while it is current.

        For a leading "Choose ..." entry that stands for no selection: the
        closed combo shows it grey and italic, in the theme's placeholder
        colour, so it does not read as a chosen value. The open list is
        unchanged.
        """

        self._placeholder_index = index
        self.update()

    def showing_placeholder(self) -> bool:
        return (
            self._placeholder_index is not None
            and self.currentIndex() == self._placeholder_index
        )

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        if self.isEditable():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        field = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        metrics = self.fontMetrics()
        if self.showing_placeholder():
            font = self.font()
            font.setItalic(True)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            placeholder = option.palette.color(QPalette.ColorRole.PlaceholderText)
            option.palette.setColor(QPalette.ColorRole.ButtonText, placeholder)
            option.palette.setColor(QPalette.ColorRole.Text, placeholder)
        option.currentText = metrics.elidedText(
            option.currentText, Qt.TextElideMode.ElideRight, max(field.width(), 0)
        )
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)
