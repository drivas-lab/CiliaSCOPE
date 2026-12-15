"""Dropdown of the catalog's typical pixel sizes, with nothing chosen at first.

An image that states no usable pixel size needs one from the person at the
microscope. The catalog lists a few typical values, each with the imaging
setup it corresponds to. None of them is derived from the open image, so
the dropdown starts on a placeholder that is not a value: a pixel size is
recorded only after a person has picked one.

Each row of the opened list shows the value and its imaging setup, wrapped
to the width of the dropdown so the whole line can be read in a narrow
dock. The closed dropdown shows the chosen value alone, which always fits,
and carries the full line as its tooltip.
"""

from __future__ import annotations

from qtpy.QtCore import QModelIndex, QSize, Qt
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionViewItem,
    QStylePainter,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_policy import (
    PIXEL_SIZE_CATALOG_TOOLTIPS,
    PIXEL_SIZE_CATALOG_UM,
    pixel_size_catalog_value_text,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox

TYPICAL_PIXEL_SIZE_PLACEHOLDER = "Choose a value…"

# The value with its unit, as the closed dropdown shows the chosen row.
_VALUE_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1

_UNBOUNDED_ROW_HEIGHT_PX = 10_000


def typical_pixel_size_item_text(value_um: float, imaging_setup: str) -> str:
    """One row of the list: the value, its unit, and the setup it is typical of."""

    return f"{pixel_size_catalog_value_text(value_um)} µm/px · {imaging_setup}"


class _WrappedRowDelegate(QStyledItemDelegate):
    """Draws each row of the opened list wrapped to the dropdown's width."""

    def __init__(self, combo: DockComboBox) -> None:
        super().__init__(combo)
        self._combo = combo

    def _wrapped(self, option: QStyleOptionViewItem) -> QStyleOptionViewItem:
        wrapped = QStyleOptionViewItem(option)
        wrapped.features |= QStyleOptionViewItem.ViewItemFeature.WrapText
        wrapped.textElideMode = Qt.TextElideMode.ElideNone
        return wrapped

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        # The list asks for a row's size without saying how wide the row
        # may be, and an unbounded row never wraps. The opened list is as
        # wide as the dropdown, so that width is the bound. The height is
        # only there to make the bounding rectangle a valid one; the row
        # comes back as tall as its wrapped text.
        wrapped = self._wrapped(option)
        view = self._combo.view()
        width = max(1, self._combo.width() - 2 * view.frameWidth())
        wrapped.rect.setRect(0, 0, width, _UNBOUNDED_ROW_HEIGHT_PX)
        size = super().sizeHint(wrapped, index)
        # Room above and below, so two wrapped rows read as two entries.
        size.setHeight(size.height() + 2 * tokens.control_gap_px)
        return size

    def paint(self, painter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().paint(painter, self._wrapped(option), index)


class TypicalPixelSizeCombo(DockComboBox):
    """The catalog's typical pixel sizes; no row is chosen until a person picks one."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        for value_um in PIXEL_SIZE_CATALOG_UM:
            text = typical_pixel_size_item_text(
                value_um, PIXEL_SIZE_CATALOG_TOOLTIPS[value_um]
            )
            self.addItem(text, value_um)
            index = self.count() - 1
            self.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
            self.setItemData(
                index,
                f"{pixel_size_catalog_value_text(value_um)} µm/px",
                _VALUE_TEXT_ROLE,
            )
        self.setPlaceholderText(TYPICAL_PIXEL_SIZE_PLACEHOLDER)
        self.view().setWordWrap(True)
        self.view().setTextElideMode(Qt.TextElideMode.ElideNone)
        self.setItemDelegate(_WrappedRowDelegate(self))
        self.currentIndexChanged.connect(self._refresh_tooltip)
        self.clear_choice()

    def clear_choice(self) -> None:
        """Return to the placeholder, so no value is selected."""

        self.setCurrentIndex(-1)
        self._refresh_tooltip()

    def chosen_value_um(self) -> float | None:
        """The pixel size of the chosen row, or ``None`` on the placeholder."""

        data = self.currentData()
        return None if data is None else float(data)

    def chosen_value_text(self) -> str | None:
        """The chosen value with its unit, or ``None`` on the placeholder."""

        return self.currentData(_VALUE_TEXT_ROLE)

    def showPopup(self) -> None:
        # Qt opens the list as wide as its longest row on one line, which
        # in a narrow dock runs past the dock's edge. The rows are wrapped
        # to the dropdown's width, so the list is held to that width.
        super().showPopup()
        popup = self.view().window()
        if popup is not self.window() and popup.width() > self.width():
            popup.resize(self.width(), popup.height())

    def _refresh_tooltip(self, *_args) -> None:
        self.setToolTip(self.currentText() if self.currentIndex() >= 0 else "")

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        value_text = self.chosen_value_text()
        if value_text is None:
            option.currentText = self.placeholderText()
            option.palette.setBrush(
                QPalette.ColorRole.ButtonText, option.palette.placeholderText()
            )
            font = self.font()
            font.setItalic(True)
            painter.setFont(font)
        else:
            option.currentText = value_text
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)
