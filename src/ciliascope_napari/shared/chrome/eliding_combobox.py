"""`QComboBox` subclass that middle-elides long current-text labels.

Several dock dropdowns can overflow the column the layout grants them:
Convention selector, model pickers on Find objects, channel-role combos
in Load images. Qt's default ``QComboBox`` truncates the text invisibly:
the combo shows
``"Leica LAS X (3 chann…"`` clipped at the chevron position, with no
ellipsis affordance.

`ElidingComboBox` overrides ``paintEvent`` to draw the current item's
text via ``QFontMetrics.elidedText(text, Qt.ElideMiddle, available)``
and routes the un-elided text into the tooltip on every change so the
full label is one hover away. The dropdown popup itself is unaffected:
items render full-width inside the popup, only the closed combo's
display text elides. Where the full name has to be read without a hover,
:func:`full_text_line_for` adds a line under the combo that shows it
whenever the combo shortens it.
"""

from __future__ import annotations

from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QFontMetrics
from qtpy.QtWidgets import QLabel, QStyle, QStyleOptionComboBox, QStylePainter, QWidget

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width

from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox


class ElidingComboBox(DockComboBox):
    """A ``QComboBox`` that middle-elides its closed-combo display text."""

    display_changed = Signal(str, bool)
    """What the closed combo shows changed: its full current text, and
    whether it is drawn shortened."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._shown: tuple[str, bool] | None = None
        # Owned by the combo, so an announcement still pending when the
        # combo is destroyed is destroyed with it rather than fired.
        self._announce_timer = QTimer(self)
        self._announce_timer.setSingleShot(True)
        self._announce_timer.setInterval(0)
        self._announce_timer.timeout.connect(self._announce_display)
        self.currentTextChanged.connect(self._refresh_tooltip)
        self._refresh_tooltip(self.currentText())
        # The text can change with the combo's own signals blocked (a list
        # repopulated in place), so the model's signals are watched too.
        self.currentTextChanged.connect(lambda _text: self._schedule_announce())
        model = self.model()
        for signal in (model.modelReset, model.rowsInserted, model.rowsRemoved, model.dataChanged):
            signal.connect(lambda *_args: self._schedule_announce())

    def is_eliding(self) -> bool:
        """Whether the closed combo shows its current text shortened."""

        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        return self._elided_text(option) != option.currentText

    def _elided_text(self, option: QStyleOptionComboBox) -> str:
        text_rect = self.style().subControlRect(
            QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self
        )
        return QFontMetrics(self.font()).elidedText(
            option.currentText, Qt.ElideMiddle, max(0, text_rect.width() - 4)
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._schedule_announce()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_announce()

    def _schedule_announce(self) -> None:
        # Deferred, so a listener that changes the layout does not do so
        # inside a resize or a paint, and coalesced to one announcement.
        if not self._announce_timer.isActive():
            self._announce_timer.start()

    def _announce_display(self) -> None:
        shown = (self.currentText(), self.is_eliding())
        if shown != self._shown:
            self._shown = shown
            self.display_changed.emit(*shown)

    def _refresh_tooltip(self, text: str) -> None:
        # The user can hover the closed combo to read the full text even
        # when the painted label elides. Setting the tooltip from the
        # combo (not the line edit) means the affordance survives both
        # the editable and non-editable variants.
        self.setToolTip(text)

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)

        # Replace the painted text with the elided form before drawing
        # the control chrome. The base class would otherwise paint the
        # full text and rely on the chevron to clip it.
        full = option.currentText
        elided = self._elided_text(option)
        option.currentText = elided
        # A paint follows every change to the text or the width, including
        # ones made with signals blocked, so what is drawn is announced from
        # here; after the paint, because listeners may change the layout.
        if self._shown != (full, elided != full):
            self._schedule_announce()

        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)


def full_text_line_for(combo: ElidingComboBox, parent: QWidget | None = None) -> QLabel:
    """A wrapped line that shows ``combo``'s full current text while it is shortened.

    Hidden while the combo shows its text whole, so the name is never said
    twice; shown, wrapping as the dock requires, while the combo elides it.
    """

    line = QLabel(combo.currentText(), parent)
    line.setProperty("ciliascope_text_role", "hint")
    line.setWordWrap(True)
    allow_narrow_width(line)
    line.setVisible(False)

    def show(text: str, eliding: bool) -> None:
        line.setText(text)
        line.setVisible(eliding and bool(text))

    combo.display_changed.connect(show)
    return line
