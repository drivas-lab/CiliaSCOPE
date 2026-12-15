"""Labeled row atoms for dock forms."""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QAbstractSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockDoubleSpinBox
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


class UmSpinBox(DockDoubleSpinBox):
    """Micrometre-valued spin box with the precision and bounds its caller gives.

    The nucleus-diameter fields of the Measure and Find objects tabs use it
    with their own decimals and biological bounds; the pixel-size field
    is :class:`PixelSizeSpinBox`.
    """

    def __init__(
        self,
        *,
        decimals: int,
        min_um: float,
        max_um: float,
        default_um: float | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setDecimals(decimals)
        self.setRange(float(min_um), float(max_um))
        self.setSuffix(" µm")
        self.setMinimumWidth(176 if decimals > 1 else 136)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        if default_um is not None:
            self.setValue(float(default_um))


class PixelSizeSpinBox(UmSpinBox):
    """The pixel-size field, showing its value as every other surface shows a pixel size.

    The number is written by
    :func:`ciliascope.io.calibration.pixel_size_source_words.pixel_size_value_text`
    (six significant digits, trailing zeros dropped), so the field, the
    folder header, the image list and the status line read one number for
    one image. The field holds exactly the number it shows, whether typed
    or set by the program: pressing Enter on a value read from the image
    then changes nothing, where a field holding more digits than it shows
    would take the shown number as a new, typed value. The full value read
    from the image is kept by the form, not by the field.

    ``last_typed_text`` remembers the literal numeric token the user typed
    before ``valueFromText`` converts it to a float, so stated trailing zeros
    (e.g. ``"0.0900"`` vs ``"0.09"``) survive for half-unit precision
    comparison against image metadata. Programmatic ``setValue`` clears it.
    """

    def __init__(self, *args, **kwargs) -> None:
        self._last_typed_text: str | None = None
        super().__init__(*args, **kwargs)

    @property
    def last_typed_text(self) -> str | None:
        """The literal numeric token last parsed from typed input, or ``None``."""
        return self._last_typed_text

    def textFromValue(self, value: float) -> str:
        return pixel_size_value_text(value)

    def valueFromText(self, text: str) -> float:
        suffix = self.suffix()
        raw = text.strip()
        if suffix and raw.endswith(suffix):
            raw = raw[: -len(suffix)].strip()
        value = float(pixel_size_value_text(super().valueFromText(text)))
        self._last_typed_text = raw if raw and value > 0 else None
        return value

    def setValue(self, value: float) -> None:  # noqa: N802 - Qt's name
        self._last_typed_text = None
        held = float(value)
        super().setValue(float(pixel_size_value_text(held)) if held > 0 else held)


class LabeledLineEditRow(QWidget):
    """One label, one line edit, optional provenance pill and browse button.

    ``provenance_pill`` is a short muted suffix ("inferred", "saved") shown
    beside the field; pass ``None`` to omit it.
    """

    text_submitted = Signal(str)
    browse_requested = Signal()

    def __init__(
        self,
        label: str,
        tooltip: str,
        *,
        provenance_pill: str | None = None,
        browse_button: bool = False,
        readonly: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.label = QLabel(label, self)
        self.label.setToolTip(tooltip)
        self.line_edit = QLineEdit(self)
        self.line_edit.setToolTip(tooltip)
        self.line_edit.setReadOnly(readonly)
        allow_narrow_width(self.line_edit)
        self.line_edit.editingFinished.connect(
            lambda: self.text_submitted.emit(self.line_edit.text())
        )

        self.provenance_label: QLabel | None = None
        if provenance_pill is not None:
            self.provenance_label = QLabel(provenance_pill, self)
            self.provenance_label.setProperty("provenance", True)

        self.browse_button: QPushButton | None = None
        if browse_button:
            self.browse_button = set_button_role(
                QPushButton("Browse...", self), "secondary"
            )
            self.browse_button.setToolTip(tooltip)
            self.browse_button.clicked.connect(self.browse_requested.emit)

        layout.addWidget(self.label, 0)
        layout.addWidget(self.line_edit, 1)
        if self.provenance_label is not None:
            layout.addWidget(self.provenance_label, 0)
        if self.browse_button is not None:
            layout.addWidget(self.browse_button, 0)
        allow_narrow_width(self)


class LabeledSpinBoxRow(QWidget):
    """One label and one dock spinbox with mirrored tooltip.

    The row owns layout and the shared tooltip only; consumers connect to
    the supplied spinbox's own ``valueChanged`` for value updates.
    """

    def __init__(
        self,
        label: str,
        tooltip: str,
        *,
        spinbox: QAbstractSpinBox,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.label = QLabel(label, self)
        self.label.setToolTip(tooltip)
        self.spinbox = spinbox
        self.spinbox.setParent(self)
        self.spinbox.setToolTip(tooltip)

        layout.addWidget(self.label, 0)
        layout.addWidget(self.spinbox, 0)
        layout.addStretch(1)
        allow_narrow_width(self)
