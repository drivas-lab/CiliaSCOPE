"""Percentile contrast clip pair atom."""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QAbstractSpinBox, QHBoxLayout, QLabel, QSizePolicy, QWidget

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockDoubleSpinBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


class PercentilePair(QWidget):
    """Low/high percentile spinboxes for initial contrast clipping."""

    values_changed = Signal(float, float)

    def __init__(
        self,
        *,
        low_tooltip: str,
        high_tooltip: str,
        parent: QWidget | None = None,
    ) -> None:
        if not low_tooltip or not high_tooltip:
            raise ValueError("PercentilePair requires both tooltips")
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.low_label = QLabel("Low", self)
        self.low_label.setToolTip(low_tooltip)
        self.low_spin = DockDoubleSpinBox(self)
        self.low_spin.setRange(0.0, 99.0)
        self.low_spin.setSingleStep(0.5)
        self.low_spin.setDecimals(1)
        self.low_spin.setMinimumWidth(60)
        self.low_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.low_spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.low_spin.setToolTip(low_tooltip)

        self.high_label = QLabel("High", self)
        self.high_label.setToolTip(high_tooltip)
        self.high_spin = DockDoubleSpinBox(self)
        self.high_spin.setRange(1.0, 100.0)
        self.high_spin.setSingleStep(0.1)
        self.high_spin.setDecimals(1)
        self.high_spin.setMinimumWidth(60)
        self.high_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.high_spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.high_spin.setToolTip(high_tooltip)

        layout.addWidget(self.low_label, 0)
        layout.addWidget(self.low_spin, 1)
        layout.addWidget(self.high_label, 0)
        layout.addWidget(self.high_spin, 1)
        allow_narrow_width(self)

        self.low_spin.valueChanged.connect(lambda _value: self._emit_values())
        self.high_spin.valueChanged.connect(lambda _value: self._emit_values())

    def set_values(self, low: float, high: float) -> None:
        self.low_spin.blockSignals(True)
        self.high_spin.blockSignals(True)
        self.low_spin.setValue(float(low))
        self.high_spin.setValue(float(high))
        self.high_spin.blockSignals(False)
        self.low_spin.blockSignals(False)

    def values(self) -> tuple[float, float]:
        return (float(self.low_spin.value()), float(self.high_spin.value()))

    def _emit_values(self) -> None:
        low, high = self.values()
        self.values_changed.emit(low, high)
