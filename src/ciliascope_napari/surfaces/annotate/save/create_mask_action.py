"""Shared inline action for starting mask creation from Save surfaces."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width

MaskTarget = Literal["cilium", "nucleus"]


class CreateMaskActionRow(QWidget):
    """Inline prompt and button for creating a missing primary mask."""

    def __init__(
        self,
        *,
        target: MaskTarget,
        start_creation: Callable[[MaskTarget], None],
        message: str | None = "Create the missing mask in Masks.",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.target = target
        self._start_creation = start_creation
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.message_label = QLabel(message or "", self)
        self.message_label.setWordWrap(True)
        self.message_label.setVisible(bool(message))
        allow_narrow_width(self.message_label)

        self.button = set_button_role(
            QPushButton(f"Create an empty {target} mask", self), "primary"
        )
        self.button.setToolTip(f"Then draw {target} objects on the canvas.")
        self.button.clicked.connect(self._on_clicked)
        allow_narrow_width(self.button)

        layout.addWidget(self.message_label, 1)
        layout.addWidget(self.button)

    def _on_clicked(self) -> None:
        self._start_creation(self.target)
