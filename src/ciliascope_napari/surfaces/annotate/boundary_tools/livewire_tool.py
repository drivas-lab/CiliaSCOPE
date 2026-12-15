"""Livewire outline tool UI controls and state management."""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role


class LivewireToolSection(QWidget):
    """Status and controls for the livewire nucleus outline tool."""

    trace_saved = Signal(object)
    trace_cancelled = Signal()
    anchor_removed = Signal()

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._anchors: list[tuple[int, int]] = []
        self._state = "idle"
        self._correct_instance_id: int | None = None
        self._build_ui()
        self._refresh()

    @property
    def state(self) -> str:
        return self._state

    @property
    def anchor_count(self) -> int:
        return len(self._anchors)

    @property
    def anchors(self) -> list[tuple[int, int]]:
        return list(self._anchors)

    @property
    def correct_instance_id(self) -> int | None:
        return self._correct_instance_id

    def add_anchor(self, point: tuple[int, int]) -> None:
        self._anchors.append((int(point[0]), int(point[1])))
        self._state = "tracing"
        self._refresh()

    def remove_last_anchor(self) -> None:
        if self._anchors:
            self._anchors.pop()
        if not self._anchors:
            self._state = "idle"
            self._correct_instance_id = None
        self._refresh()
        self.anchor_removed.emit()

    def cancel(self) -> None:
        self._anchors.clear()
        self._state = "idle"
        self._correct_instance_id = None
        self._refresh()
        self.trace_cancelled.emit()

    def set_correct_mode(self, instance_id: int | None) -> None:
        self._correct_instance_id = (
            None if instance_id is None else int(instance_id)
        )
        self._refresh()

    def close_and_save(self) -> None:
        if len(self._anchors) < 3:
            return
        anchors = list(self._anchors)
        self._anchors.clear()
        self._state = "idle"
        self._refresh()
        self.trace_saved.emit(anchors)

    def record_success(self, *, instance_id: int, pixel_count: int) -> None:
        prefix = "Corrected" if self._correct_instance_id else "Created"
        self._state = "idle"
        self._correct_instance_id = None
        self._refresh()
        self.status_label.setText(
            f"{prefix} nucleus {instance_id} ({pixel_count} pixels)."
        )

    def _build_ui(self) -> None:
        self.group = QGroupBox("Outline", self)
        layout = QVBoxLayout(self.group)
        self.status_label = QLabel("Click to place anchor points.", self)
        self.status_label.setWordWrap(True)
        self.remove_last_button = set_button_role(
            QPushButton("Remove last anchor", self), "destructive"
        )
        self.remove_last_button.setToolTip(
            "Place an anchor to enable Remove last anchor."
        )
        self.remove_last_button.clicked.connect(self.remove_last_anchor)
        layout.addWidget(self.status_label)
        layout.addWidget(self.remove_last_button)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.group)

    def _refresh(self) -> None:
        n = len(self._anchors)
        if self._state == "idle":
            if self._correct_instance_id:
                self.status_label.setText(
                    f"Outline: click to re-trace nucleus "
                    f"{self._correct_instance_id}. Each click places an "
                    "anchor point; click near the first anchor to close."
                )
            else:
                self.status_label.setText(
                    "Outline: click to place anchor points around a "
                    "nucleus boundary. The path between anchors snaps to "
                    "edges. Click near the first anchor to close."
                )
            self.remove_last_button.setEnabled(False)
            self.remove_last_button.setToolTip(
                "Place an anchor to enable Remove last anchor."
            )
        else:
            needed = max(0, 3 - n)
            if needed > 0:
                self.status_label.setText(
                    f"Outline: {n} anchor(s). Place {needed} more, then "
                    "click near the first anchor to close the outline."
                )
            else:
                self.status_label.setText(
                    f"Outline: {n} anchor(s). Click near the first anchor "
                    "to close, or keep adding anchors for more precision."
                )
            self.remove_last_button.setEnabled(True)
            self.remove_last_button.setToolTip(
                "Remove the most recently placed anchor."
            )
