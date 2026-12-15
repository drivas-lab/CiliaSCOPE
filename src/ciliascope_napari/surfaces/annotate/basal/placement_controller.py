"""Basal-tab basal-body placement state machine."""

from __future__ import annotations

from enum import Enum
from typing import ClassVar

from qtpy.QtCore import QObject, Signal


class BasalPlacementMode(Enum):
    OFF = "off"
    PLACING = "placing"


class BasalPlacementController(QObject):
    mode_changed = Signal(object, object, str)

    _VALID_REASONS: ClassVar[set[str]] = {
        "done",
        "esc",
        "mask_replaced",
        "sample_load",
        "tab_switch",
        "sub_section_switch",
        "selection_changed",
    }

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mode = BasalPlacementMode.OFF
        self._armed_cilium_id: int | None = None

    @property
    def current_mode(self) -> BasalPlacementMode:
        return self._mode

    @property
    def armed_cilium_id(self) -> int | None:
        return self._armed_cilium_id

    def enter_placing(self, *, cilium_id: int | None) -> None:
        if cilium_id is None:
            raise ValueError("Place requires a selected cilium_id.")
        old = self._mode
        self._armed_cilium_id = int(cilium_id)
        self._mode = BasalPlacementMode.PLACING
        self.mode_changed.emit(old, self._mode, "enter_placing")

    def exit_to_off(self, *, reason: str) -> None:
        if reason not in self._VALID_REASONS:
            raise ValueError(f"Unknown exit reason: {reason!r}")
        old = self._mode
        self._armed_cilium_id = None
        self._mode = BasalPlacementMode.OFF
        self.mode_changed.emit(old, self._mode, reason)
