"""Masks lifecycle controller."""

from __future__ import annotations

from enum import Enum
from typing import ClassVar

from qtpy.QtCore import QObject, Signal


class AnnotateMode(Enum):
    """Top-level Masks interaction modes."""

    NEUTRAL = "neutral"
    ADD_NEW = "add_new"
    EDIT_SELECTED = "edit_selected"


class AnnotateWorkflowController(QObject):
    """State machine for the Masks's entry, add, and edit flow."""

    mode_changed = Signal(object, object, str)

    _VALID_EXIT_REASONS: ClassVar[set[str]] = {
        "done",
        "esc",
        "sample_load",
        "tab_switch",
        "sub_section_switch",
        "target_switch",
        "aborted",
    }

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mode = AnnotateMode.NEUTRAL
        self._current_tool: str | None = None
        self._current_instance_id: int | None = None

    @property
    def current_mode(self) -> AnnotateMode:
        return self._mode

    @property
    def current_tool(self) -> str | None:
        return self._current_tool

    @property
    def current_instance_id(self) -> int | None:
        return self._current_instance_id

    def enter_add_new(self) -> None:
        """Enter Add new mode from Neutral."""
        if self._mode is AnnotateMode.EDIT_SELECTED:
            raise RuntimeError("Cannot enter Add new from Edit selected.")
        if self._mode is not AnnotateMode.NEUTRAL:
            raise RuntimeError("Add new can only be entered from Neutral.")
        self._transition_to(AnnotateMode.ADD_NEW, "add_new")

    def enter_edit_selected(self, instance_id: int | None) -> None:
        """Enter Edit selected mode for a concrete selected instance."""
        if instance_id is None:
            raise ValueError("Edit selected requires a non-empty selection.")
        if self._mode is not AnnotateMode.NEUTRAL:
            raise RuntimeError(
                "Edit selected can only be entered from Neutral."
            )
        self._current_instance_id = int(instance_id)
        self._transition_to(AnnotateMode.EDIT_SELECTED, "edit_selected")

    def exit_to_neutral(self, reason: str) -> None:
        """Return to Neutral, preserving the sticky Add new tool."""
        if reason not in self._VALID_EXIT_REASONS:
            raise ValueError(f"Unknown Annotate exit reason: {reason!r}")
        self._current_instance_id = None
        self._transition_to(AnnotateMode.NEUTRAL, reason)

    def set_tool(self, tool_name: str) -> None:
        """Set the sticky Add new tool."""
        if self._mode is not AnnotateMode.ADD_NEW:
            raise RuntimeError("Tool selection is only valid in Add new mode.")
        if not tool_name:
            raise ValueError("tool_name must be non-empty")
        self._current_tool = tool_name

    def _transition_to(self, mode: AnnotateMode, reason: str) -> None:
        old_mode = self._mode
        if old_mode is mode:
            return
        self._mode = mode
        self.mode_changed.emit(old_mode, mode, reason)
