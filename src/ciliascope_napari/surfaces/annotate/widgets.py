"""Presentation widgets for the Masks workflow tab.

``TargetRadio`` picks which object target the Masks tools edit, and
``ToolOptionsPane`` hosts the options of the active tool. Both are
self-contained Qt widgets with no orchestration logic; the dock's
composition root (``shell/dock.py``) builds and wires them.
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


class TargetRadio(QWidget):
    """Two-button target row at the top of the Masks body.

    Picking a target makes its mask the active napari layer and keeps
    later Add/Edit choices scoped to that target. Changing targets
    clears inactive selections so only one halo paints on the canvas
    at a time. Basal-body review is owned by the Masks › Basal bodies.
    """

    target_changed = Signal(str)
    target_requested = Signal(str)

    _TARGETS = (
        ("nucleus", "Nucleus"),
        ("cilium", "Cilium"),
    )

    def __init__(
        self,
        *,
        state: AnnotationState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        # The caller wraps this widget in a styled QGroupBox titled
        # TARGET, so a second inline caption would be redundant.
        primary_row = QHBoxLayout()
        primary_row.setContentsMargins(0, 0, 0, 0)
        primary_row.setSpacing(4)
        self.button_group = QButtonGroup(self)
        self.button_group.setExclusive(True)
        self.buttons: list[QPushButton] = []
        self._target_by_button: dict[QPushButton, str] = {}
        for target_id, target_label in self._TARGETS:
            button = set_button_role(QPushButton(target_label, self), "secondary")
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.clicked.connect(
                lambda _checked=False, t=target_id: self._on_button_clicked(t)
            )
            self.button_group.addButton(button)
            self.buttons.append(button)
            self._target_by_button[button] = target_id
            primary_row.addWidget(button)
        layout.addLayout(primary_row)

    def activate(self, target_id: str) -> None:
        for button, button_target in self._target_by_button.items():
            if button_target == target_id:
                if not button.isEnabled():
                    return
                if not button.isChecked():
                    button.setChecked(True)
                self.refresh_active_styling()
                self._fire_target_changed(target_id)
                return

    def clear(self) -> None:
        was_exclusive = self.button_group.exclusive()
        self.button_group.setExclusive(False)
        try:
            for button in self.buttons:
                was_blocked = button.blockSignals(True)
                button.setChecked(False)
                button.blockSignals(was_blocked)
        finally:
            self.button_group.setExclusive(was_exclusive)
        self.refresh_active_styling()

    def refresh_active_styling(self) -> None:
        """Give the checked target the filled primary role.

        The two targets are otherwise identically styled secondary
        buttons, so without this the active mask is invisible in the
        row. Driven explicitly because several callers set the checked
        state with signals blocked.
        """
        for button in self.buttons:
            set_button_role(button, "primary" if button.isChecked() else "secondary")

    def _on_button_clicked(self, target_id: str) -> None:
        self.target_requested.emit(target_id)
        self._fire_target_changed(target_id)

    def _fire_target_changed(self, target_id: str) -> None:
        self.target_changed.emit(target_id)

    def render(
        self,
        active_target: str | None,
        available_targets: set[str] | None = None,
    ) -> None:
        """Render radio state from controller truth without emitting signals."""
        from qtpy.QtCore import QSignalBlocker

        # An exclusive group refuses to uncheck its checked button, so with
        # no target the group is opened for the moment it takes to clear it.
        was_exclusive = self.button_group.exclusive()
        self.button_group.setExclusive(False)
        try:
            for button, target in self._target_by_button.items():
                with QSignalBlocker(button):
                    button.setChecked(target == active_target)
                if available_targets is not None:
                    button.setEnabled(target in available_targets)
        finally:
            self.button_group.setExclusive(was_exclusive)
        self.refresh_active_styling()


class ToolOptionsPane(QWidget):
    """Per-tool options pane: a host slot for the tool's settings."""

    def __init__(
        self,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self.body_layout)
        outer.addStretch(1)

    def host(self, section: QWidget) -> None:
        self.body_layout.addWidget(section)
        section.show()
