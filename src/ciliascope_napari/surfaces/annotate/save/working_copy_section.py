"""Working-copy save and restore controls for full annotation recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role

if TYPE_CHECKING:
    from ciliascope_napari.shell.working_copy.coordinator import WorkingCopyCoordinator

# The lines this section shows; Save for training reads them back. With no
# draft the line is empty: the disabled Restore button's tooltip says so. A
# draft is said to be saved whether autosave or Save draft wrote it: the
# person's edits are on disk either way.
NO_WORKING_COPY = ""
WORKING_COPY_AVAILABLE = "Saved."
NOTHING_TO_RESTORE = "Nothing saved to restore yet."
WORKING_COPY_RESTORED = "Saved draft restored."
WORKING_COPY_RESTORE_FAILED = "Restoring the saved draft failed."
NEWER_EDITS_PENDING = "Newer edits pending."
# Save writes the draft and nothing else; finalizing is its own action.
SAVE_DRAFT_TOOLTIP = (
    "Saves this image's masks, parent links and basal bodies as a draft. "
    "Finalizing is separate."
)
SAVE_DRAFT_LABEL = "Save draft"
RESTORE_DRAFT_LABEL = "Restore saved draft…"
RESTORE_DRAFT_TOOLTIP = "Bring back the masks and records in this image's saved draft."


class WorkingCopySection(QWidget):
    """Manual controls for full local working annotation snapshots."""

    state_changed = Signal()
    checkpoint_state_changed = Signal()
    # Emitted after a restore put the working copy's annotations on the
    # canvas. The dock writes the restored image to the folder on it.
    restored = Signal()

    def __init__(
        self,
        *,
        working_copy_coord: WorkingCopyCoordinator,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._coord = working_copy_coord
        self._pending_action: str | None = None
        self._build_ui()
        self._coord.set_pending_changed_callback(self._on_coordinator_pending_changed)

    def _build_ui(self) -> None:
        group = SectionGroup("Saved draft", "", self)
        layout = group.layout()

        self.save_button = set_button_role(
            QPushButton(SAVE_DRAFT_LABEL, self), "primary"
        )
        self.save_button.clicked.connect(self.save_working_copy)
        self.restore_button = set_button_role(
            QPushButton(RESTORE_DRAFT_LABEL, self), "secondary"
        )
        self.restore_button.clicked.connect(self.restore_working_copy)
        for button in (self.save_button, self.restore_button):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.status_label = QLabel(NO_WORKING_COPY, self)
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        layout.addWidget(self.save_button)
        layout.addWidget(self.restore_button)
        layout.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(group)
        self.refresh_state()

    def refresh_state(self) -> None:
        base_can_save = self._coord.can_save_snapshot()
        # A source whose recovery store could not be taken (it is held
        # elsewhere, cannot be read, or lies in a workspace that is not
        # written to) cannot be saved at all; why is what the disabled Save
        # button's tooltip says for as long as that holds.
        block_reason = (
            self._coord.transient_block_reason()
            if base_can_save
            else self._coord.recovery_ownership_block_reason()
        )
        can_save = base_can_save and block_reason is None
        has_working = self._coord.has_current_snapshot()
        pending = self.is_pending()
        self.save_button.setEnabled(can_save and not pending)
        self.restore_button.setEnabled(has_working and not pending)
        if can_save:
            self.save_button.setToolTip(SAVE_DRAFT_TOOLTIP)
        elif block_reason is not None:
            self.save_button.setToolTip(block_reason)
        else:
            self.save_button.setToolTip("Open an image first.")
        if has_working:
            self.restore_button.setToolTip(RESTORE_DRAFT_TOOLTIP)
            if self.status_label.text() in (NO_WORKING_COPY, WORKING_COPY_AVAILABLE):
                self.status_label.setText(WORKING_COPY_AVAILABLE)
        else:
            self.restore_button.setToolTip(NOTHING_TO_RESTORE)
            if self.status_label.text() in (NO_WORKING_COPY, WORKING_COPY_AVAILABLE):
                self.status_label.setText(NO_WORKING_COPY)

    def save_working_copy(self) -> None:
        if self._pending_action is not None:
            return
        self._pending_action = "save"
        self.status_label.setText("Saving…")
        self.refresh_state()
        self.checkpoint_state_changed.emit()
        self._coord.request_save(self._on_save_completed)

    def _on_save_completed(self, succeeded: bool) -> None:
        self._pending_action = None
        try:
            if not succeeded:
                # The detail is a clause in plain words ("another program is
                # reading the workspace folder ..."); the line names what failed
                # first, as the shutdown guard says it.
                # A detail that is a sentence of its own already says what
                # failed and is shown as it is.
                detail = (self._coord.last_persistence_error() or "").strip().rstrip(".")
                if not detail:
                    text = "Saving the draft failed."
                elif detail[:1].isupper():
                    text = f"{detail}."
                else:
                    text = f"Saving the draft failed: {detail}."
                self.status_label.setText(text)
            else:
                checkpoint = self._coord.durable_checkpoint()
                path = None if checkpoint is None else checkpoint.path
                summary = self.last_capture_summary() or "no annotations"
                lines = [f"Saved: {summary}."]
                if path is not None:
                    lines.append(str(path))
                if self._coord.has_newer_edits():
                    lines.append(NEWER_EDITS_PENDING)
                # The group title and button already name the working copy;
                # retain the captured counts and durable path without repeating
                # that noun a third time.
                self.status_label.setText("\n".join(lines))
            self.refresh_state()
            self.checkpoint_state_changed.emit()
        except RuntimeError:
            return

    def is_pending(self) -> bool:
        return self._pending_action is not None or self._coord.is_pending()

    def _on_coordinator_pending_changed(self) -> None:
        try:
            self.refresh_state()
            self.checkpoint_state_changed.emit()
        except RuntimeError:
            return

    def restore_working_copy(self) -> None:
        if self._pending_action is not None:
            return
        self._pending_action = "restore"
        self.status_label.setText("Restoring saved draft…")
        self.refresh_state()
        self.checkpoint_state_changed.emit()
        self._coord.request_restore(self._on_restore_completed)

    def _on_restore_completed(self, restored: bool) -> None:
        self._pending_action = None
        try:
            self.status_label.setText(
                WORKING_COPY_RESTORED if restored else WORKING_COPY_RESTORE_FAILED
            )
            self.refresh_state()
            self.state_changed.emit()
            if restored:
                self.restored.emit()
        except RuntimeError:
            return

    def last_capture_summary(self) -> str | None:
        return self._coord.last_capture_summary()
