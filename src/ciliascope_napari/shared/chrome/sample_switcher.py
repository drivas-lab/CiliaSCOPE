"""Header FOV/sample switcher: prev/next buttons and a dropdown.

The switcher lets an annotator step through either the active folder's
fields of view or finalized samples already recorded in the workspace
ledger.

The switcher is a pure rendering widget. It reads from the workspace
ledger when the caller hands it a workspace root, and emits
``sample_chosen(sample_id)`` when the user picks a different entry or
clicks Prev / Next. Wiring that signal through to the existing FOV or
sample-load machinery is the caller's job. When there are no entries,
the switcher renders a disabled label and the prev/next buttons disable
too; there is no silent fallback to a sentinel sample id.
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.copy.failure_text import user_facing_failure


class SampleSwitcher(QWidget):
    """Prev / dropdown / Next strip for active FOVs or saved samples."""

    sample_chosen = Signal(str)

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sampleSwitcher")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.prev_button = QPushButton("‹", self)
        self.prev_button.setObjectName("sampleSwitcherPrev")
        self.prev_button.setToolTip("Previous image")
        self.prev_button.setFixedWidth(28)
        set_button_role(self.prev_button, "secondary")
        layout.addWidget(self.prev_button)

        self.sample_combo = DockComboBox(self)
        self.sample_combo.setObjectName("sampleSwitcherCombo")
        self.sample_combo.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        allow_narrow_width(self.sample_combo)
        layout.addWidget(self.sample_combo, 1)

        self.next_button = QPushButton("›", self)
        self.next_button.setObjectName("sampleSwitcherNext")
        self.next_button.setToolTip("Next image")
        self.next_button.setFixedWidth(28)
        set_button_role(self.next_button, "secondary")
        layout.addWidget(self.next_button)

        self._sample_ids: list[str] = []
        self._display_labels: list[str] = []
        self._ledger_error: str | None = None
        self._empty_label = "No images"
        self._previous_tooltip = "Previous image"
        self._next_tooltip = "Next image"
        self._suppress_combo_signal = False

        self.prev_button.clicked.connect(self._on_prev_clicked)
        self.next_button.clicked.connect(self._on_next_clicked)
        self.sample_combo.currentIndexChanged.connect(self._on_index_changed)

        # Start in the empty state until a workspace is wired in.
        self._render_empty()

    # -- public API -------------------------------------------------

    def populate_from_workspace(
        self,
        workspace_root: Path | str | None,
        *,
        slide_id: str | None = None,
    ) -> None:
        """Re-read the ledger and refresh the dropdown.

        Pass ``None`` (or a workspace that has no ledger entries) to
        render the empty state. A malformed ledger renders an explicit
        error state instead of looking like an empty workspace.

        When ``slide_id`` is given, only that slide's finalized samples are
        listed. A sample id can recur across slides, but is unique within a
        slide, so scoping the switcher to the slide the annotator is working
        in keeps each entry unambiguous. Omitting ``slide_id`` lists every
        finalized sample in the workspace.
        """

        self.set_context(
            empty_label="No samples",
            previous_tooltip="Previous saved sample",
            next_tooltip="Next saved sample",
        )
        if workspace_root is None:
            self._set_sample_ids([])
            return
        # Importing inside the method keeps the widget module import-time
        # cheap and lets tests stub the reader without re-importing this
        # module.
        from ciliascope.io.workspace.ledger import read_workspace_ledger

        try:
            entries = read_workspace_ledger(Path(workspace_root))
        except OSError:
            self._set_sample_ids([])
            return
        except ValueError as exc:
            self._render_error(user_facing_failure("Reading the saved samples", exc))
            return
        self._set_sample_ids(
            [
                entry.sample_id
                for entry in entries
                if entry.finalized_at is not None
                and (slide_id is None or entry.slide_id == slide_id)
            ]
        )

    def set_sample_ids(
        self,
        sample_ids: list[str],
        *,
        display_labels: list[str] | None = None,
        empty_label: str = "No images",
        previous_tooltip: str = "Previous image",
        next_tooltip: str = "Next image",
    ) -> None:
        """Set the dropdown contents directly (used by tests and the
        narrow code path where the ledger has already been read)."""

        self.set_context(
            empty_label=empty_label,
            previous_tooltip=previous_tooltip,
            next_tooltip=next_tooltip,
        )
        self._set_sample_ids(list(sample_ids), display_labels=display_labels)

    def set_context(
        self,
        *,
        empty_label: str,
        previous_tooltip: str,
        next_tooltip: str,
    ) -> None:
        """Set the nouns used by the generic switcher controls."""

        self._empty_label = str(empty_label)
        self._previous_tooltip = str(previous_tooltip)
        self._next_tooltip = str(next_tooltip)
        self.prev_button.setToolTip(self._previous_tooltip)
        self.next_button.setToolTip(self._next_tooltip)

    def set_current_sample(self, sample_id: str | None) -> None:
        """Select the named entry; no-op when the id isn't in the list."""

        if sample_id is None or not self._sample_ids:
            return
        try:
            index = self._sample_ids.index(sample_id)
        except ValueError:
            return
        self._select_index_silently(index)
        self._update_button_state()

    def current_sample_id(self) -> str | None:
        if not self._sample_ids:
            return None
        index = self.sample_combo.currentIndex()
        if 0 <= index < len(self._sample_ids):
            return self._sample_ids[index]
        return None

    def sample_ids(self) -> list[str]:
        return list(self._sample_ids)

    def ledger_error(self) -> str | None:
        return self._ledger_error

    # -- internals --------------------------------------------------

    def _set_sample_ids(
        self,
        sample_ids: list[str],
        *,
        display_labels: list[str] | None = None,
    ) -> None:
        self._sample_ids = list(sample_ids)
        labels = list(display_labels) if display_labels is not None else list(sample_ids)
        if len(labels) != len(self._sample_ids):
            raise ValueError("display_labels must match sample_ids length")
        self._display_labels = labels
        self._ledger_error = None
        self._suppress_combo_signal = True
        try:
            self.sample_combo.clear()
            self.sample_combo.setToolTip("")
            if self._sample_ids:
                for sample_id, label in zip(self._sample_ids, self._display_labels):
                    self.sample_combo.addItem(label)
                    row = self.sample_combo.count() - 1
                    self.sample_combo.setItemData(row, sample_id, Qt.ItemDataRole.ToolTipRole)
                self.sample_combo.setEnabled(True)
            else:
                self.sample_combo.addItem(self._empty_label)
                self.sample_combo.setEnabled(False)
        finally:
            self._suppress_combo_signal = False
        self._update_button_state()

    def _render_empty(self) -> None:
        self._set_sample_ids([])

    def _render_error(self, message: str) -> None:
        self._sample_ids = []
        self._display_labels = []
        self._ledger_error = message
        self._suppress_combo_signal = True
        try:
            self.sample_combo.clear()
            self.sample_combo.addItem("Error: can't read saved samples")
            self.sample_combo.setEnabled(False)
            self.sample_combo.setToolTip(message)
        finally:
            self._suppress_combo_signal = False
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)

    def _select_index_silently(self, index: int) -> None:
        self._suppress_combo_signal = True
        try:
            self.sample_combo.setCurrentIndex(index)
        finally:
            self._suppress_combo_signal = False

    def _on_index_changed(self, index: int) -> None:
        if self._suppress_combo_signal:
            return
        if 0 <= index < len(self._sample_ids):
            self._update_button_state()
            self.sample_chosen.emit(self._sample_ids[index])

    def _on_prev_clicked(self) -> None:
        if not self._sample_ids:
            return
        index = self.sample_combo.currentIndex()
        if index <= 0:
            return
        self._select_index_silently(index - 1)
        self._update_button_state()
        self.sample_chosen.emit(self._sample_ids[index - 1])

    def _on_next_clicked(self) -> None:
        if not self._sample_ids:
            return
        index = self.sample_combo.currentIndex()
        if index >= len(self._sample_ids) - 1:
            return
        self._select_index_silently(index + 1)
        self._update_button_state()
        self.sample_chosen.emit(self._sample_ids[index + 1])

    def _update_button_state(self) -> None:
        if not self._sample_ids:
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return
        index = self.sample_combo.currentIndex()
        self.prev_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(self._sample_ids) - 1)
        if 0 <= index < len(self._sample_ids):
            current = self._sample_ids[index]
            label = self._display_labels[index]
            self.sample_combo.setToolTip(current if label != current else "")
