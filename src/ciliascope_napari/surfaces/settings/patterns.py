"""Pattern registry editor widgets for the Settings tab."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome import LabeledLineEditRow
from ciliascope.io.source.sample_identity import preview_pattern
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope.preferences.preferences_io import (
    PreferencesCorruptedError,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope.preferences.preferences_model import UserPreferences

PatternPreferenceField = Literal["filename_patterns", "folder_patterns"]


class PatternRegistryEditor(QWidget):
    """Single-pattern editor with live regex preview and persistent save."""

    def __init__(
        self,
        *,
        title: str,
        preference_field: PatternPreferenceField,
        initial_patterns: tuple[tuple[str, str], ...],
        preference_signals=None,
        update_preferences: Callable[..., UserPreferences],
        status=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(f"CiliaSCOPESettings{preference_field.title()}Editor")
        self._preference_field = preference_field
        self._patterns = tuple(initial_patterns)
        self._signals = preference_signals
        self._update_preferences = update_preferences
        self._status = status
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.title_label = QLabel(title, self)
        self.count_label = QLabel(f"Saved patterns: {len(self._patterns)}", self)
        self.name_edit = LabeledLineEditRow(
            "Name",
            "A name for this pattern, saved with the fields it pulls from each file name.",
            parent=self,
        )
        self.regex_edit = LabeledLineEditRow(
            "Pattern",
            "A regular expression whose named groups become the fields read "
            r"from each name, for example (?P<slide_id>.+)-Image\d+ reads the "
            "slide name.",
            parent=self,
        )
        self.regex_edit.line_edit.setPlaceholderText(
            r"For example: (?P<slide_id>.+)-Image\d+"
        )
        self.preview_edit = LabeledLineEditRow(
            "Preview",
            "An example file or folder name to test the pattern against.",
            parent=self,
        )
        self.preview_status_label = QLabel("No pattern entered.", self)
        self.save_button = set_button_role(QPushButton("Save pattern", self), "secondary")
        self.save_button.setEnabled(False)
        self.save_button.setToolTip("Enter a pattern that matches your example to save it.")

        for row in (self.name_edit, self.regex_edit, self.preview_edit):
            row.text_submitted.connect(lambda _text: self.refresh_preview())

        self.regex_edit.line_edit.textChanged.connect(lambda _text: self.refresh_preview())
        self.preview_edit.line_edit.textChanged.connect(
            lambda _text: self.refresh_preview()
        )
        self.name_edit.line_edit.textChanged.connect(lambda _text: self.refresh_preview())
        self.save_button.clicked.connect(self.save_current_pattern)

        for widget in (
            self.title_label,
            self.count_label,
            self.name_edit,
            self.regex_edit,
            self.preview_edit,
            self.preview_status_label,
            self.save_button,
        ):
            layout.addWidget(widget)

    def refresh_preview(self) -> None:
        """Refresh the named-group preview and Save enabled state."""

        name = self.name_edit.line_edit.text().strip()
        regex = self.regex_edit.line_edit.text().strip()
        text = self.preview_edit.line_edit.text().strip()
        if not regex or not text:
            self.preview_status_label.setText(
                "No pattern entered." if not regex else "Enter an example name to try the pattern on."
            )
            self.save_button.setEnabled(False)
            self.save_button.setToolTip(
                "Enter a pattern that matches your example to save it."
            )
            return
        status, fields = preview_pattern(regex, text)
        if status != "Match":
            self.preview_status_label.setText(status)
            self.save_button.setEnabled(False)
            self.save_button.setToolTip(
                "Enter a pattern that matches your example to save it."
            )
            return
        preview = ", ".join(f"{key}: {value}" for key, value in fields.items())
        if not name:
            # The pattern reads the example; it is saved under a name.
            self.preview_status_label.setText(f"{preview}. Enter a name to save it.")
            self.save_button.setEnabled(False)
            self.save_button.setToolTip("Enter a name to save this pattern.")
            return
        self.preview_status_label.setText(preview)
        self.save_button.setEnabled(True)
        self.save_button.setToolTip("Save this pattern for future file loads.")

    def save_current_pattern(self) -> None:
        """Persist the current valid pattern, replacing the same recipe id."""

        self.refresh_preview()
        if not self.save_button.isEnabled():
            return
        name = self.name_edit.line_edit.text().strip()
        regex = self.regex_edit.line_edit.text().strip()
        retained = tuple((n, r) for n, r in self._patterns if n != name)
        updated_patterns = (*retained, (name, regex))
        try:
            self._update_preferences(**{self._preference_field: updated_patterns})
        except (OSError, RuntimeError, ValueError) as exc:
            # A corrupt preferences file raises PreferencesCorruptedError (a
            # RuntimeError subclass) when the existing values are read back
            # to merge the update; surface it rather than crashing the save.
            self.preview_status_label.setText(
                user_facing_failure(
                    "Pattern save",
                    exc,
                    authored=(PreferencesCorruptedError,),
                )
            )
            self.save_button.setEnabled(False)
            self.save_button.setToolTip("Fix the save error and try again.")
            return
        self._patterns = updated_patterns
        self.count_label.setText(f"Saved patterns: {len(self._patterns)}")
        if self._status is not None:
            self._status("Pattern saved.")

    @property
    def patterns(self) -> tuple[tuple[str, str], ...]:
        return self._patterns
