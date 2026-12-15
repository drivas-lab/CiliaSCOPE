"""Settings panel for the marker library.

Lists every marker the merged library carries, grouped by scope
(core, user, cohort). Core entries come with the package and are
read-only. Cohort entries are declared in the cohort manifest editor
and are read-only here. User entries are the annotator's own
additions; they can be created, edited, and deleted from this panel
and persist to ``~/.ciliascope/user_markers.yaml``, which the marker
library reads on every load, so a marker added here is offered for every
channel.

A new marker can also be created from a channel's marker list on the Load
images tab. That opens :class:`NewMarkerDialog`, which carries the same
fields (:func:`add_marker_fields`), the same checks
(:func:`marker_entry_from_fields`) and the same save
(:func:`add_user_marker`) as this panel.

The marker_id is the lowercase-kebab identifier consumer registries
dispatch on (``^[a-z0-9]+(-[a-z0-9]+)*$``). It is immutable after
creation: a rename would orphan every channel binding and every
package that already cites the prior id. The display name carries
the human-readable form and is editable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import re

from dataclasses import dataclass

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox

from ciliascope.errors import InputRefusal
from ciliascope.knowledge.declared_markers import meaning_differences
from ciliascope.knowledge.markers import (
    MarkerLibraryEntry,
    _ALLOWED_CATEGORIES,
    _MARKER_ID_PATTERN,
    _load_default_core,
    load_user_marker_entries,
    save_user_marker_entries,
)
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure, user_facing_failure
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


_SCOPE_CORE = "core"
_SCOPE_USER = "user"
_SCOPE_COHORT = "cohort"

_SCOPE_LABELS = {
    _SCOPE_CORE: "Core (built-in)",
    _SCOPE_USER: "User",
    _SCOPE_COHORT: "Folder",
}

# The small tag after a marker's name in the list; the person's own markers carry none.
_SCOPE_TAGS = {
    _SCOPE_CORE: "built-in",
    _SCOPE_USER: "",
    _SCOPE_COHORT: "folder",
}

_INVALID_MARKER_ID_MESSAGE = (
    "A marker ID uses lowercase letters, digits, and single hyphens, "
    "for example acetyl-tubulin."
)

_DELETE_ENABLED_TOOLTIP = (
    "Remove the selected marker you added. Built-in markers can't be removed."
)
_DELETE_DISABLED_TOOLTIP = "Select a marker you added to remove it."
_SAVE_ENABLED_TOOLTIP = "Save this marker."
_SAVE_DISABLED_TOOLTIP = "Select or create a marker to save it."


def _is_valid_marker_id(text: str) -> bool:
    return bool(_MARKER_ID_PATTERN.fullmatch(text or ""))


def _parse_aliases(text: str) -> tuple[str, ...]:
    raw_parts = re.split(r"[\s,]+", (text or "").strip())
    return tuple(part for part in raw_parts if part)


@dataclass(frozen=True)
class MarkerFields:
    """The editable fields of a marker, as one form shows them."""

    marker_id_edit: QLineEdit
    display_name_edit: QLineEdit
    aliases_edit: QLineEdit
    category_combo: DockComboBox
    default_lut_edit: QLineEdit
    notes_edit: QLineEdit
    error_label: QLabel

    def clear_for_new(self) -> None:
        """Empty the fields for a new marker, with the defaults a new marker starts from."""

        self.marker_id_edit.setText("")
        self.display_name_edit.setText("")
        self.aliases_edit.setText("")
        self.category_combo.setCurrentText("unidentified")
        self.default_lut_edit.setText("gray")
        self.notes_edit.setText("")
        self.show_error("")

    def show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def entry(
        self, *, is_new: bool, taken_marker_ids: set[str]
    ) -> MarkerLibraryEntry:
        """The marker the fields describe; ``ValueError`` names what is wrong."""

        return marker_entry_from_fields(
            is_new=is_new,
            marker_id=self.marker_id_edit.text(),
            display_name=self.display_name_edit.text(),
            aliases_text=self.aliases_edit.text(),
            category=self.category_combo.currentText(),
            default_lut_id=self.default_lut_edit.text(),
            notes=self.notes_edit.text(),
            taken_marker_ids=taken_marker_ids,
        )


def _labeled_line_edit(parent: QWidget, layout: QVBoxLayout, title: str) -> QLineEdit:
    label = QLabel(title, parent)
    label.setWordWrap(True)
    label.setObjectName(f"CiliaSCOPEMarkersFieldLabel_{title}")
    layout.addWidget(label)
    edit = QLineEdit(parent)
    edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    allow_narrow_width(edit)
    layout.addWidget(edit)
    return edit


def add_marker_fields(parent: QWidget, layout: QVBoxLayout) -> MarkerFields:
    """Add a marker's fields to ``layout``: ID, names, category, colormap, notes."""

    marker_id_edit = _labeled_line_edit(parent, layout, "Marker ID")
    marker_id_edit.setObjectName("CiliaSCOPEMarkersMarkerIdEdit")
    marker_id_edit.setToolTip(
        "Lowercase letters, digits, and single hyphens, for example "
        "acetyl-tubulin. Fixed once created."
    )

    display_name_edit = _labeled_line_edit(parent, layout, "Display name")
    display_name_edit.setObjectName("CiliaSCOPEMarkersDisplayNameEdit")

    aliases_edit = _labeled_line_edit(
        parent, layout, "Other names (comma- or space-separated)"
    )
    aliases_edit.setObjectName("CiliaSCOPEMarkersAliasesEdit")
    aliases_edit.setToolTip(
        "Other names this stain is known by, matched when loading data. "
        "Write them in plain ASCII: gamma-tubulin, not γ-tubulin."
    )

    category_row = QHBoxLayout()
    category_label = QLabel("Category", parent)
    category_label.setObjectName("CiliaSCOPEMarkersCategoryLabel")
    category_row.addWidget(category_label)
    category_combo = DockComboBox(parent)
    category_combo.setObjectName("CiliaSCOPEMarkersCategoryCombo")
    for category in sorted(_ALLOWED_CATEGORIES):
        category_combo.addItem(category)
    category_row.addWidget(category_combo, 1)
    layout.addLayout(category_row)

    default_lut_edit = _labeled_line_edit(parent, layout, "Default colormap")
    default_lut_edit.setObjectName("CiliaSCOPEMarkersLutEdit")

    notes_edit = _labeled_line_edit(parent, layout, "Notes")
    notes_edit.setObjectName("CiliaSCOPEMarkersNotesEdit")

    error_label = QLabel("", parent)
    error_label.setObjectName("CiliaSCOPEMarkersErrorLabel")
    error_label.setWordWrap(True)
    set_status_tier(error_label, "warning")
    error_label.setVisible(False)
    allow_narrow_width(error_label)
    layout.addWidget(error_label)

    return MarkerFields(
        marker_id_edit=marker_id_edit,
        display_name_edit=display_name_edit,
        aliases_edit=aliases_edit,
        category_combo=category_combo,
        default_lut_edit=default_lut_edit,
        notes_edit=notes_edit,
        error_label=error_label,
    )


def marker_entry_from_fields(
    *,
    is_new: bool,
    marker_id: str,
    display_name: str,
    aliases_text: str,
    category: str,
    default_lut_id: str,
    notes: str,
    taken_marker_ids: set[str],
) -> MarkerLibraryEntry:
    """The marker a person described, or ``InputRefusal`` saying what to correct.

    A new marker needs an ID in the library's form that no marker of any
    scope uses; every marker needs a display name and a default colormap.
    A marker made here can be bound to a channel.
    """

    marker_id = marker_id.strip()
    display_name = display_name.strip()
    default_lut_id = default_lut_id.strip()
    if is_new and not _is_valid_marker_id(marker_id):
        raise InputRefusal(_INVALID_MARKER_ID_MESSAGE)
    if not display_name:
        raise InputRefusal("Display name is required.")
    if not default_lut_id:
        raise InputRefusal(
            "A default colormap is required. This is the napari colormap shown "
            "when this marker is on a channel (for example, green)."
        )
    if is_new and marker_id in taken_marker_ids:
        raise InputRefusal(f"A marker with the ID {marker_id} already exists.")
    return MarkerLibraryEntry(
        marker_id=marker_id,
        display_name=display_name,
        aliases=_parse_aliases(aliases_text),
        bindable=True,
        category=category.strip(),
        default_lut_id=default_lut_id,
        notes=notes.strip(),
    )


def add_user_marker(
    entry: MarkerLibraryEntry,
    *,
    load_user: Callable[[], Iterable[MarkerLibraryEntry]] = load_user_marker_entries,
    save_user: Callable[[Iterable[MarkerLibraryEntry]], object] = save_user_marker_entries,
) -> tuple[MarkerLibraryEntry, ...]:
    """Add ``entry`` to the person's own markers and save them; returns them all."""

    updated = (*tuple(load_user()), entry)
    save_user(updated)
    return updated


class NewMarkerDialog(QDialog):
    """Create one marker in the person's own markers, as Settings › Markers does.

    ``created`` is the marker once it was saved; it stays ``None`` when the
    dialog is cancelled.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        load_core: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        load_user: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        save_user: Callable[[Iterable[MarkerLibraryEntry]], object] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("New marker")
        self.setObjectName("CiliaSCOPENewMarkerDialog")
        self._load_core = load_core if load_core is not None else _default_load_core
        self._load_user = load_user if load_user is not None else load_user_marker_entries
        self._save_user = save_user if save_user is not None else save_user_marker_entries
        self.created: MarkerLibraryEntry | None = None

        layout = QVBoxLayout(self)
        self.fields = add_marker_fields(self, layout)
        self.fields.clear_for_new()
        buttons = QHBoxLayout()
        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.save_button = set_button_role(QPushButton("Save", self), "primary")
        self.save_button.setToolTip(_SAVE_ENABLED_TOOLTIP)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)
        self.cancel_button.clicked.connect(self.reject)
        self.save_button.clicked.connect(self.save)
        self.fields.marker_id_edit.setFocus()

    def save(self) -> None:
        """Save the marker the fields describe, or say in the dialog what to correct."""

        try:
            taken = {entry.marker_id for entry in self._load_core()}
            taken.update(entry.marker_id for entry in self._load_user())
            entry = self.fields.entry(is_new=True, taken_marker_ids=taken)
            add_user_marker(entry, load_user=self._load_user, save_user=self._save_user)
        except (OSError, ValueError) as exc:
            self.fields.show_error(refusal_or_failure("Saving the marker", exc))
            return
        self.created = entry
        self.accept()


def exec_new_marker_dialog(dialog: NewMarkerDialog) -> int:
    """Show ``dialog`` and wait for the person to save or cancel it."""

    return dialog.exec_()


class MarkersSection(QWidget):
    """Settings panel listing core / user / cohort marker library entries.

    ``open_sample_markers`` returns the marker definitions the package open
    on the canvas carried. A user marker is not saved with a definition
    that gives one of them a different category or bindability: the open
    image's channels would then name one marker id two ways, which the marker
    library refuses. A definition that differs only in how the marker is
    shown or documented is saved and used for display.
    """

    # Emitted after the user marker library file is written (a marker added,
    # edited or removed). The dock refills the Load images tab's marker
    # dropdowns from it, so a declared marker can be bound at once.
    library_changed = Signal()

    # The person's own markers were saved; every marker list offering
    # markers for a channel reads them again.
    user_markers_saved = Signal()

    def __init__(
        self,
        *,
        load_core: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        load_user: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        load_cohort: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        save_user: Callable[[Iterable[MarkerLibraryEntry]], object] | None = None,
        open_sample_markers: Callable[[], Iterable[MarkerLibraryEntry]] | None = None,
        status: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEMarkersSection")
        allow_narrow_width(self)

        self._load_core = load_core if load_core is not None else _default_load_core
        self._load_user = load_user if load_user is not None else load_user_marker_entries
        self._load_cohort = load_cohort if load_cohort is not None else _default_load_cohort
        self._save_user = save_user if save_user is not None else save_user_marker_entries
        self._open_sample_markers = open_sample_markers or (lambda: ())
        self._status = status

        self._core_entries: tuple[MarkerLibraryEntry, ...] = ()
        self._user_entries: tuple[MarkerLibraryEntry, ...] = ()
        self._cohort_entries: tuple[MarkerLibraryEntry, ...] = ()
        self._editing_marker_id: str | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(self._build_library_group())
        self.editor_group = self._build_editor_group()
        layout.addWidget(self.editor_group)
        layout.addStretch(1)

        self.reload()

    # ------------------------------------------------------------------ build

    def _build_library_group(self) -> SectionGroup:
        group = SectionGroup(
            "Marker library",
            (
                "Every marker CiliaSCOPE knows, grouped by where it comes from. "
                "Built-in markers are read-only; the markers you add can be "
                "edited here."
            ),
            self,
        )
        group.setObjectName("CiliaSCOPEMarkersLibraryGroup")
        layout = group.layout()

        self.entry_list = QListWidget(group)
        self.entry_list.setObjectName("CiliaSCOPEMarkersEntryList")
        self.entry_list.setSelectionMode(QListWidget.SingleSelection)
        self.entry_list.setUniformItemSizes(False)
        self.entry_list.setTextElideMode(Qt.ElideRight)
        self.entry_list.itemSelectionChanged.connect(self._on_entry_selected)
        allow_narrow_width(self.entry_list)
        layout.addWidget(self.entry_list)

        button_row = QVBoxLayout()
        button_row.setSpacing(4)
        self.new_button = set_button_role(QPushButton("New marker", group), "primary")
        self.new_button.setObjectName("CiliaSCOPEMarkersNewButton")
        self.new_button.setToolTip(
            "Start a new marker. It's saved when you press Save."
        )
        self.new_button.clicked.connect(self._on_new_clicked)
        button_row.addWidget(self.new_button)
        self.delete_button = set_button_role(
            QPushButton("Delete marker…", group), "destructive"
        )
        self.delete_button.setObjectName("CiliaSCOPEMarkersDeleteButton")
        self.delete_button.clicked.connect(self._on_delete_clicked)
        self._set_delete_enabled(False)
        button_row.addWidget(self.delete_button)
        layout.addLayout(button_row)
        return group

    def _build_editor_group(self) -> SectionGroup:
        group = SectionGroup(
            "Marker editor",
            (
                "Edit the selected marker. Its ID is fixed once created, so "
                "channels already using it keep working."
            ),
            self,
        )
        group.setObjectName("CiliaSCOPEMarkersEditorGroup")
        layout = group.layout()

        self.scope_label = QLabel("No marker selected.", group)
        self.scope_label.setObjectName("CiliaSCOPEMarkersScopeLabel")
        self.scope_label.setWordWrap(True)
        set_status_tier(self.scope_label, "neutral")
        allow_narrow_width(self.scope_label)
        layout.addWidget(self.scope_label)

        self.fields = add_marker_fields(group, layout)
        self.marker_id_edit = self.fields.marker_id_edit
        self.display_name_edit = self.fields.display_name_edit
        self.aliases_edit = self.fields.aliases_edit
        self.category_combo = self.fields.category_combo
        self.default_lut_edit = self.fields.default_lut_edit
        self.notes_edit = self.fields.notes_edit
        self.error_label = self.fields.error_label

        save_row = QVBoxLayout()
        self.save_button = set_button_role(QPushButton("Save", group), "primary")
        self.save_button.setObjectName("CiliaSCOPEMarkersSaveButton")
        self.save_button.setToolTip(_SAVE_DISABLED_TOOLTIP)
        self.save_button.clicked.connect(self._on_save_clicked)
        self.save_button.setEnabled(False)
        save_row.addWidget(self.save_button)
        layout.addLayout(save_row)

        self._set_editor_enabled(False)
        return group

    # -------------------------------------------------------------- behavior

    def reload(self) -> None:
        """Re-read all three scopes from their sources and repopulate the list."""

        self._core_entries = tuple(self._load_core())
        self._user_entries = tuple(self._load_user())
        self._cohort_entries = tuple(self._load_cohort())
        self._populate_list()
        self._editing_marker_id = None
        self._clear_editor()

    def _populate_list(self) -> None:
        self.entry_list.blockSignals(True)
        self.entry_list.clear()
        for scope, entries in (
            (_SCOPE_USER, self._user_entries),
            (_SCOPE_COHORT, self._cohort_entries),
            (_SCOPE_CORE, self._core_entries),
        ):
            for entry in sorted(entries, key=lambda e: e.display_name.lower()):
                # The stain's name, with a small tag for where it comes from;
                # its ID and whether it can be edited are on hover.
                tag = _SCOPE_TAGS[scope]
                label = f"{entry.display_name} · {tag}" if tag else entry.display_name
                item = QListWidgetItem(label, self.entry_list)
                item.setData(Qt.UserRole, (scope, entry.marker_id))
                tooltip_lines = [f"{entry.display_name} ({entry.marker_id})"]
                if scope != _SCOPE_USER:
                    tooltip_lines.append(
                        f"{_SCOPE_LABELS[scope]} entries are read-only."
                    )
                item.setToolTip("\n".join(tooltip_lines))
        self.entry_list.blockSignals(False)

    def _on_entry_selected(self) -> None:
        item = self.entry_list.currentItem()
        if item is None:
            self._set_editor_enabled(False)
            self.scope_label.setText("No marker selected.")
            self.editor_group.setVisible(False)
            self._set_delete_enabled(False)
            self._editing_marker_id = None
            return
        scope, marker_id = item.data(Qt.UserRole)
        entry = self._lookup_entry(scope, marker_id)
        if entry is None:
            return
        self._editing_marker_id = entry.marker_id if scope == _SCOPE_USER else None
        self._load_entry_into_editor(entry, scope=scope)

    def _lookup_entry(self, scope: str, marker_id: str) -> MarkerLibraryEntry | None:
        for candidate_scope, entries in (
            (_SCOPE_USER, self._user_entries),
            (_SCOPE_COHORT, self._cohort_entries),
            (_SCOPE_CORE, self._core_entries),
        ):
            if candidate_scope != scope:
                continue
            for entry in entries:
                if entry.marker_id == marker_id:
                    return entry
        return None

    def _load_entry_into_editor(
        self, entry: MarkerLibraryEntry, *, scope: str
    ) -> None:
        editable = scope == _SCOPE_USER
        self.scope_label.setText(
            f"{_SCOPE_LABELS[scope]} entry"
            + ("" if editable else " (read-only here)")
        )
        self.marker_id_edit.setText(entry.marker_id)
        self.display_name_edit.setText(entry.display_name)
        self.aliases_edit.setText(", ".join(entry.aliases))
        self.category_combo.setCurrentText(entry.category)
        self.default_lut_edit.setText(entry.default_lut_id)
        self.notes_edit.setText(entry.notes)
        self.marker_id_edit.setReadOnly(True)
        self._set_editor_enabled(editable, allow_marker_id=False)
        self.editor_group.setVisible(True)
        self._set_delete_enabled(editable)
        self.error_label.setVisible(False)
        self.error_label.setText("")

    def _on_new_clicked(self) -> None:
        self.entry_list.clearSelection()
        self._editing_marker_id = None
        self.scope_label.setText("New marker (unsaved).")
        self.fields.clear_for_new()
        self.marker_id_edit.setReadOnly(False)
        self._set_editor_enabled(True, allow_marker_id=True)
        self.editor_group.setVisible(True)
        self._set_delete_enabled(False)
        self.marker_id_edit.setFocus()

    def _on_delete_clicked(self) -> None:
        item = self.entry_list.currentItem()
        if item is None:
            return
        scope, marker_id = item.data(Qt.UserRole)
        if scope != _SCOPE_USER:
            return
        confirm = QMessageBox.question(
            self,
            "Delete marker",
            f"Delete the marker {marker_id}? Channels already using it keep "
            f"working, but its name and other names will be gone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        remaining = tuple(e for e in self._user_entries if e.marker_id != marker_id)
        try:
            self._save_user(remaining)
        except (OSError, ValueError) as exc:
            self._show_error(user_facing_failure("Saving your markers", exc))
            return
        self._user_entries = remaining
        self._populate_list()
        self._editing_marker_id = None
        self._clear_editor()
        self.user_markers_saved.emit()
        self._notify(f"Deleted marker {marker_id}.")
        self.library_changed.emit()

    def _on_save_clicked(self) -> None:
        is_new = self._editing_marker_id is None
        taken = {
            e.marker_id
            for e in (*self._user_entries, *self._core_entries, *self._cohort_entries)
        }
        try:
            entry = self.fields.entry(is_new=is_new, taken_marker_ids=taken)
        except ValueError as exc:
            self._show_error(refusal_or_failure("Saving the marker", exc))
            return

        carried = next(
            (e for e in self._open_sample_markers() if e.marker_id == entry.marker_id), None
        )
        if carried is not None and meaning_differences(carried, entry):
            self._show_error(
                f"The open image uses {entry.marker_id} for a different stain. "
                "Close it or pick another ID."
            )
            return

        if is_new:
            updated = (*self._user_entries, entry)
        else:
            updated = tuple(
                entry if e.marker_id == self._editing_marker_id else e
                for e in self._user_entries
            )
        try:
            self._save_user(updated)
        except (OSError, ValueError) as exc:
            self._show_error(user_facing_failure("Saving your markers", exc))
            return
        self._user_entries = updated
        self._populate_list()
        self._editing_marker_id = entry.marker_id
        # Re-select the saved entry so the editor reflects the persisted state.
        for index in range(self.entry_list.count()):
            item = self.entry_list.item(index)
            data = item.data(Qt.UserRole)
            if data == (_SCOPE_USER, entry.marker_id):
                self.entry_list.setCurrentRow(index)
                break
        self.error_label.setVisible(False)
        self.error_label.setText("")
        self.user_markers_saved.emit()
        self._notify(
            f"{'Added' if is_new else 'Updated'} marker {entry.marker_id}."
        )
        self.library_changed.emit()

    # ---------------------------------------------------------------- helpers

    def _set_delete_enabled(self, enabled: bool) -> None:
        self.delete_button.setEnabled(enabled)
        self.delete_button.setToolTip(
            _DELETE_ENABLED_TOOLTIP if enabled else _DELETE_DISABLED_TOOLTIP
        )

    def _set_editor_enabled(
        self, enabled: bool, *, allow_marker_id: bool = False
    ) -> None:
        for widget in (
            self.display_name_edit,
            self.aliases_edit,
            self.category_combo,
            self.default_lut_edit,
            self.notes_edit,
            self.save_button,
        ):
            widget.setEnabled(enabled)
        self.save_button.setToolTip(
            _SAVE_ENABLED_TOOLTIP if enabled else _SAVE_DISABLED_TOOLTIP
        )
        self.marker_id_edit.setReadOnly(not (enabled and allow_marker_id))
        self.marker_id_edit.setEnabled(enabled)

    def _clear_editor(self) -> None:
        # The editor is shown once a marker is selected or New marker is pressed.
        self.editor_group.setVisible(False)
        self.scope_label.setText("No marker selected.")
        self.marker_id_edit.setText("")
        self.display_name_edit.setText("")
        self.aliases_edit.setText("")
        self.default_lut_edit.setText("gray")
        self.notes_edit.setText("")
        self._set_editor_enabled(False)
        self._set_delete_enabled(False)
        self.error_label.setVisible(False)
        self.error_label.setText("")

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)

    def _notify(self, message: str) -> None:
        if self._status is not None:
            self._status(message)

    @property
    def user_entries(self) -> tuple[MarkerLibraryEntry, ...]:
        return self._user_entries


def _default_load_core() -> tuple[MarkerLibraryEntry, ...]:
    """Return the core-only entries (no user, no cohort) for the panel."""

    return _load_default_core()


def _default_load_cohort() -> tuple[MarkerLibraryEntry, ...]:
    """Return the empty cohort scope until a cohort manifest is loaded.

    The napari surface does not currently hold a loaded
    :class:`CohortManifest` reference; the analysis runner consumes
    cohort manifests off disk, but the plugin reads at the sample-
    package level. Callers can inject a cohort feed via
    ``MarkersSection(load_cohort=...)`` once a surface that owns the
    loaded manifest lands.
    """

    return ()
