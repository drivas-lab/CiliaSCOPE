"""Compact editor for experiment factor definitions and per-image values."""

from __future__ import annotations

import re
from dataclasses import dataclass

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.contracts.experiment_metadata import ExperimentMetadata, FactorDefinition
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier

from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.surfaces.load.metadata_errors import (
    EXPERIMENT_METADATA_ERROR_TYPES,
)

_FACTOR_KEY_CHARACTERS = re.compile(r"[^a-z0-9]+")


def _factor_key(label: str) -> str:
    return _FACTOR_KEY_CHARACTERS.sub("_", label.casefold()).strip("_")


@dataclass(frozen=True)
class _FactorDialogResult:
    definition: FactorDefinition | None
    value: str
    remove: bool = False


class _FactorDefinitionDialog(QDialog):
    """Collect details that are only needed while defining a factor."""

    def __init__(
        self,
        *,
        definition: FactorDefinition | None,
        value: str,
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add factor" if definition is None else f"Edit {definition.label}")
        self._original = definition
        self._remove = False

        self.label_edit = QLineEdit(self)
        self.label_edit.setText("" if definition is None else definition.label)
        self.label_edit.setPlaceholderText("e.g. Treatment")
        self.type_combo = QComboBox(self)
        for label, key in (
            ("Category", "categorical"),
            ("Ordered categories", "ordered"),
            ("Number", "continuous"),
        ):
            self.type_combo.addItem(label, key)
        if definition is not None:
            self.type_combo.setCurrentIndex(self.type_combo.findData(definition.value_type))
        self.value_edit = QLineEdit(self)
        self.value_edit.setText(value)
        self.value_edit.setPlaceholderText("Value for this image")
        self.unit_edit = QLineEdit(self)
        self.unit_edit.setText(
            "" if definition is None or definition.unit is None else definition.unit
        )
        self.unit_edit.setPlaceholderText("Optional, e.g. mM")
        self.order_edit = QLineEdit(self)
        self.order_edit.setText("" if definition is None else ", ".join(definition.ordered_values))
        self.order_edit.setPlaceholderText("low, medium, high")

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Factor", self.label_edit)
        form.addRow("Type", self.type_combo)
        form.addRow("Value", self.value_edit)
        form.addRow("Unit", self.unit_edit)
        self.order_label = QLabel("Order", self)
        form.addRow(self.order_label, self.order_edit)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.save_button = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        if self.save_button is not None:
            set_button_role(self.save_button, "primary")
        cancel = self.buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None:
            set_button_role(cancel, "secondary")

        button_row = QHBoxLayout()
        if definition is not None:
            self.remove_button = set_button_role(QPushButton("Remove factor", self), "destructive")
            self.remove_button.clicked.connect(self._accept_remove)
            button_row.addWidget(self.remove_button)
        button_row.addStretch(1)
        button_row.addWidget(self.buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            tokens.dock_content_margin_h_px,
            tokens.dock_content_margin_v_px,
            tokens.dock_content_margin_h_px,
            tokens.dock_content_margin_v_px,
        )
        layout.setSpacing(tokens.related_group_gap_px)
        layout.addLayout(form)
        layout.addLayout(button_row)

        self.label_edit.textChanged.connect(self._refresh_validity)
        self.value_edit.textChanged.connect(self._refresh_validity)
        self.unit_edit.textChanged.connect(self._refresh_validity)
        self.type_combo.currentIndexChanged.connect(self._refresh_type_fields)
        self.order_edit.textChanged.connect(self._refresh_validity)
        self._refresh_type_fields()

    def _accept_remove(self) -> None:
        self._remove = True
        self.accept()

    def _refresh_type_fields(self) -> None:
        value_type = self.type_combo.currentData()
        self.order_label.setVisible(value_type == "ordered")
        self.order_edit.setVisible(value_type == "ordered")
        self._refresh_validity()

    def _refresh_validity(self) -> None:
        label = self.label_edit.text().strip()
        value_type = self.type_combo.currentData()
        ordered_values = self._ordered_values() if value_type == "ordered" else ()
        definition_valid = False
        if label and (self._original is not None or _factor_key(label)):
            try:
                FactorDefinition(
                    key=self._original.key if self._original is not None else _factor_key(label),
                    label=label,
                    value_type=value_type,
                    unit=self.unit_edit.text().strip() or None,
                    ordered_values=ordered_values,
                )
            except (TypeError, ValueError):
                pass
            else:
                definition_valid = True
        if self.save_button is not None:
            self.save_button.setEnabled(definition_valid and bool(self.value_edit.text().strip()))

    def _ordered_values(self) -> tuple[str, ...]:
        return tuple(value.strip() for value in self.order_edit.text().split(",") if value.strip())

    def result_value(self) -> _FactorDialogResult:
        if self._remove:
            return _FactorDialogResult(None, "", remove=True)
        label = self.label_edit.text().strip()
        value_type = self.type_combo.currentData()
        key = self._original.key if self._original is not None else _factor_key(label)
        definition = FactorDefinition(
            key=key,
            label=label,
            value_type=value_type,
            unit=self.unit_edit.text().strip() or None,
            ordered_values=self._ordered_values() if value_type == "ordered" else (),
        )
        return _FactorDialogResult(definition, self.value_edit.text().strip())


class FactorEditor(QWidget):
    """Edit factor definitions and the current image's populated values."""

    factor_defined = Signal(object)
    factor_removed = Signal(str)
    value_changed = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._manifest: ExperimentMetadata | None = None
        self._sample_id: str | None = None
        self._store: ExperimentMetadataStore | None = None
        self._rows: dict[str, QWidget] = {}
        self._value_edits: dict[str, QLineEdit] = {}

        self._rows_layout = QVBoxLayout()
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(tokens.control_gap_px)
        self.add_factor_button = set_button_role(QPushButton("Add factor…", self), "secondary")
        self.add_factor_button.setEnabled(False)
        self.add_factor_button.setToolTip("Start or load a run before adding a factor.")
        self.add_factor_button.clicked.connect(self._on_add_factor)
        allow_narrow_width(self.add_factor_button)
        self.error_label = QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        set_status_tier(self.error_label, "warning")
        allow_narrow_width(self.error_label)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)
        layout.addLayout(self._rows_layout)
        layout.addWidget(self.add_factor_button)
        layout.addWidget(self.error_label)
        allow_narrow_width(self)

    def present(
        self,
        manifest: ExperimentMetadata | None,
        sample_id: str | None,
        store: ExperimentMetadataStore | None,
    ) -> None:
        self._manifest = manifest
        self._sample_id = sample_id
        self._store = store
        self.error_label.setVisible(False)
        self.add_factor_button.setEnabled(
            manifest is not None and sample_id is not None and store is not None
        )
        self.add_factor_button.setToolTip(
            "Define a factor and record its value for the selected image."
            if self.add_factor_button.isEnabled()
            else "Start or load a run before adding a factor."
        )
        self._rebuild_rows()

    def visible_factor_keys(self) -> tuple[str, ...]:
        return tuple(self._rows)

    def value_edit(self, factor_key: str) -> QLineEdit:
        return self._value_edits[factor_key]

    def define_factor(self, definition: FactorDefinition, value: str) -> None:
        store, sample_id = self._require_context()
        try:
            store.define_factor_value(sample_id, definition, value)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._show_error(user_facing_failure("Factor save", err))
            return
        self.factor_defined.emit(definition)
        self.value_changed.emit(definition.key, value)
        self._refresh_from_store("Factor saved; metadata refresh")

    def remove_factor(self, factor_key: str) -> None:
        store, sample_id = self._require_context()
        try:
            store.remove_factor(factor_key)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._show_error(user_facing_failure("Factor removal", err))
            return
        self.factor_removed.emit(factor_key)
        self._refresh_from_store("Factor removed; metadata refresh")

    def _require_context(self) -> tuple[ExperimentMetadataStore, str]:
        if self._store is None or self._sample_id is None:
            raise RuntimeError("open an image folder before editing factors")
        return self._store, self._sample_id

    def _rebuild_rows(self) -> None:
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows.clear()
        self._value_edits.clear()
        if self._manifest is None or self._sample_id is None:
            return
        image = self._manifest.image(self._sample_id)
        for definition in self._manifest.factors:
            value = image.factors.get(definition.key)
            self._add_row(definition, "" if value is None else value.value)

    def _add_row(self, definition: FactorDefinition, value: str) -> None:
        row = QWidget(self)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(tokens.field_gap_px)
        label = QLabel(definition.label, row)
        edit = QLineEdit(row)
        edit.setText(value)
        edit.setAccessibleName(f"{definition.label} value")
        edit.editingFinished.connect(
            lambda key=definition.key, field=edit: self._commit_value(key, field.text())
        )
        edit_button = set_button_role(QPushButton("Edit…", row), "secondary")
        edit_button.setToolTip(f"Edit the {definition.label} factor definition.")
        edit_button.clicked.connect(
            lambda _checked=False, factor=definition: self._on_edit_factor(factor)
        )
        row_layout.addWidget(label, 0)
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(edit_button, 0)
        for widget in (row, label, edit, edit_button):
            allow_narrow_width(widget)
        self._rows_layout.addWidget(row)
        self._rows[definition.key] = row
        self._value_edits[definition.key] = edit

    def _commit_value(self, factor_key: str, raw_value: str) -> None:
        store, sample_id = self._require_context()
        value = raw_value.strip()
        try:
            if value:
                store.set_factor_value(
                    sample_id,
                    factor_key,
                    value,
                    source="user_supplied",
                )
            else:
                store.clear_factor_value(sample_id, factor_key)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            message = user_facing_failure("Factor value save", err)
            if self._refresh_from_store("Metadata refresh"):
                self._show_error(message)
            return
        self.value_changed.emit(factor_key, value)
        self._refresh_from_store("Factor value saved; metadata refresh")

    def _refresh_from_store(self, action: str) -> bool:
        store, sample_id = self._require_context()
        try:
            manifest = store.read()
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._show_error(user_facing_failure(action, err))
            return False
        self.present(manifest, sample_id, store)
        return True

    def _on_add_factor(self) -> None:
        result = self._open_definition_dialog()
        if result is None:
            return
        definition, value = result
        self.define_factor(definition, value)

    def _on_edit_factor(self, definition: FactorDefinition) -> None:
        current = self._value_edits[definition.key].text()
        result = self._open_definition_dialog(definition, current)
        if result is None:
            return
        if isinstance(result, _FactorDialogResult):
            if result.remove:
                self.remove_factor(definition.key)
                return
            assert result.definition is not None
            self.define_factor(result.definition, result.value)
            return
        updated, value = result
        self.define_factor(updated, value)

    def _open_definition_dialog(
        self,
        definition: FactorDefinition | None = None,
        value: str = "",
    ) -> tuple[FactorDefinition, str] | _FactorDialogResult | None:
        dialog = _FactorDefinitionDialog(definition=definition, value=value, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        result = dialog.result_value()
        if result.remove:
            return result
        assert result.definition is not None
        return result.definition, result.value

    def _show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.setVisible(True)
