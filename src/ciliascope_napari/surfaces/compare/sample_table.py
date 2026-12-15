"""Editable image assignments for a comparison project."""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

from qtpy.QtCore import QItemSelectionModel, Qt, Signal
from qtpy.QtGui import QColor, QFontMetrics, QPalette
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTableWidgetSelectionRange,
)

from ciliascope.analysis.compare.project import (
    ASSUMED_REPLICATE_LABEL,
    AnalysisProject,
    ImageKey,
)
from ciliascope.analysis.compare.suggestions import PrefillSuggestions

_KEY_ROLE = Qt.UserRole
_SUGGESTION_ROLE = Qt.UserRole + 1
_ASSUMED_ROLE = Qt.UserRole + 2
_SUGGESTION_TOOLTIP = "Suggested, not assigned: accept it below or type a value."
_ASSUMED_TOOLTIP = "No Replicate set, so this image is summarized but not tested; type one to set it."
# The design columns stay wide enough to read a suggestion whole; the image
# name takes the rest of the width.
_DESIGN_COLUMN_MIN_PX = 120


def placeholder_text(suggestion: str | None, assumed: bool) -> str | None:
    """What an empty assignment cell shows in place of a value, or ``None``."""

    if assumed:
        label = ASSUMED_REPLICATE_LABEL
        return f"{label}, suggested {suggestion}" if suggestion else label
    return f"Suggested: {suggestion}" if suggestion else None


class _SuggestionDelegate(QStyledItemDelegate):
    def __init__(self, muted_color: QColor, parent=None) -> None:
        super().__init__(parent)
        self._muted_color = QColor(muted_color)

    def set_muted_color(self, color: QColor) -> None:
        self._muted_color = QColor(color)

    @override
    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        placeholder = placeholder_text(
            index.data(_SUGGESTION_ROLE), bool(index.data(_ASSUMED_ROLE))
        )
        if placeholder and not index.data(Qt.DisplayRole):
            # Painting and sizeHint must see the same text, including its state.
            option.text = placeholder
            option.features |= QStyleOptionViewItem.HasDisplay
            option.palette.setColor(QPalette.ColorRole.Text, self._muted_color)
            option.font.setItalic(True)
            option.fontMetrics = QFontMetrics(option.font)

    @override
    def setEditorData(self, editor, index) -> None:
        super().setEditorData(editor, index)
        suggestion = index.data(_SUGGESTION_ROLE)
        if suggestion and not index.data(Qt.EditRole):
            editor.setText(str(suggestion))
            editor.selectAll()


class SampleTable(QTableWidget):
    """Show included images and emit persistent assignment edits."""

    assignment_changed = Signal(object, str, object)

    def __init__(self, *, muted_color: QColor, parent=None) -> None:
        super().__init__(parent)
        self._rendering = False
        self._delegate = _SuggestionDelegate(muted_color, self)
        self.setItemDelegate(self._delegate)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(False)
        self.itemChanged.connect(self._item_changed)

    def set_muted_color(self, color: QColor) -> None:
        self._delegate.set_muted_color(color)
        self.viewport().update()

    @override
    def sizeHintForColumn(self, column: int) -> int:  # noqa: N802 - Qt override
        width = super().sizeHintForColumn(column)
        if column in (3, 4):
            return max(width, _DESIGN_COLUMN_MIN_PX)
        return width

    def set_project(
        self,
        project: AnalysisProject,
        suggestions: PrefillSuggestions,
        run_names: Mapping[str, str] | None = None,
        image_prefixes: Mapping[str, str] | None = None,
    ) -> None:
        """Show ``project``'s images, each run under its name in ``run_names``.

        A batch names each image ``<folder>__<field>``; ``image_prefixes``
        gives each run's ``<folder>`` (by default its name) so the image cell
        shows only the field.
        """
        # Rebuilding the rows must not cost the user their selection or the
        # cell they were editing: bulk assignment and column walking depend
        # on both surviving the edit that rebuilt the table.
        selected = set(self.selected_keys())
        current = self.currentIndex()
        current_key = self.item(current.row(), 0).data(_KEY_ROLE) if current.isValid() else None
        current_column = current.column() if current.isValid() else 0
        self._rendering = True
        try:
            columns = (
                "Include",
                "Image",
                "Folder",
                "Group",
                "Replicate",
                *project.metadata_columns,
            )
            self.clear()
            self.setColumnCount(len(columns))
            self.setHorizontalHeaderLabels(columns)
            # The image name stretches and the design columns keep their
            # content width, including any unconfirmed metadata suggestions,
            # and never less than a suggestion needs to be read.
            self.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            for column in range(2, len(columns)):
                self.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
            self.setRowCount(len(project.images))
            for row, image in enumerate(project.images):
                key = (image.run_id, image.sample_id)
                include = QTableWidgetItem()
                include.setData(_KEY_ROLE, key)
                include.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                include.setCheckState(Qt.Checked if image.include else Qt.Unchecked)
                self.setItem(row, 0, include)
                folder = (run_names or {}).get(image.run_id, image.run_id)
                # The run is its own column, so the image cell shows only the field.
                prefix = (image_prefixes or run_names or {}).get(image.run_id, image.run_id)
                image_name = image.sample_id.removeprefix(f"{prefix}__")
                for column, text in ((1, image_name), (2, folder)):
                    item = QTableWidgetItem(text)
                    item.setData(_KEY_ROLE, key)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    if text != image.sample_id and column == 1:
                        item.setToolTip(image.sample_id)
                    self.setItem(row, column, item)
                group_suggestion = next(
                    (
                        factor.values.get(key)
                        for factor in suggestions.factors
                        if factor.values.get(key)
                    ),
                    None,
                )
                self._set_assignment_item(row, 3, key, image.group, group_suggestion)
                self._set_assignment_item(
                    row,
                    4,
                    key,
                    image.replicate,
                    suggestions.replicate.get(key),
                    assumed=image.replicate_assumed,
                )
                for offset, name in enumerate(project.metadata_columns, 5):
                    self._set_assignment_item(row, offset, key, image.metadata.get(name), None)
            last_column = self.columnCount() - 1
            for row in range(self.rowCount()):
                key = self.item(row, 0).data(_KEY_ROLE)
                if key in selected:
                    self.setRangeSelected(
                        QTableWidgetSelectionRange(row, 0, row, last_column), True
                    )
                if key == current_key:
                    self.setCurrentItem(
                        self.item(row, min(current_column, last_column)),
                        QItemSelectionModel.NoUpdate,
                    )
        finally:
            self._rendering = False

    def _set_assignment_item(
        self,
        row: int,
        column: int,
        key: ImageKey,
        value: str | None,
        suggestion: str | None,
        *,
        assumed: bool = False,
    ) -> None:
        item = QTableWidgetItem(value or "")
        item.setData(_KEY_ROLE, key)
        if not value and suggestion:
            item.setData(_SUGGESTION_ROLE, suggestion)
            item.setToolTip(_SUGGESTION_TOOLTIP)
        if not value and assumed:
            item.setData(_ASSUMED_ROLE, True)
            item.setToolTip(
                _ASSUMED_TOOLTIP
                if not suggestion
                else "No Replicate set, so this image is summarized but not tested; accept the suggestion below."
            )
        self.setItem(row, column, item)

    def selected_keys(self) -> tuple[ImageKey, ...]:
        rows = sorted({index.row() for index in self.selectedIndexes()})
        return tuple(self.item(row, 0).data(_KEY_ROLE) for row in rows)

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._rendering:
            return
        key = item.data(_KEY_ROLE)
        if key is None:
            return
        if item.column() == 0:
            self.assignment_changed.emit((key,), "include", item.checkState() == Qt.Checked)
            return
        fields = {3: "group", 4: "replicate"}
        field = fields.get(item.column())
        if field is None and item.column() >= 5:
            field = self.horizontalHeaderItem(item.column()).text()
        if field is not None:
            self.assignment_changed.emit((key,), field, item.text().strip())


__all__ = ["SampleTable"]
