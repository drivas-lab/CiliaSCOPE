"""Typed Save-tab blocker disclosure widget.

The disclosure renders one row per active ``BlockerCategory``. Each row
shows a "{count} {plural form}" title, an "Open {Tab}" routing button,
an iterate button that steps selection through the category's entries,
and an expand toggle that reveals the per-entry list beneath the row.
The top-level disclosure has no master toggle; categories with at least
one entry render directly. A category of one entry has no list to show:
its row already says it. An expanded list shows the first
``ENTRIES_LISTED`` entries and counts the rest; the iterate button still
steps through every entry.
"""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.ports.save_blockers import (
    BlockerCategory,
    BlockerEntry,
    ExportBlockerReport,
    category_object_count,
    category_row_title,
    workflow_tab_chip_text,
)
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome import visual_tokens as tokens

# How many entries an expanded category lists before it counts the rest. An
# image can have hundreds of cilia without a parent; a row per cilium would
# push Finalize off the screen.
ENTRIES_LISTED = 5


def open_button_destination(tab: WorkflowTab) -> str | None:
    """What a blocker row's Open button opens, named from where the list sits.

    The list is in Save for training, inside Masks. A fix in another tab
    opens that tab; a fix in another section of Masks opens that section by
    its name; a fix to the masks themselves opens Masks at its top, where the
    masks are edited; a fix in Save for training itself has nothing to open.
    """

    if tab is WorkflowTab.SAVE:
        return None
    sections = {
        WorkflowTab.PARENT_LINKS: "Parent links",
        WorkflowTab.BASAL: "Basal bodies",
    }
    return sections.get(tab) or workflow_tab_chip_text(tab)


def expand_button_text(*, expanded: bool) -> str:
    """The words on the button that shows or hides a category's entries."""

    return "Hide list" if expanded else "Show list"


def _entry_carries_offender(entry: BlockerEntry) -> bool:
    """True when this entry names a specific cilium or nucleus.

    A Select or Next button only adds value when there is a concrete
    object to select; without one it duplicates the Open button.
    """

    return entry.cilium_id is not None or entry.nucleus_id is not None


class _EntryRow(QWidget):
    """One per-entry row inside an expanded category."""

    activated = Signal(object)

    def __init__(self, entry: BlockerEntry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("CiliaSCOPESaveBlockerEntryRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.field_gap_px)

        self.message_label = QLabel(entry.message, self)
        self.message_label.setObjectName("CiliaSCOPESaveBlockerEntryMessage")
        self.message_label.setWordWrap(True)
        self.message_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.message_label)
        layout.addWidget(self.message_label, 1)

        self.activate_button = set_button_role(QPushButton("Select", self), "secondary")
        self.activate_button.setObjectName("CiliaSCOPESaveBlockerEntryActivate")
        self.activate_button.setToolTip(entry.message)
        self.activate_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.activate_button.clicked.connect(lambda: self.activated.emit(entry))
        # Select is offered only for an entry that names an object to select.
        self.activate_button.setVisible(_entry_carries_offender(entry))
        layout.addWidget(self.activate_button)


class _CategoryRow(QWidget):
    """Title row for one blocker category with iterate and expand."""

    open_tab_clicked = Signal(object)
    iterate_clicked = Signal()
    expand_toggled = Signal(bool)

    def __init__(
        self,
        category: BlockerCategory,
        entries: tuple[BlockerEntry, ...],
        *,
        activatable: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.category = category
        self.entries = entries
        self.setObjectName("CiliaSCOPESaveBlockerCategoryRow")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.micro_gap_px)

        self.title_label = QLabel(
            category_row_title(category, category_object_count(entries)), self
        )
        self.title_label.setObjectName("CiliaSCOPESaveBlockerCategoryRowTitle")
        self.title_label.setWordWrap(True)
        self.title_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.title_label)
        # The title shares its line with the list toggle, and the buttons that
        # go to the fix have the line below to themselves: side by side with
        # the toggle, "Open Load images" is cut short at the dock's width.
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(tokens.field_gap_px)
        title_row.addWidget(self.title_label, 1)
        layout.addLayout(title_row)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(tokens.field_gap_px)
        layout.addLayout(action_row)

        target_tab = entries[0].target_tab
        self.open_button = set_button_role(QPushButton(self), "secondary")
        self.open_button.setObjectName("CiliaSCOPESaveBlockerCategoryOpenTab")
        destination = open_button_destination(target_tab)
        self.open_button.setText(f"Open {destination}" if destination else "")
        if destination is not None:
            self.open_button.setToolTip(
                f"Open {destination} to address these blockers."
                if activatable
                else f"{destination} is unavailable in this dock."
            )
        self.open_button.setEnabled(activatable)
        # A blocker resolved in Save for training, where this list is,
        # has nowhere to open.
        self.open_button.setVisible(destination is not None)
        self.open_button.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.open_button.clicked.connect(lambda: self.open_tab_clicked.emit(target_tab))
        action_row.addWidget(self.open_button)

        # Iterate selects the offending cilium. Hide the button when
        # no entry in this category carries a cilium id: without an
        # offender to select, iterate would just duplicate Open Tab.
        # Label as "Select" when there is a single entry (no stepping
        # required) and "Next" when there are multiple, so the verb
        # tracks what the click actually does.
        has_offender = any(_entry_carries_offender(entry) for entry in entries)
        iterate_label = "Select" if len(entries) == 1 else "Next"
        self.iterate_button = set_button_role(
            QPushButton(iterate_label, self), "secondary"
        )
        self.iterate_button.setObjectName("CiliaSCOPESaveBlockerCategoryIterate")
        self.iterate_button.setToolTip(
            "Select the offending cilium and center it on the canvas."
            if len(entries) == 1
            else "Step through the entries in this category, selecting each in turn."
        )
        self.iterate_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.iterate_button.clicked.connect(self.iterate_clicked.emit)
        self.iterate_button.setVisible(has_offender)
        action_row.addWidget(self.iterate_button)

        action_row.addStretch(1)

        # A bordered button, so the control that lists the entries reads as
        # one a person can press rather than as a stray word.
        self.expand_button = set_button_role(QPushButton(self), "secondary")
        self.expand_button.setObjectName("CiliaSCOPESaveBlockerCategoryExpand")
        self.expand_button.setText(expand_button_text(expanded=False))
        self.expand_button.setCheckable(True)
        self.expand_button.setChecked(False)
        self.expand_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.expand_button.toggled.connect(self._on_expand_toggled)
        # The row of a one-entry category already says what that entry says.
        self.expand_button.setVisible(len(entries) > 1)
        title_row.addWidget(self.expand_button, 0, Qt.AlignTop)

    def _on_expand_toggled(self, checked: bool) -> None:
        self.expand_button.setText(expand_button_text(expanded=checked))
        self.expand_toggled.emit(checked)


class SaveBlockerDisclosure(QWidget):
    """Disclosure listing every Save blocker grouped by policy category."""

    def __init__(
        self,
        *,
        activate_workflow_tab: Callable[[WorkflowTab], None] | None = None,
        activate_blocker_entry: Callable[[BlockerEntry], None] | None = None,
        can_activate_workflow_tab: Callable[[WorkflowTab], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._activate_workflow_tab = activate_workflow_tab
        self._activate_blocker_entry = activate_blocker_entry
        self._can_activate_workflow_tab = can_activate_workflow_tab
        self._report = ExportBlockerReport(blockers=())
        self._iterate_indices: dict[BlockerCategory, int] = {}
        self._expanded_categories: set[BlockerCategory] = set()
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        self.rows_container = QFrame(self)
        self.rows_container.setObjectName("CiliaSCOPESaveBlockerRowsContainer")
        self.rows_container.setFrameShape(QFrame.NoFrame)
        self.rows_container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        allow_narrow_width(self.rows_container)
        self._rows_layout = QVBoxLayout(self.rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(tokens.field_gap_px)
        layout.addWidget(self.rows_container)

    def set_report(self, report: ExportBlockerReport) -> None:
        """Replace the rendered blocker report.

        Expand state survives an interim empty-report reset; the export
        section clears the panel before every refresh, and the
        annotator's per-category expansions should reappear once the
        next real report lands.
        """

        self._report = report
        self._clear_rows()
        self._iterate_indices = {}
        if not report.blockers:
            self.rows_container.setVisible(False)
            return
        active_categories = {
            category for category, entries in report.by_category().items() if entries
        }
        self._expanded_categories &= active_categories
        self.rows_container.setVisible(True)
        self._render_report(report)

    def _clear_rows(self) -> None:
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _render_report(self, report: ExportBlockerReport) -> None:
        grouped = report.by_category()
        for category in BlockerCategory:
            entries = grouped[category]
            if not entries:
                continue
            entry_tuple = tuple(entries)
            target_tab = entry_tuple[0].target_tab
            section = QFrame(self.rows_container)
            section.setObjectName("CiliaSCOPESaveBlockerCategorySection")
            section_layout = QVBoxLayout(section)
            section_layout.setContentsMargins(0, 0, 0, 0)
            section_layout.setSpacing(tokens.micro_gap_px)

            row = _CategoryRow(
                category,
                entry_tuple,
                activatable=self._target_is_activatable(target_tab),
                parent=section,
            )
            row.open_tab_clicked.connect(self._on_open_tab_clicked)
            row.iterate_clicked.connect(
                lambda _category=category: self._on_iterate_clicked(_category)
            )
            section_layout.addWidget(row)

            entries_frame = QFrame(section)
            entries_frame.setObjectName("CiliaSCOPESaveBlockerCategoryEntries")
            entries_frame.setSizePolicy(
                QSizePolicy.Expanding, QSizePolicy.Preferred
            )
            allow_narrow_width(entries_frame)
            entries_layout = QVBoxLayout(entries_frame)
            entries_layout.setContentsMargins(2 * tokens.related_group_gap_px, 0, 0, 0)
            entries_layout.setSpacing(tokens.micro_gap_px)
            for entry in entry_tuple[:ENTRIES_LISTED]:
                entry_row = _EntryRow(entry, parent=entries_frame)
                entry_row.activated.connect(self._on_entry_activated)
                entries_layout.addWidget(entry_row)
            unlisted = len(entry_tuple) - ENTRIES_LISTED
            if unlisted > 0:
                more = QLabel(f"and {unlisted} more", entries_frame)
                more.setObjectName("CiliaSCOPESaveBlockerEntriesMore")
                entries_layout.addWidget(more)
            section_layout.addWidget(entries_frame)
            initially_expanded = category in self._expanded_categories
            entries_frame.setVisible(initially_expanded)
            row.expand_button.blockSignals(True)
            try:
                row.expand_button.setChecked(initially_expanded)
            finally:
                row.expand_button.blockSignals(False)
            row.expand_button.setText(expand_button_text(expanded=initially_expanded))
            row.expand_toggled.connect(
                lambda checked, _category=category, _frame=entries_frame: self._on_category_expand_toggled(
                    _category, _frame, checked
                )
            )

            self._rows_layout.addWidget(section)
        self._rows_layout.addStretch(1)

    def _on_category_expand_toggled(
        self, category: BlockerCategory, frame: QFrame, checked: bool
    ) -> None:
        frame.setVisible(checked)
        if checked:
            self._expanded_categories.add(category)
        else:
            self._expanded_categories.discard(category)

    def _on_open_tab_clicked(self, target_tab: WorkflowTab) -> None:
        if not self._target_is_activatable(target_tab):
            return
        if self._activate_workflow_tab is not None:
            self._activate_workflow_tab(target_tab)

    def _on_iterate_clicked(self, category: BlockerCategory) -> None:
        grouped = self._report.by_category()
        entries = grouped.get(category, ())
        if not entries:
            return
        index = self._iterate_indices.get(category, 0)
        entry = entries[index % len(entries)]
        self._iterate_indices[category] = (index + 1) % len(entries)
        self._activate_row(entry)

    def _on_entry_activated(self, entry: BlockerEntry) -> None:
        self._activate_row(entry)

    def _activate_row(self, entry: BlockerEntry) -> None:
        if not self._target_is_activatable(entry.target_tab):
            return
        if self._activate_blocker_entry is not None:
            self._activate_blocker_entry(entry)
            return
        if self._activate_workflow_tab is not None:
            self._activate_workflow_tab(entry.target_tab)

    def _target_is_activatable(self, tab: WorkflowTab) -> bool:
        if self._activate_workflow_tab is None and self._activate_blocker_entry is None:
            return True
        if self._can_activate_workflow_tab is None:
            return True
        return self._can_activate_workflow_tab(tab)
