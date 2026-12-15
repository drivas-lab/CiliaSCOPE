"""Parent-link review widget atoms."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_input_widgets import (
    DockComboBox,
    DockDoubleSpinBox,
)
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    center_spinbox,
    make_subsection_caption,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    style_control_group,
)
from ciliascope_napari.shared.review.review_queue_view import (
    ReviewItem,
    ReviewQueueView,
    build_review_filter_row,
    build_review_sort_row,
)
from ciliascope_napari.surfaces.annotate.link.review_state import (
    LinkCurrentSelectionRow,
    LinkReviewRow,
    LinkReviewStatusLabels,
    present_link_review_queue_items,
    sort_link_review_rows,
)

# What the canvas badge prefixes mean; each badge ends in the object's mask
# number. It is the Display group's tooltip.
CANVAS_BADGE_LEGEND = (
    "Canvas labels: C cilium, N nucleus, OC orphan cilium "
    "(or a suggested orphan), UN nucleus with no cilium."
)

# The names the Display choice shows for each place a link line can start.
LINK_START_NAMES = {
    "centroid": "Centre of the cilium",
    "nearest_pixel_to_nucleus": "Cilium end nearest the nucleus",
    "basal_body_channel": "Placed basal body",
    "parent_link_base": "Reviewed cilium base",
}


def _count_label(text: str, parent: QWidget) -> QLabel:
    """A review count in the body size of the queue heading it summarises."""

    label = QLabel(text, parent)
    label.setWordWrap(True)
    allow_narrow_width(label)
    return label


class LinkReviewStatusGroup(QWidget):
    """Parent-link review summary labels."""

    def __init__(
        self,
        *,
        muted_color: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        # The two short counts, Done and Suggested, share the first row in two
        # stretched columns; a single row of all four starves each to nothing
        # at the dock floor. Open and Selected each take a full row below:
        # the open breakdown ("1 not decided, 1 parent missing") and the
        # selected link ("C7 -> N12") are the long ones, and in half the strip
        # they wrapped into a narrow column of three lines. The captions wrap,
        # so a breakdown longer than the strip reflows over the full width.
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)

        self.reviewed_status_label = _count_label("Done: 0", self)
        self.needs_review_status_label = _count_label("Open: 0", self)
        self.suggested_status_label = _count_label("Suggested: 0", self)
        cells = (
            (self.reviewed_status_label, 0, 0, 1),
            (self.suggested_status_label, 0, 1, 1),
            (self.needs_review_status_label, 1, 0, 2),
        )
        for label, grid_row, grid_column, column_span in cells:
            grid.addWidget(label, grid_row, grid_column, 1, column_span)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        # The footer reports what the last action did or why it was refused,
        # and a mask-size or nucleus-object problem that stops links being
        # suggested; it is blank otherwise.
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        if muted_color is not None:
            self.set_status_label_muted_color(muted_color)
        allow_narrow_width(self.status_label)

    def set_status_label_muted_color(self, muted_color: str) -> None:
        self.status_label.setStyleSheet(f"color: {muted_color};")

    def populate_review_status_labels(
        self,
        labels: LinkReviewStatusLabels | None = None,
        *,
        reviewed_text: str | None = None,
        needs_review_text: str | None = None,
        suggested_text: str | None = None,
    ) -> None:
        if labels is None:
            if (
                reviewed_text is None
                or needs_review_text is None
                or suggested_text is None
            ):
                msg = (
                    "populate_review_status_labels requires either "
                    "LinkReviewStatusLabels or all three label texts"
                )
                raise TypeError(msg)
            labels = LinkReviewStatusLabels(
                reviewed_text=reviewed_text,
                needs_review_text=needs_review_text,
                suggested_text=suggested_text,
            )
        self.reviewed_status_label.setText(labels.reviewed_text)
        self.needs_review_status_label.setText(labels.needs_review_text)
        self.suggested_status_label.setText(labels.suggested_text)


class LinkReviewQueueGroup(QWidget):
    """Parent-link review queue controls and list widget."""

    def __init__(
        self,
        *,
        active_filter: str,
        on_filter_clicked: Callable[[QPushButton], None],
        on_sort_changed: Callable[[int], None],
        on_table_cell_clicked: Callable[[int, int], None],
        on_table_selection_changed: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.review_queue_header_label = QLabel("Review queue", self)
        allow_narrow_width(self.review_queue_header_label)
        layout.addWidget(self.review_queue_header_label)

        filter_row, self.review_filter_group, self.review_filter_buttons = (
            build_review_filter_row(
                self,
                (
                    (
                        "unreviewed",
                        "Open",
                        "Show cilia that still need a parent decision.",
                    ),
                    ("suggested", "Suggested", "Show suggested parent links."),
                    ("all", "All", "Show all cilia."),
                ),
                active_filter=active_filter,
            )
        )
        self.review_filter_group.buttonClicked.connect(on_filter_clicked)
        sort_row, self.review_sort_combo = build_review_sort_row(
            self, tooltip="Order of the cilia in the review queue."
        )
        self.review_sort_combo.currentIndexChanged.connect(on_sort_changed)

        self.review_table = ReviewQueueView(
            headers=("Item", "State", "Parent"),
            empty_text="No open cilia",
            tooltip="Click a row to center the cilium and start parent review.",
            allow_multi_select=True,
            parent=self,
        )
        self.review_table.cellClicked.connect(on_table_cell_clicked)
        self.review_table.itemSelectionChanged.connect(on_table_selection_changed)

        layout.addLayout(filter_row)
        layout.addLayout(sort_row)
        layout.addWidget(self.review_table)

    def current_sort_id(self) -> str:
        return str(self.review_sort_combo.currentData())

    def set_empty_text_for_filter(self, filter_id: str) -> None:
        empty_text = {
            "unreviewed": "No open cilia",
            "suggested": "No suggested links",
            "all": "No cilia",
        }.get(str(filter_id), "No cilia")
        self.review_table.set_empty_text(empty_text)

    def populate_review_rows(self, rows: Iterable[LinkReviewRow]) -> None:
        review_rows = sort_link_review_rows(
            list(rows),
            sort_id=self.current_sort_id(),
        )
        self.review_table.set_items(
            [
                ReviewItem(
                    item_id=item.item_id,
                    title=item.title,
                    state=item.state,
                    secondary=item.secondary,
                    values=item.values,
                )
                for item in present_link_review_queue_items(review_rows)
            ]
        )

    def selected_cilium_id(self) -> int | None:
        selected_ids = self.selected_cilium_ids()
        if selected_ids:
            return selected_ids[0]
        return None

    def selected_cilium_ids(self) -> list[int]:
        rows = self.review_table.selectionModel().selectedRows()
        if not rows:
            return []
        selected_ids: list[int] = []
        for row in rows:
            item = self.review_table.item(row.row(), 0)
            if item is None:
                continue
            try:
                selected_ids.append(int(item.data(Qt.ItemDataRole.UserRole)))
            except (TypeError, ValueError):
                continue
        return selected_ids


class LinkReviewQueueAdapter:
    """Table mechanics for the parent-link review queue."""

    def __init__(self, group: LinkReviewQueueGroup) -> None:
        self._group = group
        self._refreshing = False

    def refresh_rows(self, *, review_filter: str, rows) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            self._group.set_empty_text_for_filter(review_filter)
            self._group.populate_review_rows(rows)
        finally:
            self._refreshing = False

    def cilium_id_for_row(self, row: int) -> int | None:
        item = self._group.review_table.item(row, 0)
        if item is None:
            return None
        try:
            return int(item.data(Qt.ItemDataRole.UserRole))
        except (TypeError, ValueError):
            return None

    def activate_clicked_row(
        self,
        row: int,
        *,
        live_cilium_ids: Iterable[int],
        activate_cilium: Callable[[int], None],
    ) -> None:
        cilium_id = self.cilium_id_for_row(row)
        if cilium_id is None:
            return
        if cilium_id not in {int(value) for value in live_cilium_ids}:
            return
        activate_cilium(cilium_id)

    def selected_cilium_id(self) -> int | None:
        return self._group.selected_cilium_id()

    def selected_cilium_ids(self) -> list[int]:
        return self._group.selected_cilium_ids()


class LinkManualReviewGroup(QWidget):
    """Parent-link manual review selection summary and actions."""

    def __init__(
        self,
        *,
        on_select_next: Callable[[], None],
        on_mark_orphan: Callable[[], None],
        on_clear_selected_link: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)

        self.current_link_selection_row = QWidget(self)
        selection_layout = QVBoxLayout(self.current_link_selection_row)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(2)
        allow_narrow_width(self.current_link_selection_row)
        # One structured label carries the cilium handle, review state, and
        # parent together ("C{n} - {state} - Parent {p}"), rather than a
        # separate widget per field.
        self.current_link_selection_label = QLabel(
            "",
            self.current_link_selection_row,
        )
        self.current_link_selection_label.setWordWrap(True)
        allow_narrow_width(self.current_link_selection_label)
        selection_layout.addWidget(self.current_link_selection_label)
        self.current_link_selection_row.setVisible(False)
        column.addWidget(self.current_link_selection_row)

        self.show_next_unlinked_button = set_button_role(
            QPushButton("Select next (N)", self),
            "primary",
        )
        self.show_next_unlinked_button.clicked.connect(on_select_next)
        self.mark_orphan_button = set_button_role(
            QPushButton("Mark orphan", self),
            "secondary",
        )
        self.mark_orphan_button.clicked.connect(on_mark_orphan)
        self.clear_selected_link_button = set_button_role(
            QPushButton("Clear selected link", self),
            "destructive",
        )
        self.clear_selected_link_button.clicked.connect(on_clear_selected_link)
        for button in (
            self.show_next_unlinked_button,
            self.mark_orphan_button,
            self.clear_selected_link_button,
        ):
            allow_narrow_width(button)
            column.addWidget(button)

    def populate_current_selection_row(self, row: LinkCurrentSelectionRow) -> None:
        self.current_link_selection_label.setText(row.selection_text)
        self.current_link_selection_row.setVisible(row.visible)

    def set_current_selection_label_style(
        self,
        *,
        foreground_color: str,
        font_weight: int,
        font_size_px: int,
    ) -> None:
        self.current_link_selection_label.setStyleSheet(
            f"QLabel {{ color: {foreground_color};"
            f" font-weight: {font_weight};"
            f" font-size: {font_size_px}px; }}"
        )


class LinkResetGroup(QWidget):
    """Parent-link reset action."""

    def __init__(
        self,
        *,
        on_clear_all_links: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)

        self.clear_button = set_button_role(
            QPushButton("Clear all links", self),
            "destructive",
        )
        self.clear_button.clicked.connect(on_clear_all_links)
        allow_narrow_width(self.clear_button)
        column.addWidget(self.clear_button)


class LinkSuggestionControlsGroup(QGroupBox):
    """Parent-link suggestion actions and distance-limit controls."""

    def __init__(
        self,
        *,
        max_distance_um: float,
        on_suggest_clicked: Callable[[], None],
        on_discard_suggestions: Callable[[], None],
        on_accept_remaining_clicked: Callable[[], None],
        on_mark_remaining_orphans_clicked: Callable[[], None],
        on_distance_filter_toggled: Callable[[bool], None],
        on_max_distance_changed: Callable[[float], None],
        on_open_find_objects: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Batch actions", parent)
        style_control_group(self)
        column = QVBoxLayout(self)
        column.setSpacing(2)

        # With no nucleus mask no link can be suggested or accepted, so the
        # one line naming what is missing sits above the button that opens
        # Find objects, where nuclei are found.
        self.missing_nucleus_notice = make_subsection_caption(
            "No nucleus mask.",
            parent=self,
        )
        self.missing_nucleus_notice.setWordWrap(True)
        self.missing_nucleus_notice.setVisible(False)
        allow_narrow_width(self.missing_nucleus_notice)
        column.addWidget(self.missing_nucleus_notice)
        self.open_find_objects_button = set_button_role(
            QPushButton("Open Find objects", self),
            "secondary",
        )
        if on_open_find_objects is not None:
            self.open_find_objects_button.clicked.connect(on_open_find_objects)
        self.open_find_objects_button.setVisible(False)
        allow_narrow_width(self.open_find_objects_button)
        column.addWidget(self.open_find_objects_button)

        # The attribute name stays ``assign_by_proximity_button`` so the
        # section's wiring and refresh policy keep referring to one
        # control; its visible label and handler are the explicit
        # re-prediction action.
        self.assign_by_proximity_button = set_button_role(
            QPushButton("Find links again", self),
            "secondary",
        )
        self.assign_by_proximity_button.clicked.connect(on_suggest_clicked)
        self.discard_suggestions_button = set_button_role(
            QPushButton("Discard suggestions", self),
            "secondary",
        )
        self.discard_suggestions_button.clicked.connect(on_discard_suggestions)
        self.accept_remaining_button = set_button_role(
            QPushButton("Accept suggested", self),
            "secondary",
        )
        self.accept_remaining_button.clicked.connect(on_accept_remaining_clicked)
        self.mark_remaining_as_orphans_button = set_button_role(
            QPushButton("Mark remaining orphan", self),
            "secondary",
        )
        self.mark_remaining_as_orphans_button.clicked.connect(
            on_mark_remaining_orphans_clicked
        )
        for button in (
            self.assign_by_proximity_button,
            self.discard_suggestions_button,
            self.accept_remaining_button,
            self.mark_remaining_as_orphans_button,
        ):
            allow_narrow_width(button)
            policy = button.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Expanding)
            button.setSizePolicy(policy)
            column.addWidget(button)

        self.proximity_filter_checkbox = QCheckBox("Use distance limit", self)
        self.proximity_filter_checkbox.setChecked(True)
        self.proximity_filter_checkbox.toggled.connect(on_distance_filter_toggled)
        self.proximity_max_distance_label = QLabel("Max cilium–nucleus distance", self)
        self.proximity_max_distance_label.setWordWrap(True)
        self.proximity_max_distance_um_spin = DockDoubleSpinBox(self)
        center_spinbox(self.proximity_max_distance_um_spin)
        self.proximity_max_distance_um_spin.setRange(0.1, 100.0)
        self.proximity_max_distance_um_spin.setDecimals(1)
        self.proximity_max_distance_um_spin.setSingleStep(1.0)
        self.proximity_max_distance_um_spin.setSuffix(" µm")
        self.proximity_max_distance_um_spin.setValue(max_distance_um)
        self.proximity_max_distance_um_spin.setKeyboardTracking(False)
        self.proximity_max_distance_um_spin.valueChanged.connect(
            on_max_distance_changed
        )
        for widget in (
            self.proximity_filter_checkbox,
            self.proximity_max_distance_label,
            self.proximity_max_distance_um_spin,
        ):
            allow_narrow_width(widget)
            column.addWidget(widget)

    def set_nucleus_suggestion_controls_visible(
        self, visible: bool, *, show_missing_nucleus: bool | None = None
    ) -> None:
        """Show the suggestion controls, or the missing-nucleus line and its button.

        ``show_missing_nucleus`` defaults to the opposite of ``visible``. It is
        ``False`` when a nucleus mask is open but cannot be used, which the
        footer reports instead.
        """

        missing = (not visible) if show_missing_nucleus is None else show_missing_nucleus
        self.missing_nucleus_notice.setVisible(missing)
        self.open_find_objects_button.setVisible(missing)
        for widget in (
            self.assign_by_proximity_button,
            self.discard_suggestions_button,
            self.accept_remaining_button,
            self.proximity_filter_checkbox,
            self.proximity_max_distance_label,
            self.proximity_max_distance_um_spin,
        ):
            widget.setVisible(visible)


class LinkDisplayGroup(QGroupBox):
    """Parent-link display controls."""

    def __init__(
        self,
        *,
        estimator_ids: tuple[str, ...],
        on_estimator_changed: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Display", parent)
        style_control_group(self)
        self.setToolTip(CANVAS_BADGE_LEGEND)
        column = QVBoxLayout(self)
        column.setSpacing(2)

        self.estimator_combo = DockComboBox(self)
        for estimator_id in estimator_ids:
            self.estimator_combo.addItem(
                LINK_START_NAMES.get(estimator_id, estimator_id), estimator_id
            )
        self.estimator_combo.currentIndexChanged.connect(
            lambda index: on_estimator_changed(self.estimator_combo.itemData(index) or "")
        )
        allow_narrow_width(self.estimator_combo)

        self.estimator_label = QLabel("Link line starts at", self)
        self.estimator_label.setWordWrap(True)
        allow_narrow_width(self.estimator_label)

        column.addWidget(self.estimator_label)
        column.addWidget(self.estimator_combo)
