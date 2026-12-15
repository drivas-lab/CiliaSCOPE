"""Basal-tab widget atoms."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (
    QFormLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from ciliascope_napari.shared.chrome.dock_input_widgets import (
    DockDoubleSpinBox,
    DockSpinBox,
    show_minimum_as_placeholder,
)
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    center_spinbox,
)

from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    style_foldout_header,
)
from ciliascope_napari.shared.chrome.wrapping_controls import WrappingPushButton
from ciliascope_napari.shared.review.review_queue_view import (
    ReviewItem,
    ReviewQueueView,
    build_review_filter_row,
    build_review_sort_row,
)
from ciliascope_napari.surfaces.annotate.basal import presentation_state as basal_body_state


class RecipeOptionsGroup(QWidget):
    """Small inline collapsible container for Basal-tab secondary detail."""

    def __init__(
        self,
        title: str,
        *,
        tooltip: str,
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.header_button = QToolButton(self)
        self.header_button.setText(title)
        self.header_button.setCheckable(True)
        self.header_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        # The arrow is drawn at the size of the section disclosure markers
        # (the ▼ / ▶ in the section titles), not Qt's smaller default.
        self.header_button.setIconSize(QSize(12, 12))
        self.header_button.setToolTip(tooltip)
        style_foldout_header(self.header_button)
        self.header_button.toggled.connect(self.set_expanded)
        self.content_widget = QWidget(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header_button)
        layout.addWidget(self.content_widget)
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return not self.content_widget.isHidden()

    def set_expanded(self, expanded: bool) -> None:
        if self.header_button.isChecked() != expanded:
            self.header_button.setChecked(expanded)
        self.header_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content_widget.setVisible(expanded)


class BasalReviewStatusGroup(QWidget):
    """Basal-body review summary and compatibility status labels."""

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Body size, as the open-queue summary below it: the two counts are
        # read together.
        self.review_summary_label = QLabel("Done: 0", self)
        self.review_summary_label.setWordWrap(True)
        allow_narrow_width(self.review_summary_label)
        layout.addWidget(self.review_summary_label)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        allow_narrow_width(self.status_label)
        layout.addWidget(self.status_label)

    def set_review_summary(
        self,
        text: str,
        *,
        visible: bool,
        label: QLabel | None = None,
    ) -> None:
        target = self.review_summary_label if label is None else label
        target.setText(text)
        target.setVisible(visible)


class BasalReviewQueueGroup(QWidget):
    """Basal-body review queue controls and list widget."""

    def __init__(
        self,
        *,
        active_filter: str,
        on_filter_clicked: Callable[[QPushButton], None],
        on_sort_changed: Callable[[int], None],
        on_table_cell_clicked: Callable[[int, int], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.review_queue_summary_label = QLabel("Open: 0", self)
        self.review_queue_summary_label.setWordWrap(True)
        self.review_queue_summary_label.setToolTip(
            "Basal-body decisions left for this field of view."
        )
        allow_narrow_width(self.review_queue_summary_label)
        layout.addWidget(self.review_queue_summary_label)

        self.review_list_group = RecipeOptionsGroup(
            "Cilium list",
            tooltip="Show or hide the per-cilium jump list.",
            expanded=True,
            parent=self,
        )
        review_list_layout = QVBoxLayout(self.review_list_group.content_widget)
        review_list_layout.setContentsMargins(0, 0, 0, 0)
        review_list_layout.setSpacing(4)

        filter_row, self.review_filter_group, self.review_filter_buttons = (
            build_review_filter_row(
                self,
                (
                    (
                        "unreviewed",
                        "Open",
                        "Show cilia without final basal-body decisions.",
                    ),
                    (
                        "predicted",
                        "Suggested",
                        "Show cilia with suggested basal-body points.",
                    ),
                    ("all", "All", "Show every cilium in the basal-body queue."),
                ),
                active_filter=active_filter,
            )
        )
        self.review_filter_group.buttonClicked.connect(on_filter_clicked)
        sort_row, self.review_sort_combo = build_review_sort_row(
            self, tooltip="Order of the cilia in the basal-body queue."
        )
        self.review_sort_combo.currentIndexChanged.connect(on_sort_changed)

        self.review_table = ReviewQueueView(
            headers=("Item", "State", "Note"),
            empty_text="No open cilia",
            tooltip=(
                "Click a row to center the cilium and make it active for "
                "basal-body review."
            ),
            parent=self,
        )
        self.review_table.cellClicked.connect(on_table_cell_clicked)

        review_list_layout.addLayout(filter_row)
        review_list_layout.addLayout(sort_row)
        review_list_layout.addWidget(self.review_table)
        layout.addWidget(self.review_list_group)

    def set_open_queue_summary(
        self,
        text: str,
        *,
        visible: bool,
        label: QLabel | None = None,
    ) -> None:
        target = self.review_queue_summary_label if label is None else label
        target.setText(text)
        target.setVisible(visible)

    def set_empty_text_for_filter(self, filter_id: str) -> None:
        empty_text = {
            "unreviewed": "No open cilia",
            "predicted": "No suggested points",
            "all": "No cilia",
        }.get(str(filter_id), "No cilia")
        self.review_table.set_empty_text(empty_text)

    def populate_review_rows(
        self, rows: Iterable[basal_body_state.BasalReviewRow]
    ) -> None:
        review_rows = basal_body_state.sort_basal_review_rows(
            list(rows),
            sort_id=str(self.review_sort_combo.currentData()),
        )
        items = []
        for row in review_rows:
            note_text = basal_body_state.display_basal_review_note(
                row.review_note
            )
            items.append(
                ReviewItem(
                    item_id=row.cilium_id,
                    title=f"Cilium {row.cilium_id}",
                    # A point a cilium model predicted is named as the
                    # model's, not as a centrosome-channel suggestion.
                    state=(
                        "Model point"
                        if row.review_note == "model prediction"
                        else basal_body_state.display_basal_review_state(row.basal_state)
                    ),
                    secondary=note_text,
                    values=(note_text,),
                )
            )
        self.review_table.set_items(items)


class BasalReviewQueueAdapter:
    """Table mechanics for the basal-body review queue."""

    def __init__(self, group: BasalReviewQueueGroup) -> None:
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


class BasalSuggestionControlsGroup(QWidget):
    """Basal-body suggestion controls built for existing section placement."""

    def __init__(
        self,
        *,
        on_options_changed: Callable[[], None],
        on_suggest_clicked: Callable[[], None],
        on_discard_suggestions: Callable[[], None],
        on_accept_remaining_clicked: Callable[[], None],
        on_mark_remaining_not_visible_clicked: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)

        # Both parameters start at zero, the spin-box minimum: the
        # pericentrin recipe is uncalibrated, so no value is offered as a
        # default and a run is refused until the annotator enters both.
        # Zero shows as "Not set" in the placeholder style, not as a value.
        self.max_distance_um_spin = DockDoubleSpinBox(self)
        center_spinbox(self.max_distance_um_spin)
        self.max_distance_um_spin.setRange(0.0, 100.0)
        self.max_distance_um_spin.setDecimals(2)
        self.max_distance_um_spin.setSingleStep(0.1)
        self.max_distance_um_spin.setSuffix(" µm")
        self.max_distance_um_spin.setKeyboardTracking(False)
        self.max_distance_um_spin.valueChanged.connect(
            lambda _value: on_options_changed()
        )
        show_minimum_as_placeholder(self.max_distance_um_spin, "Not set")
        allow_narrow_width(self.max_distance_um_spin)

        self.dilation_radius_px_spin = DockSpinBox(self)
        center_spinbox(self.dilation_radius_px_spin)
        self.dilation_radius_px_spin.setRange(0, 50)
        self.dilation_radius_px_spin.setSingleStep(1)
        self.dilation_radius_px_spin.setSuffix(" px")
        self.dilation_radius_px_spin.setKeyboardTracking(False)
        self.dilation_radius_px_spin.valueChanged.connect(
            lambda _value: on_options_changed()
        )
        show_minimum_as_placeholder(self.dilation_radius_px_spin, "Not set")
        allow_narrow_width(self.dilation_radius_px_spin)

        self.recipe_options_group = RecipeOptionsGroup(
            "Suggestion options",
            tooltip="",
            expanded=True,
            parent=self,
        )
        recipe_form = QFormLayout(self.recipe_options_group.content_widget)
        self.options_form = recipe_form
        recipe_form.setContentsMargins(0, 0, 0, 0)
        recipe_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        recipe_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        recipe_form.addRow("Pericentrin search distance", self.max_distance_um_spin)
        recipe_form.addRow("Search widening", self.dilation_radius_px_spin)

        # Runs the suggestion recipe again over every cilium; placed points
        # and not-visible decisions are kept, as the tooltip says.
        self.suggest_basal_body_button = set_button_role(
            QPushButton("Suggest points", self), "secondary"
        )
        self.suggest_basal_body_button.clicked.connect(on_suggest_clicked)
        allow_narrow_width(self.suggest_basal_body_button)

        self.discard_suggestions_button = set_button_role(
            QPushButton("Discard suggestions", self), "secondary"
        )
        self.discard_suggestions_button.setToolTip(
            "Remove every suggested basal-body point, keeping placed points "
            "and not-visible decisions."
        )
        self.discard_suggestions_button.clicked.connect(on_discard_suggestions)
        allow_narrow_width(self.discard_suggestions_button)

        self.accept_remaining_button = set_button_role(
            QPushButton("Accept suggested", self), "secondary"
        )
        self.accept_remaining_button.setToolTip(
            "Accept all remaining suggested basal-body points."
        )
        self.accept_remaining_button.clicked.connect(on_accept_remaining_clicked)
        allow_narrow_width(self.accept_remaining_button)

        self.mark_all_unassigned_button = set_button_role(
            WrappingPushButton("Mark remaining not visible", self), "secondary"
        )
        self.mark_all_unassigned_button.setToolTip(
            "Mark every cilium with no basal-body decision as not visible."
        )
        self.mark_all_unassigned_button.clicked.connect(
            on_mark_remaining_not_visible_clicked
        )
        allow_narrow_width(self.mark_all_unassigned_button)

        self.suggestion_actions_widget = QWidget(self)
        suggestion_actions = QVBoxLayout(self.suggestion_actions_widget)
        suggestion_actions.setContentsMargins(0, 0, 0, 0)
        suggestion_actions.setSpacing(4)
        for button in (
            self.suggest_basal_body_button,
            self.discard_suggestions_button,
            self.accept_remaining_button,
            self.mark_all_unassigned_button,
        ):
            policy = button.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Expanding)
            button.setSizePolicy(policy)
            suggestion_actions.addWidget(button)
        allow_narrow_width(self.suggestion_actions_widget)


class BasalReviewActionsGroup(QWidget):
    """Basal-body selected-cilium status and review action controls."""

    def __init__(
        self,
        *,
        on_place_clicked: Callable[[], None],
        on_clear_all_clicked: Callable[[], None],
        on_mark_absent_clicked: Callable[[], None],
        on_accept_suggestion_clicked: Callable[[], None],
        on_clear_selected_clicked: Callable[[], None],
        on_next_unreviewed_clicked: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)

        self.enable_button = set_button_role(QPushButton("Place point", self), "primary")
        self.enable_button.clicked.connect(on_place_clicked)
        self.place_button = self.enable_button

        self.clear_all_button = set_button_role(
            QPushButton("Clear records", self), "destructive"
        )
        self.clear_all_button.setToolTip("Clear all basal-body records.")
        self.clear_all_button.clicked.connect(on_clear_all_clicked)

        for button in (self.enable_button, self.clear_all_button):
            allow_narrow_width(button)

        self.selected_cilium_label = QLabel("Selected cilium: none", self)
        self.selected_cilium_label.setWordWrap(True)
        allow_narrow_width(self.selected_cilium_label)
        self.selected_cilium_label.setVisible(False)

        self.selected_cilium_status_row = QWidget(self)
        status_row_layout = QVBoxLayout(self.selected_cilium_status_row)
        status_row_layout.setContentsMargins(0, 0, 0, 0)
        status_row_layout.setSpacing(2)
        allow_narrow_width(self.selected_cilium_status_row)

        self.selected_cilium_status_label = QLabel("", self.selected_cilium_status_row)
        self.selected_cilium_status_label.setWordWrap(True)
        allow_narrow_width(self.selected_cilium_status_label)
        status_row_layout.addWidget(self.selected_cilium_status_label)

        self.base_tip_preview_label = QLabel("Base/tip: none", self)
        self.base_tip_preview_label.setWordWrap(True)
        allow_narrow_width(self.base_tip_preview_label)

        self.action_bar_widget = QWidget(self)
        action_bar = QVBoxLayout(self.action_bar_widget)
        action_bar.setContentsMargins(0, 0, 0, 0)
        action_bar.setSpacing(4)

        # "Select next" is the first per-item review action and the one a
        # reviewer reaches for with nothing yet selected, so it stays
        # outside the selection-gated action bar and remains visible to
        # advance the queue. This mirrors Parent links, where "Select
        # next" is always available.
        self.show_next_unreviewed_button = set_button_role(
            QPushButton("Select next (N)", self), "secondary"
        )
        self.show_next_unreviewed_button.clicked.connect(on_next_unreviewed_clicked)
        allow_narrow_width(self.show_next_unreviewed_button)
        self.not_visible_button = set_button_role(
            QPushButton("Mark not visible", self), "secondary"
        )
        self.not_visible_button.clicked.connect(on_mark_absent_clicked)
        self.accept_suggestion_button = set_button_role(
            QPushButton("Accept suggested point", self), "primary"
        )
        self.accept_suggestion_button.clicked.connect(on_accept_suggestion_clicked)
        self.clear_selected_button = set_button_role(
            QPushButton("Clear selected", self), "destructive"
        )
        self.clear_selected_button.clicked.connect(on_clear_selected_clicked)
        for button in (
            self.enable_button,
            self.accept_suggestion_button,
            self.not_visible_button,
            self.clear_selected_button,
        ):
            allow_narrow_width(button)
            action_bar.addWidget(button)

    def populate_selected_status_labels(
        self,
        status_line: basal_body_state.BasalStatusLine,
    ) -> None:
        context_text = basal_body_state.selected_cilium_context_text(status_line)
        self.selected_cilium_status_label.setText(context_text)
        self.selected_cilium_status_label.setVisible(bool(context_text))
