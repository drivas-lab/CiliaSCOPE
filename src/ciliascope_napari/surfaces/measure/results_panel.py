"""Render a MeasurementResult as an in-dock table plus a field-summary block.

Display only: it renders the model the headless loader produced and marshals
selection. No CSV parsing or column policy lives here; that is owned by
``ciliascope.measurement.results_view``.
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QRect, Qt, Signal
from qtpy.QtGui import QFontMetrics
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.analysis_endpoints import ANALYSIS_ENDPOINT_VALUE_LABELS
from ciliascope.contracts.measurement_profile import cilium_row_is_counted
from ciliascope.contracts.measurement_status import MeasurementPropertySummary
from ciliascope.name_lists import some_names
from ciliascope.measurement.results_view import (
    CENTERLINE_LENGTH_COLUMN,
    FOLDER_CILIATION_HEADER,
    TIP_TO_TIP_LENGTH_COLUMN,
    MeasurementResult,
    MeasurementResultsUnavailable,
    base_source_tag,
    ciliation_edge_rule,
    cilium_length_column,
    eligible_cilium_lengths,
    folder_ciliation,
    load_measurement_result,
    left_out_of_statistics,
    mean_length,
    pooled_count,
    resolve_cell,
    status_column_for_value,
    status_columns_in,
    unresolved_cilium_count,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.copy.parent_words import (
    NOT_DECIDED,
    parent_cell_text,
    parent_tally,
    parent_tally_text,
)

# Field-level ratios the summary block already states as numbers.
_RATIOS_STATED_ABOVE = frozenset({"percent_ciliated", "cilia_per_100_nuclei"})

_PROPERTY_LABELS = {
    "area_um2": "Area",
    "axis_major_length_um": "Major axis",
    "axis_minor_length_um": "Minor axis",
    "background_subtracted_intensity": "Background-subtracted intensity",
    "curvature": "Curvature",
    "distribution_shape": "Distribution shape",
    "eccentricity": "Eccentricity",
    "form_factor": "Form factor",
    "intensity_profile": "Intensity profile",
    "intensity_within_mask": "Mask intensity",
    "length": "Length",
    "nucleus_count": "Nucleus count",
    "orientation": "Orientation",
    "perimeter_um": "Perimeter",
    "tangent": "Tangent",
    "tip_base": "Base/tip",
    "width": "Width",
}

# The measurement CSV strings are shown verbatim: the writer already fixes
# their precision, and reformatting a measured number here would silently
# reprecision it. Sorting stays numeric through the role below without
# touching the displayed text.
_VALUE_SORT_ROLE = Qt.UserRole + 1
# The row's cilium label id, stashed on the first column's item so it survives
# a re-sort and can be read back on selection for the row->canvas anchor.
_LABEL_ID_ROLE = Qt.UserRole + 2


# The CSV keeps its raw machine-readable column names; the on-screen table
# translates them so a biologist reads "Length (µm)", not "length_um". Each
# header's tooltip names the CSV column so the table and the exported file
# stay matchable.
_COLUMN_HEADER_OVERRIDES = {
    # A cilium's two lengths under the names every other surface gives them:
    # the tip-to-tip length is the cilium's length, and the arclength of the
    # traced centre line alone is the centerline length.
    TIP_TO_TIP_LENGTH_COLUMN: "Cilium length (µm)",
    CENTERLINE_LENGTH_COLUMN: "Centerline length (µm)",
    "cilium_id": "Cilium",
    "cilium_label_id": "Mask label",
    "nucleus_id": "Nucleus",
    "sample_id": "Image",
    "is_orphan": "Parent",
    "base_designation_source": "Base from",
}

# The column naming each row's image; its cells show the image's short name
# from the image list, with the full id on hover.
_IMAGE_COLUMN = "sample_id"
# The column naming what decided which end of a cilium is its base; its cells
# show a short tag rather than the CSV's token.
_BASE_SOURCE_COLUMN = "base_designation_source"

# The column the table shows under "Parent". Its cell is built from the
# row's parent nucleus, assignment source and orphan flag together, since
# the flag alone reads the same for a reviewed link, a machine suggestion
# and a withdrawn parent.
_PARENT_COLUMN = "is_orphan"
# Columns the parent cell reads; a table without them has no parent states.
_PARENT_STATE_COLUMNS = ("parent_assignment_source", "is_orphan")
# A true/false column as the table shows it to a person; the CSV keeps the
# values as written.
_TRUTH_WORDS = {"True": "yes", "False": "no", "true": "yes", "false": "no"}

_COLUMN_UNIT_SUFFIXES = (
    ("_um2", " (µm²)"),
    ("_per_um", " (1/µm)"),
    ("_um", " (µm)"),
    ("_deg", " (°)"),
)


def _column_header(column: str) -> str:
    override = _COLUMN_HEADER_OVERRIDES.get(column)
    if override is not None:
        return override
    text, unit = column, ""
    for suffix, unit_text in _COLUMN_UNIT_SUFFIXES:
        if text.endswith(suffix):
            text, unit = text[: -len(suffix)], unit_text
            break
    text = text.replace("_", " ")
    return text[:1].upper() + text[1:] + unit


# The folder table's last column is the mean of the length the summary reads:
# the cilium's length, tip to tip, or the centerline length for a table whose
# estimator measured no tip-to-tip length. Each has its own heading, so a
# mean of centerline lengths is never read as a mean cilium length. The drawn
# heading breaks "centerline" in two so the column stays as narrow as the
# numbers under it and the image column keeps its share of a narrow dock.
_FOLDER_LENGTH_HEADERS = {
    TIP_TO_TIP_LENGTH_COLUMN: ("Mean cilium length (µm)", "Mean\nlength\n(µm)"),
    CENTERLINE_LENGTH_COLUMN: (
        "Mean centerline length (µm)",
        "Mean\ncenter\nline\n(µm)",
    ),
}


def folder_table_columns(length_column: str = TIP_TO_TIP_LENGTH_COLUMN) -> tuple[str, ...]:
    """The folder table's column names, as its header tooltips give them."""

    return (
        "Image",
        "Nuclei (edge included)",
        "Cilia",
        FOLDER_CILIATION_HEADER,
        _FOLDER_LENGTH_HEADERS[length_column][0],
    )


def _folder_table_display_headers(length_column: str) -> tuple[str, ...]:
    """The folder table's headers as drawn.

    Headers broken over lines keep each numeric column as narrow as its
    widest word; a narrow dock then leaves the image column its share
    instead of clipping "Ciliated" on both sides.
    """

    return (
        "Image",
        "Nuclei",
        "Cilia",
        "Ciliated\n%",
        _FOLDER_LENGTH_HEADERS[length_column][1],
    )


_POOLED_ROW_LABEL = "Pooled"
# The folder table shows this many rows and scrolls past them, so a folder of
# hundreds of images leaves the per-cilium table and its controls in reach.
_FOLDER_TABLE_VISIBLE_ROWS = 8
# The dock stylesheet pads the measurement tables' cells and header
# sections by one pixel on each side, and the item delegate insets its
# text three more.
_CELL_PADDING_PX = 8

_PER_CILIUM_FILENAME = "per_cilium.csv"


# The folder table counts the nuclei the profile counts, leaving out those on
# excluded image edges, so the count and the % ciliated beside it share one
# denominator.
_FOLDER_NUCLEUS_COLUMN = "total_nuclei"

# What one observation of a property is, by the table that holds it, as
# (singular, plural): the per-property lines count these.
_OBSERVATION_NOUNS: dict[str, tuple[str, str]] = {
    "per_cilium": ("cilium", "cilia"),
    "per_nucleus": ("nucleus", "nuclei"),
    "per_field_summary": ("image", "images"),
}


def _percent_text(fraction: float | None) -> str:
    return "" if fraction is None else f"{100.0 * fraction:.1f}"


def _length_text(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _count_text(rows, column: str) -> str:
    total = pooled_count(rows, column)
    return "" if total is None else str(total)


def _counted_cilia_column(rows) -> str:
    """The per-field column holding the cilia the statistics count.

    ``cilia_included``: a cilium on an excluded image edge, or under the
    profile's minimum cilium length, is left out of it, as it is left out of
    every per-cilium statistic and of cilia per 100 nuclei. A summary written
    before that column existed left no cilium out, so its ``total_cilia`` is
    the same count.
    """

    if rows and all("cilia_included" in row for row in rows):
        return "cilia_included"
    return "total_cilia"


class _SortableItem(QTableWidgetItem):
    """A table item whose sort compares a stored numeric key when present.

    ``QTableWidget`` sorts on ``DisplayRole`` text, which is lexical: "10"
    sorts before "9". The numeric value is stashed on ``_VALUE_SORT_ROLE``
    and compared here so a length column orders by magnitude, falling back
    to text for non-numeric cells (status tokens, ids, provenance strings).
    """

    def __lt__(self, other: QTableWidgetItem) -> bool:
        mine = self.data(_VALUE_SORT_ROLE)
        theirs = other.data(_VALUE_SORT_ROLE)
        if isinstance(mine, float) and isinstance(theirs, float):
            return mine < theirs
        return str(mine) < str(theirs)


def _label_id_of(row: dict[str, str]) -> int | None:
    """The cilium mask label id a table row anchors to, if the row carries one."""

    try:
        return int(row.get("cilium_label_id", ""))
    except (TypeError, ValueError):
        return None


def _friendly_property_label(property_id: str) -> str:
    """The name a measured property is counted under in the summary block.

    The count lines carry no values, so a declared reporting label drops its
    unit suffix here: "Centerline mean intensity", not "... (AU)".
    """

    label = _PROPERTY_LABELS.get(property_id)
    if label is not None:
        return label
    declared = ANALYSIS_ENDPOINT_VALUE_LABELS.get(property_id)
    if declared is None:
        return property_id.replace("_", " ").title()
    if declared.unit_symbol:
        return declared.value_label.removesuffix(f" ({declared.unit_symbol})")
    return declared.value_label


# How the ciliation line names the nuclei at the image edge its denominator
# counts. Both the one-image and the pooled folder rate leave out the nuclei
# on image edges the profile excludes and count every other edge nucleus.
# Both lines name their rule, so two rates over different denominators never
# read as one quantity.
_EDGE_RULE_WORDS = {
    "included": "edge nuclei included",
    "excluded": "edge nuclei excluded",
    "partial": "nuclei at excluded edges left out",
}


def _folder_edge_words(field_summaries) -> str:
    """How the pooled ciliation treats edge nuclei, over every field."""

    if pooled_count(field_summaries, "nuclei_excluded"):
        return _EDGE_RULE_WORDS["partial"]
    return _EDGE_RULE_WORDS["included"]


def _carries_parent_states(result: MeasurementResult) -> bool:
    present = set(result.column_order)
    return bool(result.rows) and any(column in present for column in _PARENT_STATE_COLUMNS)


def _not_decided_line(result: MeasurementResult) -> str | None:
    """Name the cilia whose parent is not decided, as the Parent column counts them.

    Such a cilium leaves the numerator of ``percent_ciliated`` but stays among
    the counted cilia, so a rate read without this count looks like a finding
    when it may be a decision the reader has not made yet. An orphan or a
    withdrawn parent is a decision, not an open one, and is not counted
    here. The count is taken from the table's own rows when they carry the
    parent columns, so the line and the Parent cells cannot disagree; a
    folder summary without per-cilium rows gives the share recorded per
    field, and a summary written before that share was recorded gives no
    line, the same way a missing count gives none.
    """

    if _carries_parent_states(result):
        # A cilium the field does not count (under the minimum cilium length)
        # ciliates no nucleus, so its parent is no open decision of the rate.
        counted_rows = [row for row in result.rows if cilium_row_is_counted(row)]
        not_decided = parent_tally(counted_rows).get("not_decided", 0)
        cilia = len(counted_rows)
    else:
        # The recorded share is over cilia_counted_for_parentage, so the count
        # is too: the same cilia the per-cilium branch above counts.
        not_decided = unresolved_cilium_count(result.field_summaries)
        cilia = pooled_count(result.field_summaries, "cilia_counted_for_parentage")
    if not not_decided:
        return None
    noun = "cilium" if cilia == 1 else "cilia"
    return f"Parent {NOT_DECIDED}: {not_decided} of {cilia} {noun}"


def _friendly_variant_label(variant: str) -> str:
    return variant.replace("_", " ")


class _FolderSummaryTable(QTableWidget):
    """Per-image summary table that re-fits its columns to its width."""

    def __init__(self, fit_columns: Callable[[], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fit_columns = fit_columns

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_columns()


def _widest_word_px(metrics: QFontMetrics, text: str) -> int:
    return max((metrics.horizontalAdvance(word) for word in text.split()), default=0)


def _two_line_width_px(metrics: QFontMetrics, text: str) -> int:
    """The narrowest width that holds ``text`` on at most two lines, broken at a space."""

    words = text.split()
    whole = metrics.horizontalAdvance(text)
    if len(words) < 2:
        return whole
    return min(
        max(
            metrics.horizontalAdvance(" ".join(words[:split])),
            metrics.horizontalAdvance(" ".join(words[split:])),
        )
        for split in range(1, len(words))
    )


class _PerObjectTable(QTableWidget):
    """Per-object table whose columns fit their words and whose rows grow to them.

    Every column but the last is as wide as its values and its header on
    one line; where the dock is too narrow for that, a header is set on two
    lines ("Length" over "(µm)") instead. The last column takes the rest of
    the dock and wraps its cells at spaces, so "nucleus 12 (suggested)"
    under Parent reads on two lines rather than being cut. The last column
    is never narrower than its longest word: when the dock cannot hold that,
    the table scrolls sideways instead of cutting a word. Its header wraps
    at spaces too, on as many lines as the width it is left needs, so
    "Cilium length (µm)" as the last column is never cut at both ends. The
    row heights follow the column widths whenever a column is resized.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWordWrap(True)
        self.setTextElideMode(Qt.ElideNone)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Fixed)
        header.setStretchLastSection(True)
        header.sectionResized.connect(self._fit_rows)
        # Each column's width with its header on one line, and with its
        # header on at most two, as the content last filled in needs them.
        self._one_line_widths: list[int] = []
        self._two_line_widths: list[int] = []
        # The last column's header, and the room a header section keeps for
        # its padding and sort arrow: what decides whether that header wraps.
        self._last_title = ""
        self._header_room = 0

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._apply_column_widths()

    def fit_columns(self) -> None:
        """Size the columns to their words and the last one to what is left."""

        column_count = self.columnCount()
        self._one_line_widths = []
        self._two_line_widths = []
        if column_count == 0:
            return
        header = self.horizontalHeader()
        # Most cells share the table's font; a failed or unmeasured cell is
        # italic. One set of metrics per font keeps a long table quick.
        metrics_of: dict[str, QFontMetrics] = {}

        def metrics_for(item: QTableWidgetItem) -> QFontMetrics:
            font = item.font()
            key = font.toString()
            if key not in metrics_of:
                metrics_of[key] = QFontMetrics(font)
            return metrics_of[key]

        header_metrics = header.fontMetrics()
        # A header section holds its padding and the sort arrow beside its text.
        header_room = _CELL_PADDING_PX + header.style().pixelMetric(
            QStyle.PM_HeaderMarkSize, None, header
        )
        for col_index in range(column_count):
            header_item = self.horizontalHeaderItem(col_index)
            title = header_item.text() if header_item is not None else ""
            cells = [
                (metrics_for(item), item.text())
                for item in (self.item(row, col_index) for row in range(self.rowCount()))
                if item is not None
            ]
            if col_index == column_count - 1:
                # Wraps at spaces, so only its longest word must fit; the
                # stretch gives it the rest of the dock.
                self._last_title = title
                self._header_room = header_room
                width = max(
                    max((_widest_word_px(metrics, text) for metrics, text in cells), default=0)
                    + _CELL_PADDING_PX,
                    _widest_word_px(header_metrics, title) + header_room,
                )
                self._one_line_widths.append(width)
                self._two_line_widths.append(width)
                continue
            cell_width = (
                max((metrics.horizontalAdvance(text) for metrics, text in cells), default=0)
                + _CELL_PADDING_PX
            )
            self._one_line_widths.append(
                max(cell_width, header_metrics.horizontalAdvance(title) + header_room)
            )
            self._two_line_widths.append(
                max(cell_width, _two_line_width_px(header_metrics, title) + header_room)
            )
        self._apply_column_widths()

    def _apply_column_widths(self) -> None:
        one_line = self._one_line_widths
        if not one_line or len(one_line) != self.columnCount():
            return
        room = self.viewport().width()
        widths = one_line if sum(one_line) <= room else self._two_line_widths
        header = self.horizontalHeader()
        header_metrics = header.fontMetrics()
        # The last column gets what the others leave, never less than its
        # longest word. Its header wraps within that width on however many
        # lines it takes.
        last_text_width = max(room - sum(widths[:-1]), widths[-1]) - self._header_room
        last_wraps = header_metrics.horizontalAdvance(self._last_title) > last_text_width
        # A header section's own height holds one line; a header set on
        # more is given the height of its lines. Wrapping stays off otherwise.
        if widths is one_line and not last_wraps:
            header.setDefaultAlignment(Qt.AlignCenter)
            header.setMinimumHeight(0)
        else:
            header.setDefaultAlignment(Qt.AlignCenter | Qt.TextWordWrap)
            height = header_metrics.lineSpacing() * 2
            if last_wraps:
                wrapped = header_metrics.boundingRect(
                    QRect(0, 0, max(last_text_width, 1), 10_000),
                    Qt.AlignCenter | Qt.TextWordWrap,
                    self._last_title,
                )
                height = max(height, wrapped.height())
            header.setMinimumHeight(height + 8)
        for col_index, width in enumerate(widths[:-1]):
            self.setColumnWidth(col_index, width)
        fits = sum(widths) <= room
        header.setStretchLastSection(fits)
        if not fits:
            self.setColumnWidth(len(widths) - 1, widths[-1])

    def _fit_rows(self, *_args) -> None:
        self.resizeRowsToContents()
        self.fit_height_to_rows()

    def fit_height_to_rows(self) -> None:
        """Grow no taller than the rows hold, so a short table leaves no empty band.

        A table of many cilia keeps its usual height and scrolls; one of a
        few cilia ends under its last row, and the page below it moves up.
        """

        rows = sum(self.rowHeight(row) for row in range(self.rowCount()))
        header = self.horizontalHeader()
        header_height = max(header.height(), header.sizeHint().height())
        scrollbar = self.horizontalScrollBar()
        scrollbar_height = scrollbar.sizeHint().height() if scrollbar.maximum() > 0 else 0
        self.setMaximumHeight(header_height + rows + 2 * self.frameWidth() + scrollbar_height)


class MeasureResultsPanel(QWidget):
    # Emits the cilium label id of the selected row. Pending consumer: the
    # Measure section's row->canvas anchor slot, connected when the
    # bidirectional table/canvas link is wired.
    row_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: MeasurementResult | None = None
        self._property_summaries: tuple[MeasurementPropertySummary, ...] = ()
        self._show_all = False
        # A field id -> the short name the image list shows for it.
        self._row_labels: dict[str, str] = {}
        # Guards a programmatic canvas->row highlight from re-emitting
        # row_selected and bouncing the selection back to the canvas.
        self._syncing = False
        self._link_enabled = True

        # Build every widget before connecting any signal, so a toggle that
        # fires during construction never reads a not-yet-created attribute.
        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        allow_narrow_width(self.error_label)

        self.summary_label = QLabel(self)
        self.summary_label.setWordWrap(True)
        self.summary_label.setVisible(False)
        allow_narrow_width(self.summary_label)

        self.open_button = QPushButton("Open earlier results…", self)
        set_button_role(self.open_button, "secondary")
        allow_narrow_width(self.open_button)

        self.export_button = QPushButton("Save per-cilium table…", self)
        set_button_role(self.export_button, "secondary")
        self.export_button.setToolTip("Save a copy of the per-cilium table as a CSV file.")
        self.export_button.setVisible(False)
        allow_narrow_width(self.export_button)

        # One row per image for a folder run, above the per-object table,
        # with the pooled row first; hidden for a single-image run, whose
        # summary is the line above. It shows a few rows and scrolls.
        self.folder_table = _FolderSummaryTable(self._size_folder_columns, self)
        self.folder_table.setObjectName("folderSummaryTable")
        self.folder_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.folder_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.folder_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.folder_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        folder_header = self.folder_table.horizontalHeader()
        # Numeric columns are sized to their header and values when the
        # table is filled; the image column absorbs the rest and elides long
        # ids, whose tooltip holds the full id.
        folder_header.setSectionResizeMode(QHeaderView.Fixed)
        folder_header.setStretchLastSection(False)
        folder_header.setDefaultAlignment(Qt.AlignCenter | Qt.TextWordWrap)
        folder_header.setMinimumHeight(folder_header.fontMetrics().lineSpacing() * 3 + 8)
        self.folder_table.verticalHeader().setVisible(False)
        self.folder_table.setVisible(False)
        allow_narrow_width(self.folder_table)

        self.table = _PerObjectTable(self)
        # Shown with a result: an empty grid would hold the page's space
        # above the setup it sits over.
        self.table.setVisible(False)
        self.table.setObjectName("perObjectTable")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(True)
        # Each column is sized to its content when the table is filled, so the
        # narrow ones (an id, a length) do not take an equal share of a cramped
        # dock and push the measurement off the right edge; a genuinely wide
        # table still scrolls horizontally.
        self.table.verticalHeader().setVisible(False)
        allow_narrow_width(self.table)

        self.show_all_checkbox = QCheckBox("Show all columns", self)
        allow_narrow_width(self.show_all_checkbox)

        # The checkbox and the two buttons do not fit one row of the narrow
        # dock (squeezed together they drew at no width at all), so each
        # takes a row of its own. The checkbox is shown only with a table.
        controls = QVBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.show_all_checkbox)
        controls.addWidget(self.export_button)
        controls.addWidget(self.open_button)
        self.show_all_checkbox.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.error_label)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.folder_table)
        layout.addLayout(controls)
        layout.addWidget(self.table)
        self._layout = layout

        self.show_all_checkbox.toggled.connect(self.set_show_all_columns)
        self.open_button.clicked.connect(self._on_open_clicked)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)

    def insert_below_summary(self, widget: QWidget) -> None:
        """Place ``widget`` between the summary lines and the tables."""

        self._layout.insertWidget(self._layout.indexOf(self.summary_label) + 1, widget)

    def show_result(
        self,
        result: MeasurementResult,
        property_summaries: tuple[MeasurementPropertySummary, ...] = (),
    ) -> None:
        self._result = result
        self._property_summaries = tuple(property_summaries)
        self._populate()

    def set_show_all_columns(self, show_all: bool) -> None:
        self._show_all = bool(show_all)
        self._populate()

    def current_result(self) -> MeasurementResult | None:
        return self._result

    def invalidate_results(self, reason: str) -> bool:
        """Remove numbers that no longer describe the live masks.

        Measurement bundles remain on disk, but this live panel must not keep
        presenting their rows or exports after either mask changes.  The
        explanatory line stays visible so the disappearance has a clear cause.
        Returns whether a rendered result was removed.
        """

        if self._result is None:
            return False
        self._result = None
        self._property_summaries = ()
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.table.setVisible(False)
        self.folder_table.clear()
        self.folder_table.setRowCount(0)
        self.folder_table.setColumnCount(0)
        self.folder_table.setVisible(False)
        self.export_button.setVisible(False)
        self.show_all_checkbox.setVisible(False)
        self.error_label.setText("")
        self.error_label.setVisible(False)
        self.set_link_enabled(False)
        self.summary_label.setText(reason)
        self.summary_label.setVisible(True)
        return True

    def show_run(
        self,
        output_dir,
        property_summaries: tuple[MeasurementPropertySummary, ...] = (),
        *,
        row_labels: dict[str, str] | None = None,
    ) -> None:
        """Load a completed run's bundle and render it with its property counts.

        One call for the run controller so it does not reach into the panel's
        internals: a bad directory surfaces inline through ``load_directory``,
        a good one renders with the run's per-property observation counts.
        ``row_labels`` maps a field id to the short name the image list
        shows for it; the folder table reads by those names.
        """

        self._row_labels = dict(row_labels or {})
        self.load_directory(output_dir)
        result = self._result
        if result is not None:
            self.show_result(result, property_summaries=property_summaries)

    def error_text(self) -> str:
        return self.error_label.text()

    def set_link_enabled(self, enabled: bool) -> None:
        """Enable or disable anchoring a row to its cilium on the canvas.

        Disabled (the loaded tables' masks are not known to be the live
        masks), the table still renders; row selection simply stops driving
        the canvas.
        """

        self._link_enabled = bool(enabled)

    def link_enabled(self) -> bool:
        return self._link_enabled

    def highlight_row_for_label(self, label_id: int) -> None:
        """Select the row whose cilium matches a canvas selection.

        Driven under ``_syncing`` so the resulting selection change does not
        re-emit ``row_selected`` and bounce back to the canvas.
        """

        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(_LABEL_ID_ROLE) == label_id:
                self._syncing = True
                try:
                    self.table.selectRow(row)
                    self.table.scrollToItem(item)
                finally:
                    self._syncing = False
                return

    def _on_selection_changed(self) -> None:
        if self._syncing or not self._link_enabled:
            return
        items = self.table.selectedItems()
        if not items:
            return
        anchor_item = self.table.item(items[0].row(), 0)
        if anchor_item is None:
            return
        label_id = anchor_item.data(_LABEL_ID_ROLE)
        if isinstance(label_id, int):
            self.row_selected.emit(label_id)

    def load_directory(self, directory) -> None:
        """Load a measurement bundle from a directory into the panel.

        A missing or unreadable bundle surfaces inline in the error label and
        clears the table rather than raising; a valid bundle clears the error
        and renders.
        """

        try:
            result = load_measurement_result(directory)
        except MeasurementResultsUnavailable as exc:  # narrow type, never bare except
            self._result = None
            self._property_summaries = ()
            # The folder table and its export go with the result they showed.
            self.folder_table.setRowCount(0)
            self.folder_table.setVisible(False)
            self.export_button.setVisible(False)
            self.show_all_checkbox.setVisible(False)
            # Clear the whole grid, not just the rows, so a failed load never
            # leaves the previous bundle's column headers stranded above the
            # error message.
            self.table.clear()
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.table.setVisible(False)
            self.summary_label.setText("")
            self.summary_label.setVisible(False)
            self.error_label.setText(user_facing_failure("Results load", exc))
            self.error_label.setVisible(True)
            return
        self.error_label.setText("")
        self.error_label.setVisible(False)
        # A loaded bundle carries no proof its cilia are the ones on the canvas
        # now, so the row/canvas link stays off until a run confirms identity
        # (the section's mask-identity guard re-enables it after a matching run).
        self.set_link_enabled(False)
        self.show_result(result)

    def _on_open_clicked(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open measurement results")
        if not directory:
            return
        # The dialog needs the local platform; a load failure is routed inline
        # through the error label rather than crashing the slot.
        try:
            self.load_directory(directory)
        except OSError as exc:
            self.error_label.setText(user_facing_failure("Results load", exc))
            self.error_label.setVisible(True)

    def _on_export_clicked(self) -> None:
        result = self._result
        if result is None:
            return
        source = Path(result.output_dir) / _PER_CILIUM_FILENAME
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            "Export per-cilium table",
            str(Path.home() / f"{Path(result.output_dir).name}-per_cilium.csv"),
            "CSV (*.csv)",
        )
        if not chosen:
            return
        try:
            shutil.copyfile(source, chosen)
        except OSError as exc:
            self.error_label.setText(user_facing_failure("Export", exc))
            self.error_label.setVisible(True)
            return
        self.error_label.setText("")
        self.error_label.setVisible(False)

    def _populate_folder_table(self) -> None:
        """One row per image plus a pooled folder row, for a folder run."""

        result = self._result
        if result is None or not result.is_multi_field:
            self.folder_table.setVisible(False)
            self.folder_table.setRowCount(0)
            return
        length_column = cilium_length_column(result.column_order)
        columns = folder_table_columns(length_column)
        rows = result.field_summaries
        # The Cilia column counts the cilia its neighbouring rate and mean
        # length are taken over, not every detection.
        cilia_column = _counted_cilia_column(rows)
        try:
            by_sample = eligible_cilium_lengths(result.rows, column=length_column)
        except ValueError as err:
            # A malformed length refuses the length columns rather than
            # feeding a nan or a negative number into the mean.
            by_sample = {}
            summarized = _COLUMN_HEADER_OVERRIDES[length_column].removesuffix(" (µm)")
            self.error_label.setText(user_facing_failure(f"{summarized} summary", err))
            self.error_label.setVisible(True)
        lengths = {sample_id: mean_length(v) for sample_id, v in by_sample.items()}
        # The pooled length is the mean over every measured cilium, so an
        # image with two cilia does not weigh as much as one with two hundred.
        all_lengths = [v for values in by_sample.values() for v in values]
        self.folder_table.setSortingEnabled(False)
        self.folder_table.clear()
        self.folder_table.setColumnCount(len(columns))
        self.folder_table.setHorizontalHeaderLabels(
            list(_folder_table_display_headers(length_column))
        )
        for column_index, column_label in enumerate(columns):
            header_item = self.folder_table.horizontalHeaderItem(column_index)
            if header_item is not None:
                header_item.setToolTip(column_label)
        unmeasured = result.unmeasured_fields
        self.folder_table.clearSpans()
        self.folder_table.setRowCount(len(rows) + len(unmeasured) + 1)
        row_labels = self._row_labels
        # The pooled row leads; the images follow it.
        for row_index, summary in enumerate(rows, start=1):
            sample_id = summary.get("sample_id", "")
            cells = (
                row_labels.get(sample_id, sample_id),
                summary.get(_FOLDER_NUCLEUS_COLUMN, ""),
                summary.get(cilia_column, ""),
                _percent_text(folder_ciliation((summary,))),
                _length_text(lengths.get(sample_id)),
            )
            for col_index, text in enumerate(cells):
                item = QTableWidgetItem(str(text))
                if col_index == 0:
                    item.setToolTip(str(sample_id))
                self.folder_table.setItem(row_index, col_index, item)
        # An image the run planned but did not measure keeps its row, so the
        # table reads as the whole folder: the word says why there are no
        # numbers and the recorded reason is on hover. Italic, like the
        # per-property tokens above, so it is told apart by shape in both
        # themes. The word spans every value column: no number belongs in
        # any of them, and in the Nuclei column alone "not measured" was cut.
        for offset, field in enumerate(unmeasured):
            row_index = 1 + len(rows) + offset
            token = "failed" if field.status == "failed" else "not measured"
            label_item = QTableWidgetItem(row_labels.get(field.sample_id, field.sample_id))
            label_item.setToolTip(field.sample_id)
            self.folder_table.setItem(row_index, 0, label_item)
            token_item = QTableWidgetItem(token)
            token_item.setToolTip(field.reason or "")
            font = token_item.font()
            font.setItalic(True)
            token_item.setFont(font)
            self.folder_table.setItem(row_index, 1, token_item)
            if len(columns) > 2:
                self.folder_table.setSpan(row_index, 1, 1, len(columns) - 1)
        pooled = (
            _POOLED_ROW_LABEL,
            _count_text(rows, _FOLDER_NUCLEUS_COLUMN),
            _count_text(rows, cilia_column),
            _percent_text(folder_ciliation(rows)),
            _length_text(mean_length(all_lengths)),
        )
        # The row's label says on hover which images the pooled values cover;
        # its values are their own text.
        pooled_scope = (
            "Pooled over the measured images only"
            if result.is_partial_folder
            else "Pooled over all images"
        )
        for col_index, text in enumerate(pooled):
            item = QTableWidgetItem(str(text))
            if col_index == 0:
                item.setToolTip(pooled_scope)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.folder_table.setItem(0, col_index, item)
        self._size_folder_columns()
        self._fit_folder_table_height()
        self.folder_table.setVisible(True)

    def _fit_folder_table_height(self) -> None:
        """Make the folder table as tall as its first rows; it scrolls past them.

        A folder of a few images shows every row with no scrollbar. A folder
        of hundreds would otherwise make the page thousands of pixels tall
        and put the per-cilium table and its controls out of reach; its
        table shows a few rows, the pooled one first, and scrolls.
        """

        table = self.folder_table
        shown = min(table.rowCount(), _FOLDER_TABLE_VISIBLE_ROWS)
        rows = sum(table.rowHeight(row) for row in range(shown))
        frame = 2 * table.frameWidth()
        header = table.horizontalHeader()
        header_height = max(header.height(), header.sizeHint().height(), header.minimumHeight())
        table.setFixedHeight(header_height + rows + frame)

    def _size_folder_columns(self) -> None:
        """Give each numeric column its widest header line or value, no more.

        Qt's content-based sizing pads every section for a sort indicator
        the folder table never shows, which at a narrow dock left the image
        column nothing. Measuring the text directly keeps five columns
        inside the dock without a horizontal scrollbar; the image column
        takes the remainder, eliding image names (and, in the narrowest
        dock, the pooled label) before any number. Only when the numbers
        alone do not fit the viewport does every column share the width
        equally rather than scrolling sideways.
        """

        table = self.folder_table
        column_count = table.columnCount()
        if column_count == 0:
            return
        header = table.horizontalHeader()
        header_metrics = header.fontMetrics()
        cell_metrics = table.fontMetrics()
        pooled_row = 0

        def widest_text(col_index: int) -> int:
            header_item = table.horizontalHeaderItem(col_index)
            widest = max(
                (
                    header_metrics.horizontalAdvance(line)
                    for line in (header_item.text() if header_item else "").split("\n")
                ),
                default=0,
            )
            for row_index in range(table.rowCount()):
                item = table.item(row_index, col_index)
                # A word spanning several columns ("not measured") has their
                # summed width; it does not set the width of the first one.
                if item is None or table.columnSpan(row_index, col_index) > 1:
                    continue
                metrics = (
                    QFontMetrics(item.font()) if row_index == pooled_row else cell_metrics
                )
                widest = max(widest, metrics.horizontalAdvance(item.text()))
            return widest + _CELL_PADDING_PX

        widths = [widest_text(col_index) for col_index in range(1, column_count)]
        # Long image ids elide (their tooltip holds the full id); a number
        # cut short would read as a different number, so the numbers are
        # given their width first and the image column what is left.
        left_for_image = table.viewport().width() - sum(widths)
        header.setMinimumSectionSize(-1)  # the style's own minimum
        if left_for_image <= _CELL_PADDING_PX:
            header.setSectionResizeMode(QHeaderView.Stretch)
            return
        # The image column takes exactly what the numbers leave. Held at the
        # style's minimum section width where less than that is left, it
        # would push the last column, the mean length, out of view.
        header.setMinimumSectionSize(min(header.minimumSectionSize(), left_for_image))
        for col_index, width in enumerate(widths, start=1):
            header.setSectionResizeMode(col_index, QHeaderView.Fixed)
            table.setColumnWidth(col_index, width)
        header.setSectionResizeMode(0, QHeaderView.Stretch)

    def _visible_columns(self) -> tuple[str, ...]:
        if self._result is None:
            return ()
        if self._show_all:
            return self._result.column_order
        return self._result.default_visible_columns

    def _populate(self) -> None:
        if self._result is None:
            return
        columns = self._visible_columns()
        status_columns = status_columns_in(self._result.column_order)
        # Sorting must be off while inserting or Qt re-sorts mid-populate.
        self.table.setSortingEnabled(False)
        self.table.setVisible(True)
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([_column_header(c) for c in columns])
        for col_index, column in enumerate(columns):
            header_item = self.table.horizontalHeaderItem(col_index)
            if header_item is not None:
                header_item.setToolTip(f"CSV column: {column}")
        self.table.setRowCount(len(self._result.rows))
        for row_index, row in enumerate(self._result.rows):
            label_id = _label_id_of(row)
            for col_index, column in enumerate(columns):
                paired = status_column_for_value(column, status_columns)
                cell = resolve_cell(row, column, paired)
                if column == _PARENT_COLUMN:
                    text = parent_cell_text(row)
                elif not cell.is_value:
                    text = cell.text
                elif column == _IMAGE_COLUMN:
                    text = self._row_labels.get(cell.text, cell.text)
                elif column == _BASE_SOURCE_COLUMN:
                    text = base_source_tag(cell.text)
                else:
                    text = _TRUTH_WORDS.get(cell.text, cell.text)
                item = _SortableItem(text)
                if cell.tooltip:
                    item.setToolTip(cell.tooltip)
                elif column == _IMAGE_COLUMN and text != cell.text:
                    item.setToolTip(cell.text)
                if not cell.is_value:
                    # The token word ("failed"/"not measured") is the signal and
                    # must stay readable in both themes, so it is distinguished
                    # structurally by italic rather than dimmed by color, which
                    # went nearly invisible on the light theme.
                    font = item.font()
                    font.setItalic(True)
                    item.setFont(font)
                # Numeric-aware sort key; falls back to text for non-numbers.
                try:
                    item.setData(_VALUE_SORT_ROLE, float(text))
                except (TypeError, ValueError):
                    item.setData(_VALUE_SORT_ROLE, text)
                if col_index == 0 and label_id is not None:
                    item.setData(_LABEL_ID_ROLE, label_id)
                self.table.setItem(row_index, col_index, item)
        self.table.setSortingEnabled(True)
        self.table.fit_columns()
        self.table.resizeRowsToContents()
        self.table.fit_height_to_rows()
        text = self.summary_text()
        self.summary_label.setText(text)
        self.summary_label.setVisible(bool(text))
        self._populate_folder_table()
        self.export_button.setVisible(
            (Path(self._result.output_dir) / _PER_CILIUM_FILENAME).is_file()
        )
        self.show_all_checkbox.setVisible(True)

    @staticmethod
    def _folder_summary_lines(result: MeasurementResult) -> list[str]:
        """The pooled readout for a folder run: ciliation over all nuclei,
        the nucleus and cilium totals, the detections the size and length
        bounds removed, and how many images they span."""

        rows = result.field_summaries
        lines: list[str] = []
        pooled = folder_ciliation(rows)
        if pooled is not None:
            lines.append(
                f"Ciliated nuclei: {100.0 * pooled:.1f}% "
                f"(pooled, {_folder_edge_words(rows)})"
            )
            not_decided_line = _not_decided_line(result)
            if not_decided_line:
                lines.append(not_decided_line)
        nuclei = _count_text(rows, _FOLDER_NUCLEUS_COLUMN)
        cilia = _count_text(rows, _counted_cilia_column(rows))
        detected = _count_text(rows, "total_cilia")
        if nuclei:
            lines.append(f"Nuclei: {nuclei}")
        if cilia:
            lines.append(f"Cilia: {cilia}")
        if detected and detected != cilia:
            # The cilia the statistics count are fewer than those measured;
            # the line below says how many were left out.
            lines.append(f"Cilia detected: {detected}")
        left_out = left_out_of_statistics(rows)
        if left_out:
            lines.append(f"Left out of every statistic: {left_out} (pooled)")
        for column, label in (
            ("nuclei_rejected_below_area_floor", "Nuclei below area floor"),
            ("cilia_rejected_below_length_floor", "Cilia below length floor"),
            ("cilia_rejected_above_length_ceiling", "Cilia above length ceiling"),
        ):
            rejected = _count_text(rows, column)
            if rejected and rejected != "0":
                lines.append(f"{label}: {rejected} (pooled)")
        if result.is_partial_folder:
            lines.append(
                f"{len(rows)} of {result.planned_field_count} images measured"
            )
        else:
            noun = "image" if len(rows) == 1 else "images"
            lines.append(f"{len(rows)} {noun}")
        return lines

    def summary_text(self) -> str:
        """Assemble the field-summary readout for the block above the table.

        Grade and the ciliation ratio come from the headless helpers, and the
        parent tally uses the Parent column's words; this method only chooses
        which numbers to show and how to phrase them. A blank percent falls back to the parentage-free
        cilia-per-100-nuclei ratio so an absent percent never reads as zero.
        """

        if self._result is None:
            return ""
        result = self._result
        lines: list[str] = []
        if result.is_multi_field:
            return "\n".join(self._folder_summary_lines(result))
        summary = result.field_summary

        tally_text = (
            parent_tally_text(parent_tally(result.rows))
            if _carries_parent_states(result)
            else ""
        )
        percent = (summary.get("percent_ciliated", "") or "").strip()
        ratio = (summary.get("cilia_per_100_nuclei", "") or "").strip()
        if percent:
            edge_words = _EDGE_RULE_WORDS.get(ciliation_edge_rule(summary) or "")
            suffix = f" ({edge_words})" if edge_words else ""
            lines.append(f"Ciliated nuclei: {percent}%{suffix}")
            not_decided_line = _not_decided_line(result)
            if not_decided_line:
                lines.append(not_decided_line)
        elif ratio:
            lines.append(f"Cilia per 100 nuclei: {ratio}")
        elif tally_text:
            lines.append(f"Parent: {tally_text}")

        total = (summary.get("total_nuclei", "") or "").strip()
        if total:
            lines.append(f"Nuclei: {total}")
        rejected = (summary.get("nuclei_rejected_below_area_floor", "") or "").strip()
        if rejected and rejected != "0":
            lines.append(f"Nuclei below area floor: {rejected}")
        below = (summary.get("cilia_rejected_below_length_floor", "") or "").strip()
        if below and below != "0":
            lines.append(f"Cilia below length floor: {below}")
        above = (summary.get("cilia_rejected_above_length_ceiling", "") or "").strip()
        if above and above != "0":
            lines.append(f"Cilia above length ceiling: {above}")
        left_out = left_out_of_statistics((summary,))
        if left_out:
            lines.append(f"Left out of every statistic: {left_out}")

        # A property is named only when some of what it measures failed:
        # one line counting, per property, what could not be measured. A
        # property measured for every object needs no line. Only the
        # properties the profile actually asked for are considered; a
        # not-requested property has no result and would read as a failure.
        # The two ciliation ratios are already stated above as numbers, so
        # they are left out here. A property that comes in more than one
        # capability variant is qualified by its variant so the entries are
        # distinct.
        requested = [
            ps
            for ps in self._property_summaries
            if ps.requested and ps.property_id not in _RATIOS_STATED_ABOVE
        ]
        variant_qualified = {
            property_id
            for property_id, count in Counter(
                ps.property_id for ps in requested
            ).items()
            if count > 1
        }
        not_measured: list[str] = []
        for property_summary in requested:
            failed = (
                property_summary.failed_input_count
                + property_summary.failed_computation_count
            )
            if not failed:
                continue
            label = _friendly_property_label(property_summary.property_id)
            if property_summary.property_id in variant_qualified:
                label = (
                    f"{label} "
                    f"({_friendly_variant_label(property_summary.capability_variant)})"
                )
            # The count names what was counted (cilia, nuclei, images), so a
            # cilium whose length could not be measured is not read as an
            # image of the run that failed.
            nouns = _OBSERVATION_NOUNS.get(property_summary.source_table_role)
            counted = f"{failed}" if nouns is None else (
                f"{failed} {nouns[0] if failed == 1 else nouns[1]}"
            )
            not_measured.append(f"{label} ({counted})")
        if not_measured:
            lines.append("Not measured: " + some_names(not_measured))

        return "\n".join(lines)
