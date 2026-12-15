"""Standalone window for replicate-level comparison of measured runs."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import QObject, QRect, QSignalBlocker, Qt, QThread, Signal
from qtpy.QtGui import QColor, QFontMetrics
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ciliascope.analysis.compare.engine import (
    AnalysisCancelledError,
    BinnedProfileOutcome,
    CompareRun,
    MeasurementOutcome,
    ProfileOutcome,
    run_project,
    selected_families,
)
from ciliascope.analysis.compare.export import (
    export_comparison,
    free_saved_comparison_path,
    is_exported_project,
    saved_comparison_path,
)
from ciliascope.analysis.compare.families import available_families
from ciliascope.analysis.compare.field_health import field_health_table
from ciliascope.analysis.compare.figures import (
    binned_profile_figure_for_outcome,
    profile_figure_for_outcome,
    superplot_for_outcome,
)
from ciliascope.analysis.compare.pairing import pairing_summary, replicate_pairing
from ciliascope.analysis.compare.project import (
    PROJECT_FILENAME_SUFFIX,
    AnalysisProject,
    add_metadata_column,
    add_run,
    assign,
    read_project,
    remove_run,
    swap_groups,
    write_project,
)
from ciliascope.analysis.compare.project import (
    relocate_run as relocate_project_run,
)
from ciliascope.analysis.clipping import CLIPPING_UNBOUNDED
from ciliascope.analysis.compare.readout import (
    DESCRIPTIVE_METHOD_LABEL,
    binned_n_line,
    clipping_bounds_sentence,
    group_clipping_sentence,
    descriptive_method_label,
    format_p,
    group_table,
    profile_n_line,
    result_sentence,
)
from ciliascope.analysis.compare.run_folder import (
    RunFolder,
    RunFolderError,
    distinct_run_names,
    read_run_folder,
)
from ciliascope.analysis.compare.validation import REFERENCE_NOT_CHOSEN
from ciliascope.cohort.workspace_run_measurements import (
    RunMeasurement,
    current_run_names,
    workspace_run_measurements,
)
from ciliascope.measurement.results_view import UnmeasuredField
from ciliascope.name_lists import (
    DESIGN_NAMES_SHOWN,
    NAMES_SHOWN,
    TOOLTIP_NAMES_SHOWN,
    some_names,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    apply_dock_stylesheet,
    set_button_role,
    set_status_tier,
    style_section_group,
)
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope_napari.shared.copy.failure_text import (
    refusal_or_failure,
    user_facing_failure,
    worker_failure_text,
)
from ciliascope_napari.shared.chrome.visual_tokens import error_text, error_text_dark
from ciliascope_napari.shared.chrome.theme_colors import (
    ThemeColorBroker,
    muted_qcolor_for_theme,
)
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.status.footer import StatusAggregator
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.surfaces.compare.result_widgets import (
    GroupTable,
    KeyValueRows,
    ResultPages,
)
from ciliascope_napari.surfaces.compare.sample_table import SampleTable
from ciliascope_napari.surfaces.compare.window_state import CompareWindowState

_CHOOSE_CONTROL = "Choose the control group"
"""The reference combo's entry while two groups wait for the control to be chosen."""


class _AnalysisProgress(QObject):
    """Carries progress from the analysis thread to the window's thread."""

    advanced = Signal(int, int, str)


@dataclass(frozen=True)
class _AnalysisEnded:
    """How one analysis finished: a result, an error, or a cancellation."""

    result: CompareRun | None = None
    runs: dict[str, RunFolder] | None = None
    error: str | None = None
    cancelled: bool = False


_RUN_LIST_ERROR = "Reading the workspace's runs"
"""Leads the footer message when the workspace's runs could not be read."""


class _ChecksList(QListWidget):
    """The design checks, as tall as their wrapped text up to a ceiling.

    A fixed height hid every check past the second behind a scrollbar, so a
    warning that changes how images are counted could go unread. The list
    grows to show each check whole and scrolls only past ``max_height``.
    """

    def __init__(self, parent: QWidget, *, min_height: int, max_height: int) -> None:
        super().__init__(parent)
        self._min_height = min_height
        self._max_height = max_height
        self.setWordWrap(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setResizeMode(QListWidget.Adjust)
        self.fit_to_contents()

    def fit_to_contents(self) -> None:
        # A word-wrapped item's size hint is its one-line height until the
        # view lays it out, so each check's wrapped height is measured from
        # its text at the width the view gives it.
        metrics = QFontMetrics(self.font())
        width = max(self.viewport().width() - 8, 80)
        rows = sum(
            metrics.boundingRect(
                QRect(0, 0, width, 100_000), int(Qt.TextWordWrap), self.item(row).text()
            ).height()
            + 2
            for row in range(self.count())
        )
        wanted = rows + 2 * self.frameWidth() + 4
        self.setFixedHeight(max(self._min_height, min(wanted, self._max_height)))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        # Wrapped rows change height with the width.
        self.fit_to_contents()


def _log(message: str) -> None:
    session_log.get_session_logger().info(message)


def _file_size(path: Path) -> int | None:
    """A file's size for the log, or None when it cannot be read; never a refusal."""

    try:
        return path.stat().st_size
    except OSError:
        return None


def _elapsed_ms(started: float) -> int:
    return int(round(1000.0 * (time.perf_counter() - started)))


def _left_out_clause(omnibus) -> str:
    """Name the groups a block F left out because they share no replicate."""

    groups = omnibus.groups_left_out
    if not groups:
        return ""
    names = some_names(groups, shown=DESIGN_NAMES_SHOWN)
    verb = "shares" if len(groups) == 1 else "share"
    tail = "is" if len(groups) == 1 else "are"
    return f"; {names} {verb} no replicate with another group and {tail} not in it"


def _t_text(contrast, *, df_format: str) -> str:
    """``t(df) = statistic`` for a tested contrast, as a methods section quotes it."""

    df = f"{contrast.degrees_of_freedom:{df_format}}"
    if contrast.statistic is None:
        return f"df {df}"
    return f"t({df}) = {contrast.statistic:.3g}"


def _paired_t_text(contrast) -> str:
    return (
        f"{_t_text(contrast, df_format='.0f')} (matched replicates "
        f"{some_names(contrast.matched_replicates, shown=DESIGN_NAMES_SHOWN)})"
    )


def _unmeasured_by_reason(fields: Sequence[UnmeasuredField]) -> dict[str | None, list[str]]:
    grouped: dict[str | None, list[str]] = {}
    for field in fields:
        grouped.setdefault(field.reason, []).append(field.sample_id)
    return grouped


def _unmeasured_line(run_name: str, run: RunFolder) -> str:
    """``<run>: 2 of 240 images not measured (reason).``, counting, never naming.

    The images themselves are named in the run's tooltip; one line per run
    keeps the list of runs in view however many images a run left out.
    """

    missing = len(run.unmeasured)
    planned = run.planned_image_count or len(run.images) + missing
    images = "image" if planned == 1 else "images"
    reasons = [reason for reason in _unmeasured_by_reason(run.unmeasured) if reason]
    if len(reasons) == 1:
        why = f" ({reasons[0].rstrip('.')})"
    elif reasons:
        why = f", for {len(reasons)} reasons"
    else:
        why = ""
    return f"{run_name}: {missing} of {planned} {images} not measured{why}."


def _unmeasured_names(fields: Sequence[UnmeasuredField]) -> str:
    """The unmeasured images by reason, one reason a line, for a tooltip."""

    lines = [
        "Not measured: "
        + some_names(names, shown=TOOLTIP_NAMES_SHOWN)
        + ("" if reason is None else f" ({reason.rstrip('.')})")
        for reason, names in _unmeasured_by_reason(fields).items()
    ]
    return some_names(lines, shown=NAMES_SHOWN, separator="\n", rest="reasons")


class CompareWindow(QWidget):
    """Assign images, run comparisons, and export their results."""

    # Emitted with the saved path so the workbench tab can list the project.
    project_saved = Signal(object)

    def __init__(self, *, workspace_root: str | Path, viewer=None, parent=None) -> None:
        super().__init__(parent, Qt.Window)
        self._workspace_root = Path(workspace_root)
        self._state = CompareWindowState.empty()
        self._theme_broker = ThemeColorBroker(viewer, self) if viewer is not None else None
        # Until the user touches the measurement list, an empty selection in
        # the project means "every available measurement"; afterwards it means
        # none, and Analyze waits for a choice.
        self._measurements_chosen = False
        # Analyze runs on a worker thread; these describe the run in flight.
        self._analysis_thread: QThread | None = None
        self._analysis_cancel: threading.Event | None = None
        self._analysis_project: AnalysisProject | None = None
        self._analysis_started = 0.0
        # A comparison was opened while another was being analyzed: the run
        # under way is stopped, and the opened one is analyzed when it ends.
        self._analyze_when_idle = False
        # The workspace's runs as last read from disk, offered in the run
        # picker; read again when the window is shown or the workspace changes.
        self._offered_runs: tuple[RunMeasurement, ...] = ()
        # Why each run folder of an opened comparison could not be read, by
        # run id, shown as the tooltip of the run's row.
        self._unreadable_reasons: dict[str, str] = {}
        self.setMinimumSize(900, 600)
        self.resize(1100, 940)
        self._build_ui()
        self._connect_signals()
        if self._theme_broker is not None:
            self._theme_broker.theme_changed.connect(self._apply_theme)
        self._apply_theme()
        self.refresh_run_picker()

    @property
    def state(self) -> CompareWindowState:
        return self._state

    @property
    def analysis_in_progress(self) -> bool:
        """True while Analyze is running on its worker thread."""

        return self._analysis_thread is not None

    def _button(self, text: str, role: str = "secondary") -> QPushButton:
        return set_button_role(QPushButton(text, self), role)

    def _group(self, title: str) -> QGroupBox:
        group = style_section_group(QGroupBox(title, self))
        group.setLayout(QVBoxLayout())
        return group

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        upper = QWidget()
        # The whole setup pane is locked while an analysis runs, since any
        # edit to it would void the result the run is about to deliver.
        self._setup_pane = upper
        upper_layout = QVBoxLayout(upper)

        runs = self._group("Measurement runs")
        self.runs_list = QListWidget(runs)
        # Five runs in view before the list scrolls, eight at most: one run
        # per plate or well is common, and two rows hid the rest.
        row_px = QFontMetrics(self.runs_list.font()).height() + 4
        frame_px = 2 * self.runs_list.frameWidth() + 4
        self.runs_list.setMinimumHeight(5 * row_px + frame_px)
        self.runs_list.setMaximumHeight(8 * row_px + frame_px)
        self.runs_list.setSelectionMode(QAbstractItemView.SingleSelection)
        run_actions = QHBoxLayout()
        # The workspace's runs, by name, each adding its own measurement; a
        # measurement folder from anywhere else is added with the folder dialog.
        self.run_picker = QComboBox(runs)
        self.run_picker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.run_picker.setMinimumContentsLength(24)
        # Shown when no entry is chosen: the face never shows a run that
        # cannot be added.
        self.run_picker.setPlaceholderText("Choose a run…")
        self.add_picked_button = self._button("Add run")
        self.add_button = self._button("Add run folder…")
        self.remove_button = self._button("Remove")
        self.locate_button = self._button("Find moved folder…")
        run_actions.addWidget(self.run_picker, 1)
        for button in (
            self.add_picked_button,
            self.add_button,
            self.remove_button,
            self.locate_button,
        ):
            run_actions.addWidget(button)
        runs.layout().addWidget(self.runs_list)
        # A run that measured only some of its images is compared on those
        # images; how many it left out, and why, is said here beside the
        # run, one line per run, and the run's tooltip names the images.
        self.unmeasured_label = QLabel(runs)
        self.unmeasured_label.setWordWrap(True)
        set_status_tier(self.unmeasured_label, "warning")
        self.unmeasured_label.setVisible(False)
        runs.layout().addWidget(self.unmeasured_label)
        runs.layout().addLayout(run_actions)

        images = self._group("Images")
        muted = muted_qcolor_for_theme(self._theme_name())
        self.sample_table = SampleTable(muted_color=muted, parent=images)
        self.sample_table.setMinimumHeight(150)
        images.layout().addWidget(self.sample_table)
        assignments = QHBoxLayout()
        self.group_edit = QLineEdit(images)
        self.group_edit.setPlaceholderText("Group")
        self.assign_group_button = self._button("Set Group")
        self.replicate_edit = QLineEdit(images)
        self.replicate_edit.setPlaceholderText("Replicate")
        self.assign_replicate_button = self._button("Set Replicate")
        for widget in (
            self.group_edit,
            self.assign_group_button,
            self.replicate_edit,
            self.assign_replicate_button,
        ):
            assignments.addWidget(widget)
        images.layout().addLayout(assignments)
        # Group suggestions come from the metadata field picked in the combo,
        # so the combo and its Accept sit together; Replicate suggestions do
        # not depend on it and have a row of their own.
        group_suggestions = QHBoxLayout()
        group_suggestions.addWidget(QLabel("Group from", images))
        self.factor_combo = QComboBox(images)
        self.apply_factor_button = self._button("Accept Group")
        group_suggestions.addWidget(self.factor_combo, 1)
        group_suggestions.addWidget(self.apply_factor_button)
        images.layout().addLayout(group_suggestions)
        replicate_suggestions = QHBoxLayout()
        self.apply_replicates_button = self._button("Accept Replicate")
        self.add_column_button = self._button("Add column…")
        replicate_suggestions.addWidget(self.apply_replicates_button)
        replicate_suggestions.addStretch(1)
        replicate_suggestions.addWidget(self.add_column_button)
        images.layout().addLayout(replicate_suggestions)

        comparison = self._group("Comparison setup")
        reference_row = QHBoxLayout()
        reference_row.addWidget(QLabel("Control group", comparison))
        self.reference_combo = QComboBox(comparison)
        self.reference_combo.setToolTip("Every other group is tested against this one.")
        reference_row.addWidget(self.reference_combo, 1)
        comparison.layout().addLayout(reference_row)
        # The order groups are drawn left to right and listed in every table
        # and export. It is display only; the reference group is chosen above.
        comparison.layout().addWidget(QLabel("Group order in figures and tables", comparison))
        order_row = QHBoxLayout()
        self.group_order_list = QListWidget(comparison)
        self.group_order_list.setMaximumHeight(90)
        self.group_order_list.setSelectionMode(QAbstractItemView.SingleSelection)
        order_row.addWidget(self.group_order_list, 1)
        order_buttons = QVBoxLayout()
        self.move_group_up_button = self._button("Move up")
        self.move_group_down_button = self._button("Move down")
        order_buttons.addWidget(self.move_group_up_button)
        order_buttons.addWidget(self.move_group_down_button)
        order_buttons.addStretch(1)
        order_row.addLayout(order_buttons)
        comparison.layout().addLayout(order_row)
        # The design is declared, never inferred from labels that recur: the
        # checkbox's tooltip says when to tick it, and once ticked the line
        # beneath says which replicates pair across which groups.
        self.matched_checkbox = QCheckBox("Replicates are matched across groups", comparison)
        comparison.layout().addWidget(self.matched_checkbox)
        self.matched_summary = QLabel(comparison)
        self.matched_summary.setWordWrap(True)
        self.matched_summary.setVisible(False)
        comparison.layout().addWidget(self.matched_summary)
        measurements_header = QHBoxLayout()
        measurements_header.addWidget(QLabel("Measurements", comparison))
        measurements_header.addStretch(1)
        self.select_all_measurements_button = self._button("All")
        self.select_no_measurements_button = self._button("None")
        measurements_header.addWidget(self.select_all_measurements_button)
        measurements_header.addWidget(self.select_no_measurements_button)
        comparison.layout().addLayout(measurements_header)
        self.measurements_list = QListWidget(comparison)
        # Eight measurements in view before the list scrolls, so ticking a
        # few of dozens is not done through a three-row slot.
        measurement_row_px = QFontMetrics(self.measurements_list.font()).height() + 6
        self.measurements_list.setMinimumHeight(
            8 * measurement_row_px + 2 * self.measurements_list.frameWidth() + 4
        )
        comparison.layout().addWidget(self.measurements_list)
        # The edge rule only changes Ciliated nuclei (%), so it sits under
        # the measurement list and names the measurement it belongs to.
        edge_row = QHBoxLayout()
        self.edge_policy_label = QLabel(
            "For Ciliated nuclei (%), nuclei touching the image edge", comparison
        )
        self.edge_policy_label.setWordWrap(True)
        edge_row.addWidget(self.edge_policy_label, 2)
        self.edge_policy_combo = QComboBox(comparison)
        self.edge_policy_combo.addItem("Not counted", "exclude_edge_touching_nuclei")
        self.edge_policy_combo.addItem("Counted", "include_edge_touching_nuclei")
        edge_row.addWidget(self.edge_policy_combo, 1)
        comparison.layout().addLayout(edge_row)

        # The counts a scientist scans before reading any result: nuclei and
        # measured cilia per image, and how many cilia have no parent
        # decided. The box is as tall as its table.
        self.counts_group = self._group("Counts per image")
        self.field_health_table = GroupTable(self.counts_group)
        self.field_health_table.setToolTip(
            "Median (lowest to highest) across a group's images; "
            "the last column pools every counted cilium."
        )
        self.counts_group.layout().addWidget(self.field_health_table)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Comparison name", upper))
        self.name_edit = QLineEdit(upper)
        self.name_edit.setToolTip("Names the saved file and the folder each export is written to.")
        name_row.addWidget(self.name_edit, 1)
        upper_layout.addLayout(name_row)
        upper_layout.addWidget(runs)
        upper_layout.addWidget(images, 1)
        lower_setup = QHBoxLayout()
        lower_setup.addWidget(comparison, 2)
        counts_column = QVBoxLayout()
        counts_column.addWidget(self.counts_group)
        counts_column.addStretch(1)
        lower_setup.addLayout(counts_column, 3)
        upper_layout.addLayout(lower_setup)

        # Setup and results each get the whole window, one at a time: a
        # result opens on its own tab, and the setup is one click away
        # rather than a sliver above a divider.
        self.view_tabs = QTabWidget(self)
        setup_scroll = QScrollArea(self.view_tabs)
        setup_scroll.setWidgetResizable(True)
        setup_scroll.setWidget(upper)
        results_scroll = QScrollArea(self.view_tabs)
        results_scroll.setWidgetResizable(True)
        results_holder = QWidget(results_scroll)
        results_layout = QVBoxLayout(results_holder)
        self.results_pages = ResultPages(results_holder)
        results_layout.addWidget(self.results_pages)
        results_scroll.setWidget(results_holder)
        self.view_tabs.addTab(setup_scroll, "Setup")
        self.view_tabs.addTab(results_scroll, "Results")
        outer.addWidget(self.view_tabs, 1)

        # The problems that keep Analyze from running, and the warnings
        # about the design, sit beside Analyze in view of every tab. A check
        # on a real cohort runs to a full sentence; it wraps so the reader
        # sees all of it instead of a clipped line and a scrollbar.
        self.checks_list = _ChecksList(self, min_height=24, max_height=160)
        self.checks_list.setVisible(False)
        outer.addWidget(self.checks_list)

        bottom = QHBoxLayout()
        self.analyze_button = self._button("Analyze", "primary")
        # Shown only while an analysis runs; it stops at the next measurement.
        self.cancel_button = self._button("Cancel")
        self.cancel_button.setToolTip("Stop the analysis at the next measurement.")
        self.cancel_button.setVisible(False)
        self.export_button = self._button("Export figures and tables…")
        self.save_button = self._button("Save comparison…")
        self.new_button = self._button("New comparison")
        self.new_button.setToolTip("Start an empty comparison.")
        self.close_button = self._button("Close")
        bottom.addWidget(self.analyze_button)
        bottom.addWidget(self.cancel_button)
        bottom.addWidget(self.export_button)
        bottom.addWidget(self.save_button)
        bottom.addStretch(1)
        bottom.addWidget(self.new_button)
        bottom.addWidget(self.close_button)
        outer.addLayout(bottom)
        self.status_label = QLabel(self)
        set_status_tier(self.status_label, "idle")
        outer.addWidget(self.status_label)
        self.status_footer = StatusAggregator(self.status_label, idle_text="", parent=self)

    def _connect_signals(self) -> None:
        self.name_edit.editingFinished.connect(self._name_changed)
        self.add_button.clicked.connect(self._choose_run_folder)
        self.add_picked_button.clicked.connect(self.add_picked_run)
        self.run_picker.currentIndexChanged.connect(lambda _index: self._refresh_enabled())
        self.remove_button.clicked.connect(self._remove_selected_run)
        self.locate_button.clicked.connect(self._choose_relocated_run)
        self.runs_list.currentRowChanged.connect(lambda _row: self._refresh_enabled())
        self.sample_table.assignment_changed.connect(self._assignment_changed)
        self.sample_table.itemSelectionChanged.connect(self._refresh_enabled)
        self.assign_group_button.clicked.connect(
            lambda: self._assign_selected("group", self.group_edit.text())
        )
        self.assign_replicate_button.clicked.connect(
            lambda: self._assign_selected("replicate", self.replicate_edit.text())
        )
        self.factor_combo.currentIndexChanged.connect(self._refresh_suggestion_display)
        self.apply_factor_button.clicked.connect(self._apply_factor)
        self.apply_replicates_button.clicked.connect(self._apply_replicates)
        self.add_column_button.clicked.connect(self._add_column)
        self.reference_combo.currentIndexChanged.connect(self._reference_changed)
        self.group_order_list.currentRowChanged.connect(lambda _row: self._refresh_enabled())
        self.move_group_up_button.clicked.connect(lambda: self._move_group(-1))
        self.move_group_down_button.clicked.connect(lambda: self._move_group(1))
        self.matched_checkbox.toggled.connect(self._matched_changed)
        self.edge_policy_combo.currentIndexChanged.connect(self._edge_policy_changed)
        self.measurements_list.itemChanged.connect(lambda _item: self._measurements_changed())
        self.select_all_measurements_button.clicked.connect(
            lambda: self._check_every_measurement(Qt.Checked)
        )
        self.select_no_measurements_button.clicked.connect(
            lambda: self._check_every_measurement(Qt.Unchecked)
        )
        self.analyze_button.clicked.connect(self.run_analysis)
        self.cancel_button.clicked.connect(self._cancel_analysis)
        self.export_button.clicked.connect(self._choose_export_directory)
        self.save_button.clicked.connect(self._choose_save_path)
        self.new_button.clicked.connect(lambda: self.start_new_project())
        self.view_tabs.currentChanged.connect(self._show_checks)
        self.close_button.clicked.connect(self.close)

    def _theme_name(self) -> str:
        if self._theme_broker is not None:
            return self._theme_broker.current_theme
        return str(QApplication.instance().property("ciliascope_capture_theme") or "dark")

    def _apply_theme(self, _theme: str | None = None) -> None:
        theme = self._theme_name()
        apply_dock_stylesheet(self, theme_name=theme)
        self.sample_table.set_muted_color(muted_qcolor_for_theme(theme))
        # The checks' error rows take the theme's error red.
        self._refresh_checks()

    def refresh_run_picker(self) -> None:
        """Read the workspace's runs and their measurements again for the picker."""

        try:
            self._offered_runs = workspace_run_measurements(self._workspace_root)
        except (ValueError, OSError) as error:
            # An unreadable list of measured runs costs the picker, not the
            # window: a run folder can still be added by path.
            self._offered_runs = ()
            self.status_footer.set_source(
                "runtime_error", user_facing_failure(_RUN_LIST_ERROR, error)
            )
        else:
            # The read worked, so an earlier failure to read it is over; any
            # other error the footer shows is left alone.
            shown = self.status_footer.message_for("runtime_error") or ""
            if shown.startswith(_RUN_LIST_ERROR):
                self.status_footer.clear_source("runtime_error")
        self._state.current_run_names = current_run_names(self._offered_runs)
        self._refresh()

    def _render_run_picker(self) -> None:
        added = {Path(run.path).resolve() for run in self._state.project.runs}
        # A run is in the comparison when any measurement of it is, not only
        # the latest: two measurements of one run would compare the run with
        # itself.
        added_experiments = {
            run.experiment.experiment_id
            for run in self._state.runs.values()
            if run.experiment is not None
        }
        current = self.run_picker.currentData()
        with QSignalBlocker(self.run_picker):
            self.run_picker.clear()
            model = self.run_picker.model()
            for index, offered in enumerate(self._offered_runs):
                measurement = offered.measurement
                already = measurement is not None and measurement.result_dir in added
                older = (
                    not already
                    and offered.experiment_id is not None
                    and offered.experiment_id in added_experiments
                )
                reason = offered.unavailable_reason
                text = offered.label
                # Short suffixes; the item's tooltip says why.
                if reason is not None:
                    text = f"{text} · not comparable"
                elif already:
                    text = f"{text} · in this comparison"
                elif older:
                    text = f"{text} · older measurement added"
                self.run_picker.addItem(text, index)
                if reason is not None:
                    tooltip = reason
                elif already:
                    tooltip = "This run's measurement is already in the comparison."
                elif older:
                    tooltip = (
                        "An older measurement of this run is in the comparison; "
                        "remove it first to add this one."
                    )
                else:
                    tooltip = str(measurement.result_dir)
                    if measurement.unmeasured:
                        tooltip = f"{tooltip}\n{_unmeasured_names(measurement.unmeasured)}"
                self.run_picker.setItemData(index, tooltip, Qt.ToolTipRole)
                model.item(index).setEnabled(reason is None and not already and not older)
            self.run_picker.setPlaceholderText(
                "Choose a run…" if self._offered_runs else "No runs in this workspace yet"
            )
            enabled = [
                row
                for row in range(self.run_picker.count())
                if model.item(row).isEnabled()
            ]
            previous = self.run_picker.findData(current)
            if previous in enabled:
                self.run_picker.setCurrentIndex(previous)
            else:
                self.run_picker.setCurrentIndex(enabled[0] if enabled else -1)

    def _run_name(self, run: RunFolder) -> str:
        return self._state.run_name(run)

    def _picked_run(self) -> RunMeasurement | None:
        index = self.run_picker.currentIndex()
        if index < 0 or not self.run_picker.model().item(index).isEnabled():
            return None
        position = self.run_picker.itemData(index)
        return None if position is None else self._offered_runs[position]

    def add_picked_run(self) -> None:
        """Add the measurement of the run chosen in the picker."""

        picked = self._picked_run()
        if picked is not None and picked.measurement is not None:
            self.add_run_folder(picked.measurement.result_dir)

    def add_run_folder(self, path: str | Path) -> None:
        started = time.perf_counter()
        try:
            run = read_run_folder(path)
            project = add_run(self._state.project, run)
        except (RunFolderError, ValueError, OSError) as error:
            # A refusal names the folder itself, so it is shown as written.
            self.status_footer.set_source(
                "runtime_error",
                refusal_or_failure(f"Adding the run folder {Path(path).name}", error),
            )
            _log(
                f"compare-run-refused folder={Path(path).name!r} "
                f"elapsed_ms={_elapsed_ms(started)} error={str(error)!r}"
            )
            return
        self._state.runs[run.run_id] = run
        self._state.with_project(project)
        self.status_footer.clear_source("runtime_error")
        self._refresh()
        _log(
            f"compare-run-added run_id={run.run_id!r} images={len(run.images)} "
            f"manifest_bytes={_file_size(run.run_manifest_path)} "
            f"elapsed_ms={_elapsed_ms(started)}"
        )

    def load_project(self, path: str | Path) -> bool:
        """Show the saved comparison at ``path``; False when the file is refused.

        A refused file leaves the comparison on screen as it was and says why
        in the footer.
        """

        project_path = Path(path)
        try:
            project = read_project(project_path)
        except (ValueError, OSError) as error:
            self.status_footer.set_source(
                "runtime_error", user_facing_failure("Opening the comparison", error)
            )
            return False
        # A run folder that cannot be read stays out of ``runs`` so the Checks
        # list reports it as missing and Locate can point at its new home;
        # the reason it could not be read is shown rather than swallowed.
        runs = {}
        unreadable: dict[str, str] = {}
        for project_run in project.runs:
            try:
                runs[project_run.run_id] = read_run_folder(project_run.path)
            except (RunFolderError, OSError) as error:
                unreadable[project_run.run_id] = refusal_or_failure(
                    f"Reading the run folder {Path(project_run.path).name}", error
                )
        self._state.runs = runs
        self._state.with_project(project)
        self._state.project_path = project_path
        # What the footer said was done (saved, exported) was done to the
        # comparison this one replaces.
        self.status_footer.clear_transient()
        self._state.dirty = False
        self._measurements_chosen = bool(project.settings.measurements)
        self._unreadable_reasons = unreadable
        if len(unreadable) == 1:
            self.status_footer.set_source("runtime_error", next(iter(unreadable.values())))
        elif unreadable:
            # Every folder that could not be read is named; each one's
            # reason is the tooltip of its row in the run list.
            names = [
                Path(run.path).name for run in project.runs if run.run_id in unreadable
            ]
            self.status_footer.set_source(
                "runtime_error",
                f"{len(names)} run folders could not be read: {some_names(names)}.",
            )
        else:
            self.status_footer.clear_source("runtime_error")
        self._refresh()
        return True

    def new_project(self) -> None:
        names = self._state.current_run_names
        self._state = CompareWindowState.empty()
        self._state.current_run_names = names
        self._measurements_chosen = False
        self._analyze_when_idle = False
        self._unreadable_reasons = {}
        self.status_footer.clear_source("runtime_error")
        self.status_footer.clear_transient()
        self._refresh()

    def start_new_project(self) -> bool:
        """Begin an empty project after offering to save unsaved changes."""

        if not self._confirm_discard():
            return False
        self.new_project()
        return True

    def open_project(self, path: str | Path) -> bool:
        """Load a saved comparison after offering to save unsaved changes, and analyze it.

        A saved comparison holds its setup and no results, so its results
        are computed again as it opens. That happens when it is ready to be
        analyzed: every run folder read, nothing in Checks stopping it and a
        measurement chosen. Otherwise the window shows what is missing, as
        it does for a comparison still being set up. An analysis of the
        comparison this one replaces is stopped first.
        """

        if not self._confirm_discard():
            return False
        if not self.load_project(path):
            return True
        if self.analysis_in_progress:
            self._analyze_when_idle = True
            self._cancel_analysis()
        elif self._setup_blocker() is None:
            self.run_analysis()
        return True

    def _setup_blocker(self) -> str | None:
        """Why the comparison as set up cannot be analyzed yet; None when it can."""

        if not self._state.project.runs:
            return "Add a measured run to analyze."
        for message in self._state.validation.messages:
            if message.severity == "error":
                return message.text
        if not self._state.project.settings.measurements:
            return "Check at least one measurement to analyze."
        return None

    def relocate_run(self, run_id: str, path: str | Path) -> None:
        try:
            run = read_run_folder(path)
            project = relocate_project_run(self._state.project, run_id, run)
        except (RunFolderError, ValueError, OSError, KeyError) as error:
            self.status_footer.set_source(
                "runtime_error", refusal_or_failure("Locating the run", error)
            )
            return
        self._state.runs[run_id] = run
        self._unreadable_reasons.pop(run_id, None)
        self._state.with_project(project)
        self.status_footer.clear_source("runtime_error")
        self._refresh()

    def run_analysis(self) -> None:
        """Run every selected measurement on a worker thread and show the results.

        The window stays responsive while the run folders are read; the
        footer names the measurement in progress, and Cancel stops the run
        at the next measurement. The result is rendered here, on the
        window's thread, when the worker hands it back.
        """

        if self.analysis_in_progress:
            return
        project = self._state.project
        runs = dict(self._state.runs)
        # Read here, on the window's thread: the result names each run as
        # the window does, so its exports say which run an image came from.
        run_names = {run_id: self._run_name(run) for run_id, run in runs.items()}
        cancel = threading.Event()
        # The relay has no parent: it is emitted on from the worker thread,
        # and a child of this window would be destroyed with the window
        # while the worker may still be running. The closure keeps it alive
        # for the run; the connection to this window's slot is dropped by
        # Qt when the window goes.
        relay = _AnalysisProgress()
        relay.advanced.connect(self._analysis_advanced)

        def progress(done: int, total: int, label: str) -> None:
            if cancel.is_set():
                raise AnalysisCancelledError()
            relay.advanced.emit(done, total, label)

        def work() -> _AnalysisEnded:
            try:
                # The folders are read again here so that the counts table and
                # the result come from the same moment on disk: a folder
                # re-measured since it was added shows its new counts beside
                # the result read from its new tables.
                fresh = {run_id: read_run_folder(run.path) for run_id, run in runs.items()}
                result = run_project(
                    project,
                    runs=fresh,
                    progress=progress,
                    cancelled=cancel.is_set,
                    run_names=run_names,
                )
                return _AnalysisEnded(result=result, runs=fresh)
            except AnalysisCancelledError:
                return _AnalysisEnded(cancelled=True)
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                # A table missing a column, or a run folder gone since it was
                # added, is reported in the footer, not raised into Qt.
                return _AnalysisEnded(error=f"Analysis failed: {worker_failure_text(error)}")

        self._analysis_cancel = cancel
        self._analysis_project = project
        self._analysis_started = time.perf_counter()
        measurements = len(selected_families(project, runs))
        images = len(project.analyzed())
        _log(f"compare-analyze begin measurements={measurements} images={images} runs={len(runs)}")
        self.status_footer.clear_source("runtime_error")
        self.status_footer.set_source(
            "analysis_progress",
            f"Analyzing {measurements} measurements over {images} images…",
        )
        self.cancel_button.setEnabled(True)
        self.cancel_button.setVisible(True)
        self._analysis_thread = run_in_background(work, self._analysis_done, self._analysis_failed)
        self._refresh_enabled()

    def _analysis_advanced(self, done: int, total: int, label: str) -> None:
        if not self.analysis_in_progress:
            return
        self.status_footer.set_source(
            "analysis_progress", f"Analyzing {label} ({done + 1} of {total})…"
        )

    def _cancel_analysis(self) -> None:
        if self._analysis_cancel is None:
            return
        self._analysis_cancel.set()
        self.cancel_button.setEnabled(False)
        self.status_footer.set_source("analysis_progress", "Cancelling…")

    def _analysis_failed(self, message: str) -> None:
        self._analysis_done(_AnalysisEnded(error=f"Analysis failed: {message}"))

    def _analysis_done(self, ended: _AnalysisEnded) -> None:
        self._analysis_thread = None
        cancel = self._analysis_cancel
        self._analysis_cancel = None
        self.cancel_button.setVisible(False)
        self.status_footer.clear_source("analysis_progress")
        elapsed = _elapsed_ms(self._analysis_started)
        error = ended.error
        result = ended.result
        if result is not None and result.validation.blocking:
            error = "Analysis: " + next(
                m.text for m in result.validation.messages if m.severity == "error"
            )
            result = None
        # A Cancel clicked after the worker's last read reaches here with a
        # finished result; the click still counts.
        cancelled = ended.cancelled or (cancel is not None and cancel.is_set())
        if cancelled:
            # A result already on screen is left there; the run that was
            # stopped would only have replaced it.
            status = "cancelled"
            if not self._analyze_when_idle:
                # Stopped to make way for a comparison that was opened: no
                # one pressed Cancel, and that comparison's own run follows.
                self.status_footer.set_transient("Analysis cancelled.")
        elif error is not None:
            status = "error"
            self._state.result = None
            self._refresh()
            self.status_footer.set_source("runtime_error", error)
        elif not self._same_design(self._analysis_project, self._state.project):
            # The user changed the comparison while it ran; a result for the
            # old design would be shown under the new one's settings.
            status = "stale"
            self._state.result = None
            self._refresh()
            self.status_footer.set_transient("The comparison changed while it ran; Analyze again.")
        else:
            status = "ok"
            if ended.runs is not None:
                # The counts table and the Group suggestions beside it come
                # from the folders as they were read for this result.
                self._state.with_runs(ended.runs)
                self._refresh()
            self._state.result = result
            self._render_results()
            self.status_footer.clear_source("runtime_error")
        self._analysis_project = None
        _log(
            f"compare-analyze end status={status!r} pages={self.results_pages.count()} "
            f"elapsed_ms={elapsed}" + (f" error={error!r}" if status == "error" else "")
        )
        self._refresh_enabled()
        if self._analyze_when_idle:
            self._analyze_when_idle = False
            if self._setup_blocker() is None:
                self.run_analysis()

    @staticmethod
    def _same_design(before: AnalysisProject | None, after: AnalysisProject | None) -> bool:
        if before is None or after is None:
            return False
        return replace(before, name=after.name) == after

    def export_to(self, directory: str | Path):
        """Export the result into a new folder of ``directory``, and save the comparison.

        The folder is named for the comparison. The comparison itself is
        saved as well, so that what was exported can be opened again from
        the Compare tab: in its own file when it has one, otherwise in the
        workspace under its name, beside and never over a different
        comparison saved there under the same name. A comparison opened
        from an earlier export is saved in the workspace, not over that
        export's record. If the export is written and the save then fails,
        the footer says both.
        """

        if self._state.result is None:
            raise ValueError("Analyze the comparison before exporting it")
        receipt = export_comparison(self._state.result, Path(directory))
        written = [receipt.project_yaml, receipt.readout_yaml, *receipt.tables, *receipt.figures]
        if receipt.panel_png is not None:
            written.append(receipt.panel_png)
        exported = f"Exported {len(written)} files to {receipt.directory}"
        try:
            saved = self._save_with_export()
        except (ValueError, OSError) as error:
            self.status_footer.set_source(
                "runtime_error",
                f"{exported}. " + user_facing_failure("Saving the comparison", error),
            )
            return receipt
        self.status_footer.set_source(
            "transient_action", f"{exported} and saved the comparison as {saved.name}"
        )
        return receipt

    def _save_with_export(self) -> Path:
        """Save the comparison where an export keeps it; the file written."""

        own_file = self._state.project_path
        if own_file is not None and not is_exported_project(own_file):
            target = own_file
        else:
            target = free_saved_comparison_path(
                self._workspace_root / "compare-projects", self._state.project
            )
        self._write_project_to(target)
        return target

    def _write_project_to(self, path: Path) -> None:
        write_project(self._state.project, path)
        self._state.project_path = path
        self._state.dirty = False
        self.project_saved.emit(path)

    def save_project_to(self, path: str | Path) -> None:
        self._write_project_to(Path(path))
        self.status_footer.set_source("transient_action", f"Saved comparison to {path}")

    def _name_changed(self) -> None:
        name = self.name_edit.text().strip()
        if not name or name == self._state.project.name:
            with QSignalBlocker(self.name_edit):
                self.name_edit.setText(self._state.project.name)
            return
        project = replace(self._state.project, name=name)
        result = self._state.result
        self._state.with_project(project)
        if result is not None:
            # Renaming does not change the analysis; keep the result on screen
            # and let its export carry the new name.
            self._state.result = replace(result, project=project)
        self._refresh_title()
        self._refresh_enabled()

    def _refresh_title(self) -> None:
        self.setWindowTitle(f"CiliaSCOPE Compare: {self._state.project.name}")

    def _assignment_changed(self, keys, field: str, value) -> None:
        started = time.perf_counter()
        if field in {"include", "group", "replicate"}:
            project = assign(self._state.project, keys, **{field: value})
        else:
            project = assign(self._state.project, keys, metadata={field: value})
        self._state.with_project(project)
        self._refresh()
        _log(
            f"compare-assign field={field!r} rows={len(keys)} images={len(project.images)} "
            f"elapsed_ms={_elapsed_ms(started)}"
        )

    def _assign_selected(self, field: str, value) -> None:
        keys = self.sample_table.selected_keys()
        if keys:
            self._assignment_changed(keys, field, value)

    def _apply_factor(self) -> None:
        index = self.factor_combo.currentIndex()
        if index < 0:
            return
        factor = self._state.suggestions.factors[index]
        started = time.perf_counter()
        project = self._state.project
        unassigned = {(i.run_id, i.sample_id) for i in project.images if i.group is None}
        filled = 0
        for key, value in factor.values.items():
            if key in unassigned:
                project = assign(project, (key,), group=value)
                filled += 1
        self._state.with_project(project)
        self._refresh()
        _log(
            f"compare-fill field='group' source={factor.label!r} rows={filled} "
            f"elapsed_ms={_elapsed_ms(started)}"
        )

    def _apply_replicates(self) -> None:
        started = time.perf_counter()
        project = self._state.project
        unassigned = {(i.run_id, i.sample_id) for i in project.images if i.replicate is None}
        filled = 0
        for key, value in self._state.suggestions.replicate.items():
            if key in unassigned:
                project = assign(project, (key,), replicate=value)
                filled += 1
        self._state.with_project(project)
        self._refresh()
        _log(f"compare-fill field='replicate' rows={filled} elapsed_ms={_elapsed_ms(started)}")

    def _reference_changed(self, _index: int) -> None:
        if self.reference_combo.signalsBlocked():
            return
        value = self.reference_combo.currentData()
        settings = replace(self._state.project.settings, reference_group=value)
        self._state.with_project(replace(self._state.project, settings=settings))
        self._refresh()

    def _move_group(self, step: int) -> None:
        row = self.group_order_list.currentRow()
        shown = self._state.project.groups()
        target = row + step
        if row < 0 or not 0 <= target < len(shown):
            return
        settings = replace(
            self._state.project.settings,
            group_order=swap_groups(self._state.project, shown[row], shown[target]),
        )
        self._state.with_project(replace(self._state.project, settings=settings))
        self._refresh()
        self.group_order_list.setCurrentRow(target)

    def _matched_changed(self, checked: bool) -> None:
        if self.matched_checkbox.signalsBlocked():
            return
        settings = replace(self._state.project.settings, replicates_matched=bool(checked))
        self._state.with_project(replace(self._state.project, settings=settings))
        self._refresh()

    def _edge_policy_changed(self, _index: int) -> None:
        if self.edge_policy_combo.signalsBlocked():
            return
        policy = self.edge_policy_combo.currentData()
        settings = replace(self._state.project.settings, ciliation_edge_policy=policy)
        self._state.with_project(replace(self._state.project, settings=settings))
        self._refresh()

    def _measurements_changed(self) -> None:
        if self.measurements_list.signalsBlocked():
            return
        selected = tuple(
            self.measurements_list.item(i).data(Qt.UserRole)
            for i in range(self.measurements_list.count())
            if self.measurements_list.item(i).checkState() == Qt.Checked
        )
        settings = replace(self._state.project.settings, measurements=selected)
        self._measurements_chosen = True
        self._state.with_project(replace(self._state.project, settings=settings))
        self._refresh()

    def _check_every_measurement(self, state) -> None:
        """Tick, or untick, every measurement in the list as one change."""

        with QSignalBlocker(self.measurements_list):
            for row in range(self.measurements_list.count()):
                self.measurements_list.item(row).setCheckState(state)
        self._measurements_changed()

    def _refresh(self) -> None:
        with QSignalBlocker(self.name_edit):
            self.name_edit.setText(self._state.project.name)
        self._refresh_title()
        self._render_run_picker()
        self.runs_list.clear()
        # The same names the validation and the result use, so a message
        # names a run as the list beside it does.
        names = distinct_run_names(
            self._state.runs,
            {run_id: self._run_name(run) for run_id, run in self._state.runs.items()},
        )
        gaps: list[str] = []
        for project_run in self._state.project.runs:
            run = self._state.runs.get(project_run.run_id)
            if run is None:
                label = str(project_run.path)
                run_name = None
            else:
                run_name = names[run.run_id]
                label = run.label_named(run_name)
            item = QListWidgetItem(label)
            tooltip = str(project_run.path)
            reason = self._unreadable_reasons.get(project_run.run_id)
            if run is None and reason is not None:
                tooltip = f"{tooltip}\n{reason}"
            if run is not None and run.unmeasured:
                tooltip = f"{tooltip}\n{_unmeasured_names(run.unmeasured)}"
                gaps.append(_unmeasured_line(run_name, run))
            item.setToolTip(tooltip)
            item.setData(Qt.UserRole, project_run.run_id)
            self.runs_list.addItem(item)
        self.unmeasured_label.setText(some_names(gaps, separator="\n", rest="runs"))
        self.unmeasured_label.setVisible(bool(gaps))
        headers, rows = field_health_table(self._state.project, self._state.runs)
        self.field_health_table.set_table(headers, rows)
        # An empty box under a heading says nothing; the counts appear with
        # the first grouped image.
        self.counts_group.setVisible(bool(rows))
        factor_key = self.factor_combo.currentData()
        with QSignalBlocker(self.factor_combo):
            self.factor_combo.clear()
            for factor in self._state.suggestions.factors:
                self.factor_combo.addItem(factor.label, factor.key)
            previous_index = self.factor_combo.findData(factor_key)
            if previous_index >= 0:
                self.factor_combo.setCurrentIndex(previous_index)
        self._refresh_suggestion_display()
        self._refresh_comparison()
        self._refresh_checks()
        if self._state.result is None:
            self.results_pages.clear()
            # Nothing to show on the results tab: the setup is shown until
            # Analyze produces a result.
            self.view_tabs.setCurrentIndex(0)
        self.results_pages.setVisible(self._state.result is not None)
        self._refresh_enabled()

    def _refresh_suggestion_display(self, _index: int = 0) -> None:
        factors = tuple(
            factor for factor in self._state.suggestions.factors
            if factor.key == self.factor_combo.currentData()
        )
        suggestions = replace(self._state.suggestions, factors=factors)
        self.sample_table.set_project(
            self._state.project,
            suggestions,
            {run_id: self._run_name(run) for run_id, run in self._state.runs.items()},
            {run_id: run.display_name for run_id, run in self._state.runs.items()},
        )
        self._refresh_enabled()

    def _refresh_comparison(self) -> None:
        groups = self._state.project.groups()
        with QSignalBlocker(self.group_order_list):
            selected = self.group_order_list.currentItem()
            selected_group = None if selected is None else selected.text()
            self.group_order_list.clear()
            self.group_order_list.addItems(groups)
            if selected_group in groups:
                self.group_order_list.setCurrentRow(groups.index(selected_group))
        with QSignalBlocker(self.reference_combo):
            self.reference_combo.clear()
            if len(groups) >= 3:
                self.reference_combo.addItem("None (test all groups together)", None)
            for group in groups:
                self.reference_combo.addItem(group, group)
            settings = self._state.project.settings
            reference = settings.reference_group
            if reference is not None and reference not in groups:
                # The group was renamed or excluded; a reference that no
                # longer exists is dropped rather than shown as the current one.
                reference = None
            if reference is None:
                reference = self._state.project.default_reference_group()
            if reference != settings.reference_group:
                settings = replace(settings, reference_group=reference)
                self._state.project = replace(self._state.project, settings=settings)
                self._state.validation = self._state.validate()
            if reference is None and len(groups) == 2:
                # Neither name, or both, reads as the control: nothing is
                # preselected, and Analyze waits for the person to choose.
                self.reference_combo.insertItem(0, _CHOOSE_CONTROL, None)
            index = self.reference_combo.findData(reference)
            self.reference_combo.setCurrentIndex(max(index, 0))
        matched = self._state.project.settings.replicates_matched
        with QSignalBlocker(self.matched_checkbox):
            self.matched_checkbox.setChecked(matched)
        # What pairing does depends on whether there are contrasts to pair:
        # with no reference group, three or more groups get the block F alone.
        reference = self._state.project.settings.reference_group
        self.matched_checkbox.setToolTip(
            "Each Replicate label is one experiment that ran every group; "
            "the randomized-block F compares the groups within experiments."
            if reference is None and len(self._state.project.groups()) >= 3
            else "Each Replicate label is one experiment that ran every group; "
            f"the paired t pairs it with the same label in {reference or 'the control group'}."
        )
        self.matched_summary.setText(
            pairing_summary(replicate_pairing(self._state.project)) if matched else ""
        )
        self.matched_summary.setVisible(matched)
        with QSignalBlocker(self.edge_policy_combo):
            self.edge_policy_combo.setCurrentIndex(
                max(
                    self.edge_policy_combo.findData(
                        self._state.project.settings.ciliation_edge_policy
                    ),
                    0,
                )
            )
        with QSignalBlocker(self.measurements_list):
            self.measurements_list.clear()
            families = available_families(tuple(self._state.runs.values()))
            if (
                not self._state.project.settings.measurements
                and families
                and not self._measurements_chosen
            ):
                # A project that names no measurements means every available
                # one. The window makes that choice explicit once; after the
                # user has touched the list, an empty selection stays empty.
                settings = replace(
                    self._state.project.settings,
                    measurements=tuple(family.endpoint_id for family in families),
                )
                self._state.project = replace(self._state.project, settings=settings)
            selected = set(self._state.project.settings.measurements)
            for family in families:
                text = family.label
                if not family.inferential:
                    text += " (not tested)"
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, family.endpoint_id)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if family.endpoint_id in selected else Qt.Unchecked)
                if family.reason:
                    item.setToolTip(family.reason)
                self.measurements_list.addItem(item)

    def _refresh_checks(self) -> None:
        self._state.validation = self._state.validate()
        self.checks_list.clear()
        # Before any run is added the only problems are that nothing is
        # there yet; the run picker is the next step, and Analyze's tooltip
        # says so, so the list stays hidden instead of opening on errors.
        messages = self._state.validation.messages if self._state.project.runs else ()
        error_color = QColor(
            error_text_dark if self._theme_name() == "dark" else error_text
        )
        for message in messages:
            if message.code == REFERENCE_NOT_CHOSEN:
                # The reference combo already reads "Choose the control group".
                continue
            if message.severity == "info":
                # The list holds problems; the one informational line, which
                # replicates pair across groups, is shown under the checkbox
                # that declares the pairing.
                continue
            if message.severity == "error":
                item = QListWidgetItem(f"× {message.text}")
                item.setForeground(error_color)
            else:
                item = QListWidgetItem(f"! {message.text}")
            self.checks_list.addItem(item)
        self._show_checks()
        self.checks_list.fit_to_contents()
        self._refresh_enabled()

    def _show_checks(self, _index: int = 0) -> None:
        # The checks are about the setup; on the results tab they would
        # repeat what each result already says about itself.
        self.checks_list.setVisible(
            self.checks_list.count() > 0 and self.view_tabs.currentIndex() == 0
        )

    def _refresh_enabled(self) -> None:
        selected = bool(self.sample_table.selected_keys())
        for button in (
            self.assign_group_button,
            self.assign_replicate_button,
        ):
            button.setEnabled(selected)
            button.setToolTip(
                "Apply this value to the selected images."
                if selected
                else "Select one or more images to assign a value."
            )
        picked = self._picked_run()
        self.add_picked_button.setEnabled(picked is not None)
        if picked is not None:
            self.add_picked_button.setToolTip(f"Add the measurement of {picked.run.name}.")
        elif any(offered.unavailable_reason is None for offered in self._offered_runs):
            self.add_picked_button.setToolTip("Every measured run is already in the comparison.")
        else:
            self.add_picked_button.setToolTip(
                active_voice_hint("add a run", "Measure a run on the Measure tab first")
            )
        self.run_picker.setToolTip(
            self.run_picker.itemData(self.run_picker.currentIndex(), Qt.ToolTipRole)
            or "The runs of this workspace; each adds its latest measurement."
        )
        has_run = self.runs_list.currentItem() is not None
        self.remove_button.setEnabled(has_run)
        self.remove_button.setToolTip(
            "Remove the selected run." if has_run else "Select a run to remove it."
        )
        missing = False
        if has_run:
            run_id = self.runs_list.currentItem().data(Qt.UserRole)
            missing = run_id not in self._state.runs
        # Shown only while a run's folder is missing from where it was.
        self.locate_button.setVisible(
            any(run.run_id not in self._state.runs for run in self._state.project.runs)
        )
        self.locate_button.setEnabled(missing)
        self.locate_button.setToolTip(
            "Point at the selected run's folder."
            if missing
            else "Select the run whose folder was not found."
        )
        has_factor = bool(self._state.suggestions.factors)
        self.factor_combo.setEnabled(has_factor)
        self.factor_combo.setToolTip(
            "Choose the metadata field to suggest for unassigned Groups."
            if has_factor else "Add a run with image metadata to suggest Groups."
        )
        factor = next(
            (factor for factor in self._state.suggestions.factors
             if factor.key == self.factor_combo.currentData()), None,
        )
        pending_groups = factor is not None and any(
            image.group is None and (image.run_id, image.sample_id) in factor.values
            for image in self._state.project.images
        )
        self.apply_factor_button.setEnabled(pending_groups)
        self.apply_factor_button.setToolTip(
            "Assign the shown Group suggestions to unassigned images; keep existing assignments."
            if pending_groups
            else "Add images with unassigned Groups and metadata to accept suggestions."
        )
        pending_replicates = any(
            image.replicate is None
            and (image.run_id, image.sample_id) in self._state.suggestions.replicate
            for image in self._state.project.images
        )
        self.apply_replicates_button.setEnabled(pending_replicates)
        self.apply_replicates_button.setToolTip(
            "Assign the shown Replicate suggestions to unassigned images; "
            "keep existing assignments."
            if pending_replicates
            else "Add images with unassigned Replicates and metadata to accept suggestions."
        )
        order_row = self.group_order_list.currentRow()
        group_count = self.group_order_list.count()
        for button, step, direction, edge in (
            (self.move_group_up_button, -1, "left", "first"),
            (self.move_group_down_button, 1, "right", "last"),
        ):
            movable = order_row >= 0 and 0 <= order_row + step < group_count
            button.setEnabled(movable)
            if order_row < 0:
                tip = "Select a group in the list to move it."
            elif movable:
                tip = f"Move the selected group one place {direction} in the figures."
            else:
                tip = f"The selected group is already {edge}."
            button.setToolTip(tip)
        edge_rule_applies = "percent_ciliated" in self._state.project.settings.measurements
        self.edge_policy_combo.setEnabled(edge_rule_applies)
        self.edge_policy_label.setEnabled(edge_rule_applies)
        self.edge_policy_combo.setToolTip(
            "A nucleus cut off by the image edge may not show its cilium, "
            "so it can be left out of the percentage."
            if edge_rule_applies
            else "Check Ciliated nuclei (%) to use this rule."
        )
        blocker = self._setup_blocker()
        running = self.analysis_in_progress
        self._setup_pane.setEnabled(not running)
        self.analyze_button.setEnabled(blocker is None and not running)
        self.analyze_button.setToolTip(
            "An analysis is running."
            if running
            else (blocker if blocker is not None else "Run the selected comparisons.")
        )
        has_result = self._state.result is not None and not running
        self.view_tabs.setTabEnabled(1, self._state.result is not None)
        self.view_tabs.setTabToolTip(
            1, "" if self._state.result is not None else "Analyze to see results here."
        )
        self.export_button.setEnabled(has_result)
        self.export_button.setToolTip(
            "Write the figures and tables for every measurement."
            if has_result
            else "Analyze the comparison to export it."
        )

    def _render_results(self) -> None:
        self.results_pages.clear()
        self.results_pages.setVisible(self._state.result is not None)
        if self._state.result is None:
            return
        for outcome in self._state.result.outcomes:
            page = QWidget(self.results_pages)
            layout = QVBoxLayout(page)
            for warning in outcome.warnings:
                label = QLabel(f"! {warning}", page)
                set_status_tier(label, "warning")
                label.setWordWrap(True)
                layout.addWidget(label)
            if outcome.groups and outcome.objects:
                # The plot leads, with starred brackets for the groups that
                # differ from the reference; the n lines live in the table
                # beneath it rather than in a caption the canvas would clip.
                # It takes whatever height the table and readout leave, so
                # a taller window shows a taller plot and the table stays in
                # view; below the floor the page scrolls instead of
                # shrinking the plot further, and above the cap the room
                # goes to the readout beneath. The vertical policy is
                # Ignored so the figure's own size does not push the table
                # under the fold.
                self._add_figure(
                    layout, page, lambda: superplot_for_outcome(outcome, caption=False, title=False)
                )
            if outcome.groups:
                table = GroupTable(page)
                table.set_table(*group_table(outcome))
                layout.addWidget(table)
            readout = KeyValueRows(page)
            readout.set_rows(
                self._result_rows(outcome, self._state.project.settings.ciliation_edge_policy)
            )
            layout.addWidget(readout)
            self.results_pages.add_page(page, outcome.value_label)
        for profile in self._state.result.profiles:
            page = QWidget(self.results_pages)
            layout = QVBoxLayout(page)
            for warning in profile.warnings:
                label = QLabel(f"! {warning}", page)
                set_status_tier(label, "warning")
                label.setWordWrap(True)
                layout.addWidget(label)
            if profile.reduction.conditions:
                # The curves lead, as the superplot does above: one thin line
                # per well, the condition mean bold, the band across wells.
                # The n lines and the not-tested sentence live in the readout
                # beneath rather than in a caption the canvas would clip.
                self._add_figure(
                    layout,
                    page,
                    lambda: profile_figure_for_outcome(profile, caption=False, title=False),
                )
            readout = KeyValueRows(page)
            readout.set_rows(self._profile_rows(profile))
            layout.addWidget(readout)
            self.results_pages.add_page(page, profile.family.label)
        for binned in self._state.result.binned_profiles:
            page = QWidget(self.results_pages)
            layout = QVBoxLayout(page)
            for warning in binned.warnings:
                label = QLabel(f"! {warning}", page)
                set_status_tier(label, "warning")
                label.setWordWrap(True)
                layout.addWidget(label)
            if binned.reduction.conditions:
                # The profiles lead, with the strip counting each bin's
                # cilia beneath them; the n lines live in the
                # readout rather than in a caption the canvas would clip.
                self._add_figure(
                    layout,
                    page,
                    lambda binned=binned: binned_profile_figure_for_outcome(
                        binned, caption=False, title=False
                    ),
                )
            readout = KeyValueRows(page)
            readout.set_rows(self._binned_rows(binned))
            layout.addWidget(readout)
            self.results_pages.add_page(page, binned.family.label)
        # A fresh result is what the user came for: its tab takes the
        # window, and the setup is one tab away.
        self._refresh_enabled()
        self.view_tabs.setCurrentIndex(1)

    @staticmethod
    def _add_figure(layout: QVBoxLayout, page: QWidget, draw: Callable[[], Figure]) -> None:
        """Draw one result's figure onto its page, or say on the page why it could not be.

        A figure that fails to draw is that page's problem: the table and
        readout beneath it still show, and every other measurement's page
        stays, rather than one drawing error taking the whole result away.
        """

        try:
            figure = draw()
        except (ValueError, KeyError, RuntimeError, OSError, ZeroDivisionError) as error:
            label = QLabel(f"! {user_facing_failure('Drawing the plot', error)}", page)
            set_status_tier(label, "warning")
            label.setWordWrap(True)
            layout.addWidget(label)
            return
        canvas = FigureCanvasQTAgg(figure)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        canvas.setMinimumSize(560, 360)
        canvas.setMaximumHeight(640)
        layout.addWidget(canvas, 1)

    @staticmethod
    def _profile_rows(profile: ProfileOutcome) -> tuple[tuple[str, str], ...]:
        if profile.unavailable_reason is not None:
            return (
                ("Method", "Not run"),
                ("Why no result", profile.unavailable_reason),
            )
        rows = [("Method", DESCRIPTIVE_METHOD_LABEL)]
        for group in profile.groups:
            rows.append((f"n, {group.group}", profile_n_line(group)))
        if profile.not_tested_sentence:
            rows.append(("Not tested", profile.not_tested_sentence))
        left_out = []
        unoriented = profile.reduction.excluded_unoriented_cilia
        if unoriented:
            noun = "cilium" if unoriented == 1 else "cilia"
            left_out.append(f"{unoriented} {noun} with no established base")
        short = profile.reduction.excluded_short_cilia
        if short:
            noun = "cilium" if short == 1 else "cilia"
            left_out.append(f"{short} {noun} too short to place on the grid")
        malformed = profile.reduction.excluded_malformed_cilia
        if malformed:
            noun = "cilium" if malformed == 1 else "cilia"
            left_out.append(f"{malformed} {noun} with unreadable values")
        measured_out = profile.reduction.excluded_by_measurement_cilia
        if measured_out:
            noun = "cilium" if measured_out == 1 else "cilia"
            left_out.append(f"{measured_out} {noun} the measurement excluded")
        if left_out:
            rows.append(("Left out", "; ".join(left_out)))
        return tuple(rows)

    @staticmethod
    def _binned_rows(binned: BinnedProfileOutcome) -> tuple[tuple[str, str], ...]:
        if binned.unavailable_reason is not None:
            return (
                ("Method", "Not run"),
                ("Why no result", binned.unavailable_reason),
            )
        rows = [
            ("Method", descriptive_method_label("medians")),
            ("What was compared", binned.family.estimand or ""),
        ]
        if binned.reduction.bin_um is not None:
            rows.append(("Bins", f"{binned.reduction.bin_um:g} µm wide, from the base"))
        for group in binned.groups:
            rows.append((f"n, {group.group}", binned_n_line(group)))
        if binned.not_tested_sentence:
            rows.append(("Not tested", binned.not_tested_sentence))
        reduction = binned.reduction
        left_out = []
        for count, what in (
            (reduction.excluded_unoriented_cilia, "with no established base"),
            (reduction.cilia_without_bins, "with no value in any bin"),
            (reduction.excluded_malformed_cilia, "with unreadable values"),
            (reduction.excluded_by_measurement_cilia, "the measurement excluded"),
        ):
            if count:
                left_out.append(f"{count} {'cilium' if count == 1 else 'cilia'} {what}")
        if left_out:
            rows.append(("Left out", "; ".join(left_out)))
        return tuple(rows)

    @staticmethod
    def _result_rows(outcome: MeasurementOutcome, edge_policy: str) -> tuple[tuple[str, str], ...]:
        if outcome.status == "unavailable":
            return (
                ("Method", "Not run"),
                ("Why no result", outcome.reason or "The measurement could not be loaded."),
            )
        rows = [("Method", outcome.method)]
        if outcome.family.estimand:
            rows.append(("What was compared", outcome.family.estimand))
        if outcome.not_tested_sentence:
            rows.append(("Not tested", outcome.not_tested_sentence))
        if outcome.family.endpoint_id == "percent_ciliated":
            rows.append(
                (
                    "Nuclei at the image edge",
                    "Excluded from the count"
                    if edge_policy == "exclude_edge_touching_nuclei"
                    else "Included in the count",
                )
            )
        if not outcome.family.inferential:
            # A measurement of this kind is never tested; the Method row says
            # so, and the measurement's entry in the list says why.
            return tuple(rows)
        matched = outcome.design == "matched_replicates"
        if len(outcome.groups) == 2 and outcome.contrasts:
            contrast = outcome.contrasts[0]
            if contrast.status != "inferential":
                # A test withheld for clipping is already explained, replicate
                # by replicate, in the Not tested row.
                if not (
                    contrast.reason_code == CLIPPING_UNBOUNDED and outcome.not_tested_sentence
                ):
                    rows.append(("Why no test", result_sentence(outcome, contrast)))
            elif matched:
                rows.append(("Paired t", _paired_t_text(contrast)))
            elif contrast.degrees_of_freedom is not None and contrast.statistic is not None:
                rows.append(("Welch t", _t_text(contrast, df_format=".1f")))
        else:
            if matched:
                # Each paired contrast states its own pairs: with incomplete
                # experiments they differ from one contrast to the next.
                for contrast in outcome.contrasts:
                    rows.append(
                        (
                            f"{contrast.condition} vs {contrast.reference}",
                            f"paired {_paired_t_text(contrast)}"
                            if contrast.status == "inferential"
                            else f"not tested: {(contrast.detail or '').rstrip('.')}",
                        )
                    )
            omnibus = outcome.omnibus
            if omnibus is not None and omnibus.statistic is not None:
                p_text = format_p(omnibus.p_value)
                p_clause = f"p {p_text}" if p_text[0] in "<>" else f"p = {p_text}"
                # The block F's denominator degrees of freedom are whole; the
                # Welch omnibus's are not.
                df_den = f"{omnibus.df_den:.0f}" if matched else f"{omnibus.df_den:.1f}"
                rows.append(
                    (
                        "All groups (randomized block)" if matched else "All groups (ANOVA)",
                        f"F({omnibus.df_num:.0f}, {df_den}) = "
                        f"{omnibus.statistic:.3g}, {p_clause}{_left_out_clause(omnibus)}",
                    )
                )
            elif omnibus is not None:
                # A withheld omnibus says why on its own row, also when a
                # contrast beside it was tested; one withheld for clipping is
                # named, with its replicates, in the Not tested row.
                if not (
                    omnibus.reason_code == CLIPPING_UNBOUNDED and outcome.not_tested_sentence
                ):
                    rows.append(
                        (
                            "All groups (randomized block)" if matched else "All groups (ANOVA)",
                            f"not tested: {(omnibus.detail or '').rstrip('.')}"
                            f"{_left_out_clause(omnibus)}",
                        )
                    )
            elif outcome.reason:
                rows.append(("Why no test", outcome.reason))
        # How far clipping could move each difference, stated as a range the
        # clipped cilia allow and never as an interval.
        for contrast in outcome.contrasts:
            sentence = clipping_bounds_sentence(outcome, contrast)
            if sentence is not None:
                rows.append(
                    (
                        "Clipping"
                        if len(outcome.contrasts) == 1
                        else f"Clipping, {contrast.condition} vs {contrast.reference}",
                        sentence,
                    )
                )
        # With no reference group there is no difference to bound, so each
        # clipped group's own range is stated instead.
        if not outcome.contrasts:
            for group in outcome.groups:
                sentence = group_clipping_sentence(outcome, group)
                if sentence is not None:
                    rows.append((f"Clipping, {group.group}", sentence))
        return tuple(rows)

    def _choose_run_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Add measurement run")
        if path:
            self.add_run_folder(path)

    def _remove_selected_run(self) -> None:
        item = self.runs_list.currentItem()
        if item is None:
            return
        run_id = item.data(Qt.UserRole)
        self._state.runs.pop(run_id, None)
        self._unreadable_reasons.pop(run_id, None)
        self._state.with_project(remove_run(self._state.project, run_id))
        self._refresh()

    def _choose_relocated_run(self) -> None:
        item = self.runs_list.currentItem()
        if item is None:
            return
        path = QFileDialog.getExistingDirectory(self, "Find moved run folder")
        if path:
            self.relocate_run(item.data(Qt.UserRole), path)

    def add_column(self, name: str) -> None:
        """Add an optional metadata column to the sample table."""

        self._state.with_project(add_metadata_column(self._state.project, name.strip()))
        self._refresh()

    def _add_column(self) -> None:
        name, accepted = QInputDialog.getText(self, "Add metadata column", "Column name")
        if accepted and name.strip():
            self.add_column(name)

    def _choose_export_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Export comparisons")
        if not path:
            return
        try:
            self.export_to(path)
        except (ValueError, OSError) as error:
            self.status_footer.set_source("runtime_error", user_facing_failure("Export", error))

    def set_workspace_root(self, workspace_root: str | Path) -> None:
        """Save new comparisons to ``workspace_root`` and offer its runs from now on."""

        self._workspace_root = Path(workspace_root)
        self.refresh_run_picker()

    def showEvent(self, event) -> None:
        # A run measured while the window was hidden is offered when it
        # is shown again.
        self.refresh_run_picker()
        super().showEvent(event)

    def _default_save_path(self) -> Path:
        return saved_comparison_path(
            self._workspace_root / "compare-projects", self._state.project.name
        )

    def _offered_save_path(self) -> Path:
        """Where Save offers to write: the comparison's own file, or the workspace.

        A comparison opened from an export's folder is offered the workspace
        instead, since writing it back would replace the record of the design
        that folder's figures and tables were computed from.
        """

        opened_from = self._state.project_path
        if opened_from is None or is_exported_project(opened_from):
            return self._default_save_path()
        return opened_from

    def _choose_save_path(self) -> bool:
        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Save comparison",
            str(self._offered_save_path()),
            f"CiliaSCOPE comparison (*{PROJECT_FILENAME_SUFFIX})",
        )
        if not path:
            return False
        try:
            self.save_project_to(path)
        except (ValueError, OSError) as error:
            self.status_footer.set_source("runtime_error", user_facing_failure("Saving the comparison", error))
            return False
        return True

    def _confirm_discard(self) -> bool:
        if not self._state.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Compare",
            f"Save changes to “{self._state.project.name}”?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            return self._choose_save_path()
        return True

    def _confirm_stop(self) -> bool:
        if not self.analysis_in_progress:
            return True
        answer = QMessageBox.question(
            self,
            "Stop the analysis?",
            "An analysis is running. Close this window and stop it?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def closeEvent(self, event) -> None:
        if self._confirm_stop() and self._confirm_discard():
            if self._analysis_cancel is not None:
                # The worker stops at its next read; its result is dropped
                # by the receiver once this window is gone.
                self._analysis_cancel.set()
            # Nor is a comparison that was waiting for that run analyzed in
            # a window that has been closed.
            self._analyze_when_idle = False
            event.accept()
        else:
            event.ignore()


__all__ = ["CompareWindow"]
