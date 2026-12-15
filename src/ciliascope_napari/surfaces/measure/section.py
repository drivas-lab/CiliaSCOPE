"""Measure the current sample's live masks and show the resulting CSVs.

Works on what the user has predicted or painted now, without a finalized
package: the section reads the live cilium mask (and the nucleus companion
when present) through injected ports, and the headless core builds the
in-memory payload, runs the measurement profile and writes the CSVs.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml
from qtpy.QtCore import QSignalBlocker, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.basal_body_recipes import centrosome_suggestions_lack_a_centrosome_channel
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.batch.measure import (
    fields_ready_to_measure,
    fields_require_minimum_nucleus_diameter,
)
from ciliascope.batch.records import NO_PACKAGE_TO_MEASURE, read_run_record_notices
from ciliascope.knowledge.channels.input_bindings import cilium_model_channel_refusal
from ciliascope.cohort.calibration_concerns import calibration_concerns
from ciliascope.cohort.scope import measurement_problem_message_for_coverage
from ciliascope.cohort.experiment_identity import (
    automatic_measurement_run_dir_for,
    output_dir_display,
)
from ciliascope.analysis.clipping_summary import replicate_labels
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.contracts.measurement_profile import IMAGE_EDGES, MeasurementProfile
from ciliascope.measurement.edge_exclusion import EDGE_EXCLUSION_EXPLANATION
from ciliascope.measurement.estimator_execution import MeasurementRuntimeError
from ciliascope.hashing import hash_sample_array
from ciliascope.io.package.naming import safe_sample_dir_name
from ciliascope.knowledge import (
    KnowledgePackError,
    MeasurementProfilePreset,
    UnreadablePresetFile,
    read_measurement_profile_presets,
)
from ciliascope.measurement.profile_reading import plain_problem
from ciliascope.measurement.run import LiveMeasurementRequest
from ciliascope.measurement.output_files import (
    measurement_output_directory_issue,
    prepare_empty_measurement_output_directory,
)
from ciliascope.measurement.results_view import (
    MeasurementResultsUnavailable,
    UnmeasuredField,
    failed_object_count,
    load_measurement_run_terminal,
    load_run_record_coverage,
    measurement_run_stop,
    results_match_live,
)
from ciliascope.errors import InputRefusal
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.chrome.eliding_combobox import ElidingComboBox
from ciliascope_napari.shared.chrome.labeled_rows import UmSpinBox
from ciliascope_napari.shared.overlays.cilium_mask_identity import (
    cilium_anchor_for_state,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure, user_facing_failure
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shell.image_list import row_labels
from ciliascope_napari.shared.ports.sample_loader import SampleLoaderExportPort
from ciliascope_napari.shared.status.run_status_panel import RunStatusPanel
from ciliascope_napari.surfaces.measure.live_measurement_controller import (
    LiveMeasurementController,
)
from ciliascope_napari.surfaces.measure.measurement_notices_block import (
    MeasurementNoticesBlock,
    clipping_notices,
    folder_notice_sentence,
)
from ciliascope_napari.surfaces.measure.results_panel import MeasureResultsPanel
from ciliascope_napari.surfaces.annotate.save.export_result_block import ExportResultBlock

# The combo's data value for "supply my own profile YAML" rather than a
# knowledge-pack preset. Held here rather than imported from the Save
# surface so this surface owns its measurement controls outright.
_CUSTOM_PROFILE_CHOICE = "__custom__"
# The most of the font's widest letters a line of the Measure page holds at
# the dock's narrowest: about 170 px beside the sidebar, at 11.3 px a letter.
_PAGE_LONGEST_RUN = 15


def unreadable_preset_sentence(problem: UnreadablePresetFile) -> str:
    """The one line the page says of a preset file this version cannot read.

    The file is named by its stem, as the picker would have listed it; what
    is wrong with it and the way out are read on hover.
    """

    return f"{problem.path.stem} can't be opened by this version."


def unreadable_preset_way_out(problem: UnreadablePresetFile) -> str:
    """Where the file is, what is wrong with it and how to get a readable one, read on hover.

    A user-layer file is almost always one Choose measurements saved under
    an earlier version, whose profile contract asked for less than this
    one; the way out is to make it again here. A lab-layer file belongs to
    whoever keeps the lab's knowledge pack.
    """

    reason = plain_problem(ValueError(problem.reason))
    if problem.layer == "user":
        way_out = (
            "It was probably saved by an earlier CiliaSCOPE. Make it again with "
            "Choose measurements under a new name, then delete the old file."
        )
    else:
        way_out = "Ask whoever keeps your lab's knowledge pack to make it again for this version."
    return f"{problem.path}\n{reason}.\n{way_out}"


def _show_um_value(spin: UmSpinBox, value_um: float) -> None:
    """Show ``value_um`` in a read-only micrometre box without clamping it.

    The boxes' ranges bound what a person types, not what a profile or Find
    objects may state; a stated value beyond the range widens it, so the box
    shows the value the run uses rather than the range's end.
    """

    if float(value_um) > spin.maximum():
        spin.setMaximum(float(value_um))
    with QSignalBlocker(spin):
        spin.setValue(float(value_um))


class _LineThatHidesWhenEmpty(QLabel):
    """A status line that takes no room in the form while it says nothing."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setVisible(bool(text))

    def setText(self, text: str) -> None:  # noqa: N802 (Qt override)
        super().setText(text)
        self.setVisible(bool(text))


def _short_location(display: str) -> str:
    """A folder named by itself and the folder holding it, for the narrow dock.

    A full location runs over several wrapped lines of the dock; the last two
    folder names say which folder it is, and the full location is on hover.
    The two names are joined by "›" rather than the platform's separator,
    which the fonts of some locales draw as a currency sign. A name already
    shortened to a folder's name and its part below it is left as it is.
    """

    if "›" in display:
        return display
    parts = [part for part in re.split(r"[\\/]", display) if part]
    if len(parts) < 2:
        return display
    return f"{parts[-2]} › {parts[-1]}"


_NO_MASK_REASON = "Draw or find masks in this image before measuring it."
_NO_IMAGE_REASON = "Open an image on the Load images tab, then draw or find its masks to measure it."
# The tab a blocker of Measure this image is fixed on, as its routing key and
# the name the rail shows, for the one button that goes there.
_LOAD_TAB = ("Load", "Load images")
_FIND_TAB = ("Run", "Find objects")
_SETTINGS_TAB = ("Settings", "Settings")
_NUCLEUS_MINIMUM_UNSET = "Set the smallest nucleus in Find objects to measure this image's nuclei."
_NUCLEI_ONLY_REASON = (
    "This image has nucleus masks but no cilium masks. Draw or find its cilia "
    "before measuring it."
)


def default_measurement_output_root(*, stored, workspace_root) -> Path:
    """Return the reusable automatic root from Settings or the workspace."""

    return Path(stored) if stored else Path(workspace_root) / "measurements"


def calibration_warning_box(parent, names: list[str]) -> QMessageBox:
    """The question a folder run asks before pooling untrusted calibrations.

    Counts the images whose pixel size was entered by hand or differs from
    the rest; their names sit behind the box's details button. Answering
    Yes measures all of them anyway.
    """

    count = len(names)
    noun = "image has" if count == 1 else "images have"
    box = QMessageBox(parent)
    box.setWindowTitle("Measure all images")
    box.setText(f"{count} {noun} a hand-entered or differing pixel size.")
    box.setDetailedText("\n".join(names))
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    # The buttons say what each answer does; the answers stay Yes and No.
    box.button(QMessageBox.StandardButton.Yes).setText("Measure anyway")
    box.button(QMessageBox.StandardButton.No).setText("Cancel")
    box.setDefaultButton(QMessageBox.StandardButton.No)
    return box


def unmeasured_counts_text(unmeasured: tuple[UnmeasuredField, ...]) -> str:
    """How many images a folder run did not measure, counted by why.

    ``12 failed and 28 had no masks.``: a count per reason, never the images'
    names, which are one click away in the list the result offers. An image
    skipped for a reason other than having no masks is counted under its own
    reason, and the reasons are cut at three like any list.
    """

    failed = sum(1 for field in unmeasured if field.status == "failed")
    skipped: dict[str, int] = {}
    for field in unmeasured:
        if field.status == "failed":
            continue
        reason = (field.reason or "").strip().rstrip(".")
        skipped[reason] = skipped.get(reason, 0) + 1
    parts: list[str] = []
    if failed:
        parts.append(f"{failed} failed")
    for reason, count in skipped.items():
        if reason == NO_PACKAGE_TO_MEASURE:
            parts.append(f"{count} had no masks")
        elif not reason:
            parts.append(f"{count} skipped")
        else:
            parts.append(f"{count} skipped ({reason})")
    if not parts:
        return ""
    return some_names(parts, rest="reasons") + "."


class UnmeasuredImagesDialog(QDialog):
    """Every image a folder run did not measure, with why, one row each.

    The result line counts them; this list names them as the image list does.
    With ``open_image``, clicking a row opens that image, so the person can
    look at why it was left out; the list stays open for the next one.
    """

    def __init__(
        self,
        unmeasured: tuple[UnmeasuredField, ...],
        labels: dict[str, str],
        parent: QWidget | None = None,
        *,
        open_image: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Images not measured")
        self._open_image = open_image
        layout = QVBoxLayout(self)
        self.image_list = QListWidget(self)
        for field in unmeasured:
            name = labels.get(field.sample_id, field.sample_id)
            reason = field.reason or ("failed" if field.status == "failed" else "skipped")
            self.image_list.addItem(f"{name}: {reason}")
            item = self.image_list.item(self.image_list.count() - 1)
            item.setData(Qt.ItemDataRole.UserRole, field.sample_id)
            if open_image is not None:
                item.setToolTip("Click to open this image.")
        if open_image is not None:
            self.image_list.itemClicked.connect(self._open_item)
            self.image_list.itemActivated.connect(self._open_item)
        layout.addWidget(self.image_list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(420, 360)

    def row_texts(self) -> list[str]:
        """The rows as they are shown, in order."""

        return [self.image_list.item(row).text() for row in range(self.image_list.count())]

    def _open_item(self, item) -> None:
        sample_id = item.data(Qt.ItemDataRole.UserRole)
        if self._open_image is not None and sample_id:
            self._open_image(str(sample_id))


class MeasureSection(QWidget):
    """Run per-object measurement on the sample's current masks."""

    # Emitted after a live-measurement run settles (success or failure), once
    # the worker thread has been cleared. It announces run completion to
    # observers outside the section; the run controller drives it through the
    # section's ``_on_measurement_finished`` slot. The surface's own run-button
    # state is refreshed in that slot directly, not through this signal. The
    # dock connects it to the workflow-summary refresh so dependent surfaces
    # re-read their state once a run settles.
    measurement_finished = Signal()
    # The composed dock re-runs every external availability gate (Measure
    # all, Find in all images) whenever the live measurement worker starts
    # or settles. That keeps both scopes on one mutual-exclusion boundary
    # even though their workers have separate controllers.
    measurement_busy_changed = Signal(bool)

    # Emitted when a results-table row anchors its cilium on the canvas. The
    # dock connects it to the selection overlay's refresh (through the
    # workspace undo coordinator), matching the review and instance-edit
    # sections that drive the same overlay from their own selection changes.
    selection_changed = Signal()

    def __init__(
        self,
        *,
        state: AnnotationState,
        sample_loader_export_port: SampleLoaderExportPort,
        viewer=None,
        measurement_output_dir: str | Path | None = None,
        automatic_measurement_output_root: str | Path | None = None,
        measurement_freshness_revision: Callable[[], int] | None = None,
        measurement_mask_signature: Callable[[], str | None] | None = None,
        note_measurement_recorded: (Callable[[str | None, int, str | None], None] | None) = None,
        folder_provider: Callable[[], object | None] | None = None,
        measure_folder: Callable[[Path], None] | None = None,
        measure_folder_availability: Callable[[], tuple[bool, str | None]] | None = None,
        folder_run_is_running: Callable[[], bool] | None = None,
        open_surface: Callable[[str], None] | None = None,
        stop_folder_run: Callable[[], None] | None = None,
        open_image: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        # The loaded folder for "Measure all N images": the provider returns
        # the folder session (with ``field_count``) or None; ``measure_folder``
        # starts the background measure; the availability callable says
        # whether it can start and why not. ``open_surface`` routes the
        # landing buttons to the Masks and Find objects surfaces.
        self._folder_provider = folder_provider or (lambda: None)
        self._measure_folder = measure_folder
        self._measure_folder_availability = measure_folder_availability or (
            lambda: (False, "No run is open.")
        )
        self._folder_run_is_running = folder_run_is_running or (lambda: False)
        self._open_surface = open_surface
        self._stop_folder_run = stop_folder_run
        # Opens a folder image by its sample id; the list of images a folder
        # run left out opens each one on click.
        self._open_image = open_image
        self._sample_loader_export = sample_loader_export_port
        # Optional so a headless or standalone construction still builds; the
        # row/canvas anchor path guards on this being present.
        self.viewer = viewer
        # While a run settles, the controller owns the status label (its receipt
        # line); the button-state refresh that fires on finish must not blank it.
        self._keep_run_outcome_on_status_line = False
        # The dock injects the mask-mutation revision counter and a signature of
        # the current masks so a completed run can record which mask state it
        # measured. All are optional: a headless or standalone construction
        # measures without recording freshness anywhere.
        self._measurement_freshness_revision = measurement_freshness_revision
        self._measurement_mask_signature_source = measurement_mask_signature
        self._note_measurement_recorded = note_measurement_recorded
        self._pending_measurement_revision: int | None = None
        self._pending_measurement_sample_id: str | None = None
        self._pending_measurement_signature: str | None = None
        self._default_measurement_output_dir = (
            Path(measurement_output_dir) if measurement_output_dir is not None else None
        )
        self._automatic_measurement_output_root = (
            Path(automatic_measurement_output_root)
            if automatic_measurement_output_root is not None
            else None
        )
        self._output_dir_is_automatic = (
            self._automatic_measurement_output_root is not None
        )
        self._automatic_context_key: str | None = None
        self._folder_result_experiment_id: str | None = None
        # The path the user supplied themselves, held across a detour
        # through a preset so switching back does not discard it.
        self._custom_profile_path_text = ""
        # Presets come from the knowledge pack, which overlays a user and
        # a lab layer over the built-in set. A user or lab file this
        # version cannot read is left out and named under the picker, so
        # one old saved profile cannot hide the rest. A packaged file that
        # does not read degrades the picker to custom-only and says so
        # rather than presenting an empty list as "none ship".
        self._measurement_presets: tuple[MeasurementProfilePreset, ...] = ()
        self._unreadable_measurement_presets: tuple[UnreadablePresetFile, ...] = ()
        self._measurement_preset_error: str | None = None
        self._read_measurement_presets()
        self._build_ui()
        self._run_controller = LiveMeasurementController(
            owner=self,
            build_request=self._build_live_measurement_request,
            status_label=self.measurement_status_label,
            result_block=self.measurement_result_block,
            notices_block=self.measurement_notices_block,
            on_finished=self._on_measurement_finished,
            on_succeeded=self._on_run_succeeded,
            on_results_rendered=self._on_live_results_rendered,
            current_sample_id=lambda: self._sample_loader_export.current_sample_id().strip(),
            results_panel=self.measurement_results_panel,
            marker_library=self.state.marker_library,
        )
        self.run_button.clicked.connect(self._on_run_clicked)
        self.measurement_results_panel.row_selected.connect(self._anchor_cilium_from_row)
        # Register the canvas->row selection listener through a weak bound-method
        # reference so the selection registry's strong-ref list does not pin this
        # section alive; a strong ref forms a refcycle whose shiboken traversal
        # segfaults during PySide6 pytest teardown.
        self._selection_listener_ref = weakref.WeakMethod(self._on_selected_ids_changed)

        def _selection_listener(
            selected_ids: tuple[int, ...],
            _ref: weakref.WeakMethod = self._selection_listener_ref,
        ) -> None:
            callback = _ref()
            if callback is not None:
                callback(selected_ids)

        self._selection_listener = _selection_listener
        self.state.add_selected_ids_listener(_selection_listener)
        self._reseed_automatic_output_dir(force=True)
        self._refresh_run_state()

    # Live mask reads -------------------------------------------------
    # The surface measures the layer the user is editing, not a persisted
    # package, so both mask reads go through the live AnnotationState.

    def _current_cilium_mask_array(self) -> np.ndarray | None:
        if self.state.layers.mask_layer is None:
            return None
        return np.asarray(self.state.layers.mask_layer.data)

    def _current_nucleus_mask_array(self) -> np.ndarray | None:
        if self.state.layers.nucleus_mask_layer is None:
            return None
        return np.asarray(self.state.layers.nucleus_mask_layer.data)

    def activation_state(self) -> tuple[bool, str]:
        """Whether this sample can be measured, and why not if it cannot.

        Measuring reads the live cilium instance mask. A sample with no
        cilium layer, or one whose layer carries no labelled object, has
        nothing to measure: the surface stays selectable but locked, so
        entering it shows the reason and a call-to-action to Predict
        rather than a run that would produce an empty table.
        """

        if self.state.layers.mask_layer is None or not self.state.cilium_label_ids():
            # The card names the step that is actually missing: an image
            # first, then cilium masks (nucleus masks alone give no row).
            if not tuple(self.state.image_layers or ()) and self.state.image_layer is None:
                return False, _NO_IMAGE_REASON
            if self.state.layers.nucleus_mask_layer is not None and self.state.nucleus_label_ids():
                return False, _NUCLEI_ONLY_REASON
            return False, _NO_MASK_REASON
        return True, ""

    def surface_activation_state(self) -> tuple[bool, str]:
        """Show Measure for current masks or any saved masks in the folder."""

        current_ready, reason = self.activation_state()
        if current_ready:
            return True, ""
        folder = self._folder_provider()
        store = getattr(folder, "store", None)
        if store is not None and fields_ready_to_measure(store):
            return True, ""
        return False, reason

    # UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        # Build every widget first, connect signals second, write the
        # initial programmatic state under a signal blocker, then refresh.
        # A slot firing mid-construction against an attribute that does
        # not exist yet is the __fastfail crash this ordering prevents.
        group = SectionGroup("Measure", "", self)
        self.measurement_group = group
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        group.layout().addLayout(form)

        self.measurement_profile_combo = ElidingComboBox(self)
        self._fill_measurement_profile_combo()
        allow_narrow_width(self.measurement_profile_combo)

        # A profile measuring fewer quantities than a preset is made by ticking
        # them over the preset; estimators and parameters stay in YAML.
        self.choose_measurements_button = set_button_role(
            QPushButton("Choose measurements…", self), "secondary"
        )
        allow_narrow_width(self.choose_measurements_button)

        # Each user or lab preset file this version cannot read, named with
        # the reason, so a profile missing from the picker is accounted for.
        self.measurement_unreadable_presets_label = set_status_tier(QLabel("", self), "warning")
        self.measurement_unreadable_presets_label.setWordWrap(True)
        allow_narrow_width(self.measurement_unreadable_presets_label)

        self.measurement_profile_path_edit = QLineEdit(self)
        self.measurement_profile_path_edit.setPlaceholderText("Measurements file")
        self.measurement_profile_browse_button = set_button_role(
            QPushButton("Select…", self), "secondary"
        )
        self.measurement_profile_path_row = QWidget(self)
        profile_row_layout = QHBoxLayout(self.measurement_profile_path_row)
        profile_row_layout.setContentsMargins(0, 0, 0, 0)
        profile_row_layout.addWidget(self.measurement_profile_path_edit, 1)
        profile_row_layout.addWidget(self.measurement_profile_browse_button, 0)
        allow_narrow_width(self.measurement_profile_path_row)

        # Measure does not ask for a second nucleus-size choice. The same
        # registry that drives Find owns the scientist's smallest-nucleus
        # setting, and this row shows that value, with where it comes from,
        # unless the selected profile states its own. It is plain text, not a
        # disabled box: nothing here changes it. Keeping the row visible makes
        # the denominator rule inspectable without duplicating the decision.
        self.measurement_minimum_nucleus_diameter_value = QLabel("", self)
        self.measurement_minimum_nucleus_diameter_value.setWordWrap(True)
        allow_narrow_width(self.measurement_minimum_nucleus_diameter_value)

        # Confluence (the share of the image nuclei cover) counts every
        # nucleus pixel unless this is checked; checked, it counts only the
        # objects the minimum diameter keeps as nuclei. It sits under the
        # minimum because it applies that value and nothing else.
        self.confluence_above_minimum_checkbox = QCheckBox(
            "Skip debris in confluence", self
        )
        allow_narrow_width(self.confluence_above_minimum_checkbox)
        self._confluence_checked_by_profile = False

        # The shortest cilium the run counts, judged on each cilium's measured
        # length. Zero counts every cilium detection kept; a shorter cilium
        # keeps its row, named in excluded_by, and is not counted. A profile
        # stating its own minimum shows it read-only.
        self.measurement_minimum_cilium_length_spin = UmSpinBox(
            decimals=2, min_um=0.0, max_um=100.0, parent=self
        )
        self.measurement_minimum_cilium_length_spin.setSingleStep(0.5)
        self.measurement_minimum_cilium_length_spin.setSpecialValueText("All lengths")
        allow_narrow_width(self.measurement_minimum_cilium_length_spin)
        self._minimum_cilium_length_set_by_profile = False

        # Which image edges leave touching cilia and nuclei out of every
        # statistic. The rows stay in the tables, named in excluded_by; the
        # choice is part of the profile the run records.
        self.excluded_edges_heading = QLabel("Exclude edge objects", self)
        self.excluded_edges_heading.setWordWrap(True)
        allow_narrow_width(self.excluded_edges_heading)
        self.excluded_edge_checkboxes: dict[str, QCheckBox] = {}
        self.excluded_edges_row = QWidget(self)
        edges_layout = QGridLayout(self.excluded_edges_row)
        edges_layout.setContentsMargins(0, 0, 0, 0)
        # Check box labels do not wrap; the heading names the edge, so each
        # box carries only its side and two fit across the narrowest dock.
        for index, edge in enumerate(IMAGE_EDGES):
            box = QCheckBox(edge.capitalize(), self.excluded_edges_row)
            allow_narrow_width(box)
            self.excluded_edge_checkboxes[edge] = box
            edges_layout.addWidget(box, index // 2, index % 2)
        allow_narrow_width(self.excluded_edges_row)
        self.excluded_edges_hint = QLabel("", self)
        self.excluded_edges_hint.setProperty("ciliascope_text_role", "helper")
        self.excluded_edges_hint.setWordWrap(True)
        allow_narrow_width(self.excluded_edges_hint)
        self._excluded_edges_set_by_profile = False

        self.measurement_output_dir_edit = QLineEdit(self)
        self.measurement_output_dir_edit.setPlaceholderText("Measurement output directory")
        self.measurement_output_browse_button = set_button_role(
            QPushButton("Select…", self), "secondary"
        )
        self.measurement_output_browse_button.setToolTip("Choose where results are saved.")
        # The edit holds the directory the run writes to; the readout beside
        # Select… names that directory the way the user knows it (the
        # folder's name and the one holding it, never the digest that keeps
        # same-named folders apart on disk), with the full path in its
        # tooltip. A location is one word to a label, so it is given places
        # to wrap. Select… changes the edit.
        self.measurement_output_dir_edit.setVisible(False)
        self.measurement_output_readout = QLabel("", self)
        self.measurement_output_readout.setProperty("ciliascope_text_role", "helper")
        self.measurement_output_readout.setWordWrap(True)
        allow_narrow_width(self.measurement_output_readout)
        self.measurement_output_dir_edit.textChanged.connect(self._refresh_output_readout)
        output_row = QWidget(self)
        output_row_layout = QHBoxLayout(output_row)
        output_row_layout.setContentsMargins(0, 0, 0, 0)
        output_row_layout.addWidget(self.measurement_output_dir_edit, 0)
        output_row_layout.addWidget(self.measurement_output_readout, 1)
        output_row_layout.addWidget(self.measurement_output_browse_button, 0)
        allow_narrow_width(output_row)

        self.measurement_status_label = _LineThatHidesWhenEmpty("", self)
        self.measurement_status_label.setWordWrap(True)
        self.measurement_status_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.measurement_status_label)

        self.run_button = set_button_role(QPushButton("Measure this image", self), "primary")
        allow_narrow_width(self.run_button)
        self.measure_this_button = self.run_button

        # When Measure this image is held back by something set on one other
        # tab, this goes there; the reason itself is the button's tooltip.
        self.run_blocker_route_button = set_button_role(QPushButton("", self), "secondary")
        allow_narrow_width(self.run_blocker_route_button)
        self.run_blocker_route_button.setVisible(False)
        self._run_blocker_route_key: str | None = None

        self.measure_all_button = set_button_role(
            QPushButton("Measure all images", self), "secondary"
        )
        allow_narrow_width(self.measure_all_button)

        # The folder measurement's progress, count and stop button; hidden
        # until a folder measurement starts. The dock feeds it the folder
        # run's events. While the run goes it names the image being
        # measured; it keeps no row per finished image: the result line
        # counts the images left out and lists them on request, and the
        # folder table below it holds every image's outcome.
        self.run_status_panel = RunStatusPanel(
            on_stop=self._on_stop_folder_run,
            on_next=self._on_next_step,
            parent=self,
        )
        self.run_status_panel.set_rows_visible(False, current_while_running=True)

        # With no masks in this image there is nothing to measure; the two
        # ways to get some lead, as equals, directly under the disabled
        # Measure this image button whose tooltip says why it is disabled.
        self.draw_masks_button = set_button_role(QPushButton("Draw masks", self), "secondary")
        self.find_objects_button = set_button_role(QPushButton("Find objects", self), "secondary")
        self.landing_row = QWidget(self)
        landing_layout = QHBoxLayout(self.landing_row)
        landing_layout.setContentsMargins(0, 0, 0, 0)
        landing_layout.addWidget(self.draw_masks_button)
        landing_layout.addWidget(self.find_objects_button)
        self.landing_row.setVisible(False)
        allow_narrow_width(self.landing_row)

        self.measurement_result_block = ExportResultBlock(self)
        # A folder run that left images out counts them in the result line;
        # this lists them, one row each, with why.
        self.unmeasured_images_button = set_button_role(
            QPushButton("Which images…", self), "secondary"
        )
        allow_narrow_width(self.unmeasured_images_button)
        self.unmeasured_images_button.setVisible(False)
        self._unmeasured_images: tuple[UnmeasuredField, ...] = ()
        self._unmeasured_image_labels: dict[str, str] = {}
        self.unmeasured_images_dialog: UnmeasuredImagesDialog | None = None
        self.measurement_notices_block = MeasurementNoticesBlock(self)
        # Dismissing the result line also dismisses the notices that belong to it.
        self.measurement_result_block.dismiss_button.clicked.connect(
            self.measurement_notices_block.clear
        )
        self.measurement_result_block.dismiss_button.clicked.connect(
            self._forget_unmeasured_images
        )
        self.measurement_results_panel = MeasureResultsPanel(self)
        self.measurement_results_panel.insert_below_summary(self.measurement_notices_block)

        form.addRow("Measurements", self.measurement_profile_combo)
        form.addRow(self.measurement_unreadable_presets_label)
        form.addRow(self.choose_measurements_button)
        form.addRow(self.measurement_profile_path_row)
        form.addRow(
            "Minimum nucleus diameter",
            self.measurement_minimum_nucleus_diameter_value,
        )
        form.addRow(self.confluence_above_minimum_checkbox)
        form.addRow(
            "Minimum cilium length",
            self.measurement_minimum_cilium_length_spin,
        )
        form.addRow(self.excluded_edges_heading)
        form.addRow(self.excluded_edges_row)
        form.addRow(self.excluded_edges_hint)
        form.addRow("Output", output_row)
        form.addRow(self.measurement_status_label)
        form.addRow(self.run_button)
        form.addRow(self.run_blocker_route_button)
        form.addRow(self.landing_row)
        form.addRow(self.measure_all_button)

        # A run's progress and result lead the page, above the setup: after
        # a click on Measure the numbers are where the person is looking,
        # not below every control they set before it. Each is hidden until
        # there is something to show.
        results = QVBoxLayout()
        results.setContentsMargins(0, 0, 0, 0)
        results.addWidget(self.run_status_panel)
        results.addWidget(self.measurement_result_block)
        results.addWidget(self.unmeasured_images_button)
        results.addWidget(self.measurement_results_panel)
        group.layout().insertLayout(0, results)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(group)

        # Connect signals only after every widget exists.
        self.measurement_profile_path_edit.textChanged.connect(
            self._on_measurement_profile_path_edited
        )
        self.measurement_profile_browse_button.clicked.connect(self._browse_measurement_profile)
        self.choose_measurements_button.clicked.connect(self._choose_measurements)
        self.measurement_profile_combo.currentIndexChanged.connect(
            self._on_measurement_profile_choice_changed
        )
        self.measurement_minimum_cilium_length_spin.valueChanged.connect(
            self._on_measurement_minimum_cilium_length_changed
        )
        self.measurement_output_dir_edit.textChanged.connect(self._refresh_run_state)
        self.measurement_output_browse_button.clicked.connect(self._browse_measurement_output_dir)
        self.measure_all_button.clicked.connect(self._on_measure_all_clicked)
        self.draw_masks_button.clicked.connect(lambda: self._route("annotate"))
        self.find_objects_button.clicked.connect(lambda: self._route("predict"))
        self.run_blocker_route_button.clicked.connect(self._on_run_blocker_route_clicked)
        self.unmeasured_images_button.clicked.connect(self._show_unmeasured_images)

        if self._default_measurement_output_dir is not None:
            with QSignalBlocker(self.measurement_output_dir_edit):
                self.measurement_output_dir_edit.setText(str(self._default_measurement_output_dir))

        self._apply_measurement_profile_choice()
        self._apply_measurement_minimum_nucleus_diameter_state()
        self._apply_confluence_area_state()
        self._apply_minimum_cilium_length_state()
        self._apply_excluded_edges_state()
        self._refresh_choose_measurements_state()
        self._show_unreadable_measurement_presets()
        self._refresh_output_readout()

    # Profile picker --------------------------------------------------

    def _read_measurement_presets(self) -> None:
        try:
            reading = read_measurement_profile_presets()
        except (KnowledgePackError, OSError) as err:
            self._measurement_presets = ()
            self._unreadable_measurement_presets = ()
            self._measurement_preset_error = str(err)
            return
        self._measurement_presets = reading.presets
        self._unreadable_measurement_presets = reading.unreadable
        self._measurement_preset_error = None

    def _show_unreadable_measurement_presets(self) -> None:
        """Account for every profile missing from the picker.

        Either the packaged presets could not be read at all, so the picker
        offers only a profile file of the user's own, or single user or lab
        files were left out, each named with the reason.
        """

        label = self.measurement_unreadable_presets_label
        if self._measurement_preset_error is not None:
            label.setText("The built-in measurements can't be read. Choose a file.")
            label.setToolTip(self._measurement_preset_error)
            label.setVisible(True)
            return
        problems = self._unreadable_measurement_presets
        # The page sits beside the sidebar, so a file name or a quantity
        # name is given places to wrap at well before the dock's full width.
        label.setText(
            some_names(
                (breakable(unreadable_preset_sentence(p), longest_run=_PAGE_LONGEST_RUN) for p in problems),
                shown=2,
                separator="\n",
            )
        )
        label.setToolTip(
            some_names(
                (unreadable_preset_way_out(p) for p in problems),
                shown=TOOLTIP_NAMES_SHOWN,
                separator="\n\n",
            )
        )
        label.setVisible(bool(problems))

    def _fill_measurement_profile_combo(self) -> None:
        """List the presets, each with its description and its file on hover."""

        combo = self.measurement_profile_combo
        with QSignalBlocker(combo):
            combo.clear()
            for preset in self._measurement_presets:
                label = preset.title
                if preset.status != "calibrated":
                    label = f"{preset.title} (exploratory)"
                combo.addItem(label, preset.name)
                combo.setItemData(
                    combo.count() - 1,
                    " ".join(
                        f"{preset.caveat} {preset.summary} ({preset.source_path})".split()
                    ),
                    Qt.ItemDataRole.ToolTipRole,
                )
            combo.addItem("From file…", _CUSTOM_PROFILE_CHOICE)

    def _refresh_choose_measurements_state(self) -> None:
        button = self.choose_measurements_button
        if not self._measurement_presets:
            button.setEnabled(False)
            button.setToolTip("The built-in measurements can't be read.")
            return
        button.setEnabled(True)
        button.setToolTip("Pick which measurements to include.")

    def _choose_measurements(self) -> None:
        from ciliascope_napari.surfaces.measure.profile_checklist_dialog import (
            ProfileChecklistDialog,
        )

        current = self._selected_measurement_preset()
        dialog = ProfileChecklistDialog(
            presets=self._measurement_presets,
            base_name=None if current is None else current.name,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.saved_name() is None:
            return
        self.select_measurement_preset_after_reload(dialog.saved_name())

    def select_measurement_preset_after_reload(self, name: str) -> None:
        """Re-read the presets, so a newly saved one is offered, and choose ``name``."""

        self._read_measurement_presets()
        self._fill_measurement_profile_combo()
        self._refresh_choose_measurements_state()
        self._show_unreadable_measurement_presets()
        index = self.measurement_profile_combo.findData(name)
        if index >= 0:
            self.measurement_profile_combo.setCurrentIndex(index)
        self._on_measurement_profile_choice_changed(self.measurement_profile_combo.currentIndex())

    def _selected_measurement_preset(self) -> MeasurementProfilePreset | None:
        """Return the chosen preset, or None when the choice is a custom path."""

        name = self.measurement_profile_combo.currentData()
        if name == _CUSTOM_PROFILE_CHOICE:
            return None
        for preset in self._measurement_presets:
            if preset.name == name:
                return preset
        return None

    def _on_measurement_profile_choice_changed(self, _index: int) -> None:
        self._apply_measurement_profile_choice()
        self._apply_measurement_minimum_nucleus_diameter_state()
        self._refresh_run_state()

    def _on_measurement_profile_path_edited(self, text: str) -> None:
        if self._selected_measurement_preset() is None:
            self._custom_profile_path_text = text
        self._refresh_run_state()

    def _apply_measurement_profile_choice(self) -> None:
        """Point the path field at the chosen preset.

        The path row is shown only for a custom profile: a preset resolves
        its own installed path, so an absolute path in a narrow field adds
        nothing a reader can use. The field is still written and read-only
        under a preset so it can never drift from the picker's label.
        """

        preset = self._selected_measurement_preset()
        if preset is None:
            self.measurement_profile_path_row.setVisible(True)
            self.measurement_profile_browse_button.setToolTip("Choose a measurements file.")
            with QSignalBlocker(self.measurement_profile_path_edit):
                self.measurement_profile_path_edit.setReadOnly(False)
                self.measurement_profile_path_edit.setText(self._custom_profile_path_text)
            return

        self.measurement_profile_path_row.setVisible(False)
        with QSignalBlocker(self.measurement_profile_path_edit):
            self.measurement_profile_path_edit.setReadOnly(False)
            self.measurement_profile_path_edit.setText(str(preset.source_path))
            self.measurement_profile_path_edit.setReadOnly(True)

    def _browse_measurement_profile(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Choose a measurements file",
            "",
            "YAML files (*.yaml *.yml)",
        )
        if path:
            self.measurement_profile_path_edit.setText(path)

    def _measurement_profile_path(self) -> Path | None:
        """Return the profile the run will measure with.

        A selected preset answers with its own installed path rather than
        the text field's contents, so the profile that runs cannot drift
        from the label the picker shows.
        """

        preset = self._selected_measurement_preset()
        if preset is not None:
            return preset.source_path
        text = self.measurement_profile_path_edit.text().strip()
        return None if not text else Path(text)

    def set_profile_path(self, path: str | Path) -> None:
        """Select the custom entry and point it at ``path``."""

        index = self.measurement_profile_combo.findData(_CUSTOM_PROFILE_CHOICE)
        if index >= 0:
            self.measurement_profile_combo.setCurrentIndex(index)
        self.measurement_profile_path_edit.setText(str(path))

    def _chosen_measurement_profile(self) -> MeasurementProfile | None:
        """The profile the picker currently names, or None when it names no readable file."""

        preset = self._selected_measurement_preset()
        if preset is not None:
            return preset.profile
        path = self._measurement_profile_path()
        if path is None or not path.is_file():
            return None
        try:
            return MeasurementProfile.read_yaml(path)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            return None

    # Minimum nucleus diameter ---------------------------------------

    def _measurement_minimum_nucleus_diameter_um(self) -> float | None:
        """Return the smallest-nucleus choice already owned by Find."""

        value = float(self.state.filter_params.nucleus_filter.min_diameter_um)
        return value if np.isfinite(value) and value > 0.0 else None

    def stated_minimum_nucleus_diameter_for_run(self) -> float | None:
        """The floor a run must supply when the profile states none.

        A profile that states its own minimum is authoritative and the run
        passes nothing (the contract refuses a second statement); otherwise
        Measure reuses Find's smallest-nucleus choice.
        """

        if self._measurement_profile_stated_minimum_um() is not None:
            return None
        return self._measurement_minimum_nucleus_diameter_um()

    def confluence_area_for_run(self) -> str | None:
        """The confluence area a run states, or None to keep the profile's.

        A profile that states its own confluence area is authoritative and
        the run passes nothing; otherwise a checked box asks for the
        objects below the minimum diameter to be left out. With no minimum
        to apply the box is disabled and not read: the run would count
        every nucleus pixel either way.
        """

        if self._measurement_profile_stated_confluence_area() is not None:
            return None
        checkbox = self.confluence_above_minimum_checkbox
        if checkbox.isEnabled() and checkbox.isChecked():
            return "nuclei_meeting_minimum_diameter"
        return None

    def excluded_edges_for_run(self) -> tuple[str, ...] | None:
        """The image edges a run leaves touching objects out at, or None.

        A profile that excludes edges itself is authoritative and the run
        passes nothing; otherwise the ticked edges, ``None`` when none is.
        """

        if self._measurement_profile_stated_excluded_edges():
            return None
        ticked = tuple(
            edge for edge, box in self.excluded_edge_checkboxes.items() if box.isChecked()
        )
        return ticked or None

    # Minimum cilium length --------------------------------------------

    def _on_measurement_minimum_cilium_length_changed(self, _value: float) -> None:
        self._apply_minimum_cilium_length_state()

    def minimum_cilium_length_for_run(self) -> float | None:
        """The minimum cilium length a run states, or None to keep the profile's.

        A profile that states its own minimum is authoritative and the run
        passes nothing; otherwise the value set here, ``None`` at zero, which
        counts every cilium.
        """

        if self._measurement_profile_stated_minimum_cilium_length_um() > 0.0:
            return None
        value = float(self.measurement_minimum_cilium_length_spin.value())
        return value if value > 0.0 else None

    def _measurement_profile_stated_minimum_cilium_length_um(self) -> float:
        profile = self._chosen_measurement_profile()
        return 0.0 if profile is None else profile.field_aggregator.minimum_cilium_length_um

    def _apply_minimum_cilium_length_state(self) -> None:
        """Show the profile's minimum cilium length read-only, or offer the choice."""

        explanation = (
            "Shorter cilia stay in the table but are not counted. "
            "Judged on the centerline length."
        )
        spin = self.measurement_minimum_cilium_length_spin
        stated = self._measurement_profile_stated_minimum_cilium_length_um()
        if stated > 0.0:
            _show_um_value(spin, stated)
            spin.setEnabled(False)
            spin.setToolTip(f"Set by the chosen measurements. {explanation}")
            self._minimum_cilium_length_set_by_profile = True
            return
        if self._minimum_cilium_length_set_by_profile:
            # The value was the previous profile's statement, not a choice.
            with QSignalBlocker(spin):
                spin.setValue(0.0)
            self._minimum_cilium_length_set_by_profile = False
        spin.setEnabled(True)
        spin.setToolTip(explanation)

    def _measurement_profile_stated_excluded_edges(self) -> tuple[str, ...]:
        profile = self._chosen_measurement_profile()
        return () if profile is None else profile.field_aggregator.excluded_edges

    def _apply_excluded_edges_state(self) -> None:
        """Show the profile's excluded edges read-only, or offer the choice."""

        stated = self._measurement_profile_stated_excluded_edges()
        boxes = self.excluded_edge_checkboxes
        if stated:
            for edge, box in boxes.items():
                with QSignalBlocker(box):
                    box.setChecked(edge in stated)
                box.setEnabled(False)
                box.setToolTip("Set by the chosen measurements.")
            self._excluded_edges_set_by_profile = True
            self.excluded_edges_hint.setText(EDGE_EXCLUSION_EXPLANATION)
            return
        if self._excluded_edges_set_by_profile:
            # The ticks were the previous profile's statement, not a choice.
            for box in boxes.values():
                with QSignalBlocker(box):
                    box.setChecked(False)
            self._excluded_edges_set_by_profile = False
        for box in boxes.values():
            box.setEnabled(True)
            # The line under the boxes says what a ticked edge does.
            box.setToolTip("")
        self.excluded_edges_hint.setText(EDGE_EXCLUSION_EXPLANATION)

    def _measurement_profile_stated_confluence_area(self) -> str | None:
        """The confluence area the selected profile states, when not the default."""

        profile = self._chosen_measurement_profile()
        if profile is None:
            return None
        stated = profile.field_aggregator.confluence_area
        return None if stated == "all_nucleus_foreground" else stated

    def _apply_confluence_area_state(self) -> None:
        """Show the profile's confluence area read-only, or offer the choice.

        A profile stating that confluence counts only nuclei meeting the
        minimum shows ticked and read-only while a minimum exists to apply
        (its own, or Find objects' smallest nucleus). With no minimum at all
        the box is unticked or left as it was and disabled, because the run
        then counts every nucleus pixel. Otherwise the choice is the user's.
        """

        checkbox = self.confluence_above_minimum_checkbox
        explanation = "Leave objects below the minimum nucleus diameter out of confluence."
        has_minimum = (
            self._measurement_profile_stated_minimum_um() is not None
            or self._measurement_minimum_nucleus_diameter_um() is not None
        )
        no_minimum = "Set the smallest nucleus in Find objects to use this."
        if self._measurement_profile_stated_confluence_area() is not None:
            with QSignalBlocker(checkbox):
                checkbox.setChecked(has_minimum)
            checkbox.setEnabled(False)
            checkbox.setToolTip(
                f"Set by the chosen measurements. {explanation}" if has_minimum else no_minimum
            )
            self._confluence_checked_by_profile = True
            return
        if self._confluence_checked_by_profile:
            # The tick was the previous profile's statement, not a choice.
            with QSignalBlocker(checkbox):
                checkbox.setChecked(False)
            self._confluence_checked_by_profile = False
        checkbox.setEnabled(has_minimum)
        checkbox.setToolTip(explanation if has_minimum else no_minimum)

    def _measurement_profile_stated_minimum_um(self) -> float | None:
        """Return the minimum the selected profile states, if it states one."""

        profile = self._chosen_measurement_profile()
        return None if profile is None else profile.field_aggregator.minimum_nucleus_diameter_um

    def _apply_measurement_minimum_nucleus_diameter_state(self) -> None:
        """Show the minimum from the profile or the Find surface, and where it comes from.

        When the profile states a minimum, that statement is authoritative.
        Otherwise the row shows Find's existing choice, so Measure never asks
        for it again. Either way it is read here, not set here.
        """

        label = self.measurement_minimum_nucleus_diameter_value
        stated = self._measurement_profile_stated_minimum_um()
        if stated is not None:
            preset = self._selected_measurement_preset()
            source = "measurements file" if preset is None else preset.title
            label.setText(f"{float(stated):.2f} µm ({source})")
            label.setToolTip("Set by the chosen measurements.")
            return
        find_minimum = self._measurement_minimum_nucleus_diameter_um()
        if find_minimum is None:
            label.setText("Not set")
            label.setToolTip("Set the smallest nucleus in Find objects.")
            return
        label.setText(f"{find_minimum:.2f} µm (Find objects)")
        label.setToolTip("Set as the smallest nucleus in Find objects.")

    # Output directory ------------------------------------------------

    def _refresh_output_readout(self) -> None:
        text = self.measurement_output_dir_edit.text().strip()
        # With no folder named, both Measure buttons are disabled and say on
        # hover that a folder is needed.
        self.measurement_output_readout.setText(
            breakable(_short_location(output_dir_display(text))) if text else "Not chosen"
        )
        self.measurement_output_readout.setToolTip(text)

    def _browse_measurement_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "Choose results folder",
        )
        if path:
            self._output_dir_is_automatic = False
            self.measurement_output_dir_edit.setText(path)

    def _measurement_output_dir(self) -> Path | None:
        text = self.measurement_output_dir_edit.text().strip()
        return None if not text else Path(text)

    def set_output_dir(self, path: str | Path) -> None:
        self._output_dir_is_automatic = False
        self._automatic_context_key = None
        self.measurement_output_dir_edit.setText(str(path))

    def _automatic_output_context(self) -> tuple[str, str] | None:
        folder = self._folder_provider()
        metadata_store = getattr(folder, "metadata_store", None)
        source_folder = getattr(folder, "source_folder", None)
        if metadata_store is not None and source_folder is not None:
            try:
                experiment_id = metadata_store.read().experiment_id
            except (OSError, TypeError, ValueError, yaml.YAMLError):
                return None
            # A folder's output is named after its run, so the folder a
            # person finds on disk carries the name they gave the run; a
            # rename names the next output afresh.
            subject_name = getattr(folder, "name", None) or Path(source_folder).name
            if experiment_id and subject_name:
                return f"experiment:{experiment_id}:{subject_name}", subject_name
        sample_id = self._sample_loader_export.current_sample_id().strip()
        if not sample_id:
            return None
        return f"sample:{sample_id}", safe_sample_dir_name(sample_id)

    def set_automatic_measurement_output_root(self, root: str | Path) -> None:
        """Name the output folders this section chooses on its own under ``root`` from now on.

        Called when the workspace folder or the measurements folder is changed
        in Settings. The output folder shown is named afresh under the new
        root, unless the user chose a folder themselves.
        """

        self._automatic_measurement_output_root = Path(root)
        self._reseed_automatic_output_dir(force=True)

    def on_run_renamed(self) -> None:
        """Name the next automatic output folder after the run's new name.

        A folder the person chose themselves is kept as it is.
        """

        self._reseed_automatic_output_dir()

    def _reseed_automatic_output_dir(self, *, force: bool = False) -> None:
        if not self._output_dir_is_automatic:
            return
        root = self._automatic_measurement_output_root
        context = self._automatic_output_context()
        if root is None or context is None:
            return
        context_key, subject_name = context
        if (
            not force
            and context_key == self._automatic_context_key
            and self.measurement_output_dir_edit.text().strip()
        ):
            return
        output_dir = automatic_measurement_run_dir_for(root, subject_name)
        self._automatic_context_key = context_key
        with QSignalBlocker(self.measurement_output_dir_edit):
            self.measurement_output_dir_edit.setText(str(output_dir))
        self._refresh_output_readout()
        # Both Measure buttons are held back while no output folder is
        # named, so naming one here has to bring them up to date; the text
        # was set with its signal blocked.
        self._refresh_run_state()

    # Live image and channel -----------------------------------------

    def _current_image_array(self) -> np.ndarray | None:
        """Assemble the live channels into a single ``(C, Y, X)`` array.

        Reads the per-channel image layers the loader populated, in their
        loaded order. This is display-layer marshaling (turning napari
        layers into the array the core measures), not a scientific
        computation, so it stays in the shell.
        """

        layers = tuple(self.state.image_layers or ())
        if not layers and self.state.image_layer is not None:
            layers = (self.state.image_layer,)
        if not layers:
            return None
        arrays = [np.asarray(layer.data) for layer in layers]
        if len(arrays) == 1 and arrays[0].ndim == 3:
            return arrays[0]
        return np.stack(arrays, axis=0)

    def _resolve_image_channel_index(self) -> int:
        """Return the channel the measurement reads, from the real bindings.

        A single-channel image has one unambiguous channel. A multi-channel
        image reads the channel the cilium model reads, settled from the
        declared stains and a named channel by the same rule the package
        path asks, so the surface never silently defaults intensity to
        channel zero. An image whose stains settle no channel raises with
        the sentence saying what settles it, and the run gate reports it
        before any click.
        """

        image = self._current_image_array()
        if image is None:
            raise InputRefusal("Open an image before measuring.")
        image = np.asarray(image)
        if image.ndim != 3:
            raise ValueError(f"sample image must have shape (C, Y, X), got {image.shape}")
        if image.shape[0] == 1:
            return 0
        resolved = self.state.cilium_model_channel()
        refusal = cilium_model_channel_refusal(resolved)
        if refusal is not None:
            raise InputRefusal(refusal)
        index = resolved.assignment.index
        if not 0 <= index < image.shape[0]:
            raise InputRefusal(
                "The cilium channel is not open on the canvas; reopen the image on the "
                "Load images tab."
            )
        return index

    # Run state -------------------------------------------------------

    def _profile_gate_issue(
        self,
        profile_path: Path,
        *,
        requires_minimum_nucleus_diameter: bool | None = None,
    ) -> str | None:
        """Report a blocker only the resolved profile reveals, or None.

        Two conditions the core enforces at run time are invisible until the
        profile is read, so without this check the button enables and the run
        fails mid-work. A fixture-only path provider cannot measure live masks
        at all, and counting nuclei needs a minimum nucleus diameter from
        either the control or the profile itself. Surfacing both here keeps
        them on the disabled button's tooltip before any click.

        A selected preset is already loaded, so its profile is used directly;
        a custom profile is read from disk. Any read or validation failure of
        a custom profile is itself a blocker, reported as the reason rather
        than allowed to raise into the calling slot.
        """

        from ciliascope.measurement.path_provider import profile_uses_fixture

        preset = self._selected_measurement_preset()
        if preset is not None:
            profile = preset.profile
        else:
            from ciliascope.measurement.profile_reading import (
                MeasurementProfileUnusable,
                read_measurement_profile,
            )

            try:
                # Named by its file name: a full path overruns the dock.
                profile = read_measurement_profile(profile_path, label=profile_path.name)
            except MeasurementProfileUnusable as exc:
                return exc.sentence[:1].upper() + exc.sentence[1:]

        if profile_uses_fixture(profile):
            return "This file cannot measure drawn masks; choose another."

        if requires_minimum_nucleus_diameter is None:
            requires_minimum_nucleus_diameter = bool(
                self.state.layers.nucleus_mask_layer is not None
                and self.state.nucleus_label_ids()
            )
        if requires_minimum_nucleus_diameter:
            effective_minimum = self._measurement_minimum_nucleus_diameter_um()
            if effective_minimum is None:
                effective_minimum = profile.field_aggregator.minimum_nucleus_diameter_um
            if effective_minimum is None:
                return _NUCLEUS_MINIMUM_UNSET
        return None

    def _run_issue(self) -> str | None:
        """Return why the run cannot start, or None when it can.

        Every blocker is reported here so it is visible on the disabled
        button's tooltip before any click, never surfaced mid-run after the
        button already reported work as started.
        """

        return self._run_blocker()[0]

    def _run_blocker(self) -> tuple[str | None, tuple[str, str] | None]:
        """Why the run cannot start, and the one tab that fixes it, if one does.

        The tab is given as its routing key and the name the rail shows. A
        blocker with more than one way out, or one fixed on this tab, names
        no tab.
        """

        if self._run_controller.is_running():
            return None, None
        if self._folder_run_is_running():
            return "Wait until finding or measuring in every image is done.", None
        enabled, reason = self.activation_state()
        if not enabled:
            return reason, None
        if self._current_image_array() is None:
            return "Open an image before measuring.", _LOAD_TAB
        if self._sample_loader_export.current_pixel_size_um_exact() is None:
            return f"{pixel_size_requirement()} on the Load images tab.", _LOAD_TAB
        if not self._sample_loader_export.current_sample_id().strip():
            return "Name this image on the Load images tab.", _LOAD_TAB
        if not self._sample_loader_export.current_annotator().strip():
            # A live measurement's masks carry no model provenance, so the
            # annotator is the only record of who produced them. The core
            # payload validator refuses an absent annotator in that case; the
            # gate reports it on the disabled button before the click rather
            # than letting the run start and fail mid-work.
            return "Enter your name in Settings.", _SETTINGS_TAB
        # The basal-body records travel with the masks into the measured
        # sample, whose contract refuses a centrosome-channel suggestion on an
        # image that no longer names the channel it was read from; the Save
        # tab holds the image back for the same reason.
        if centrosome_suggestions_lack_a_centrosome_channel(
            self.state.basal_body.annotations.values(), self.state.channel_marker_ids
        ):
            return (
                "Centrosome channel missing: name it on the Load images tab, or "
                "use Discard suggestions in Masks › Basal bodies.",
                None,
            )
        profile_issue = self._measurement_profile_issue()
        if profile_issue is not None:
            return profile_issue, (_FIND_TAB if profile_issue == _NUCLEUS_MINIMUM_UNSET else None)
        output_issue = measurement_output_directory_issue(
            self._measurement_output_dir()
        )
        if output_issue is not None:
            return output_issue, None
        try:
            self._resolve_image_channel_index()
        except ValueError as exc:
            return refusal_or_failure("Finding the cilium channel", exc), None
        return None, None

    def _measurement_profile_issue(
        self,
        *,
        requires_minimum_nucleus_diameter: bool | None = None,
    ) -> str | None:
        """Return any selected-profile blocker shared by both run scopes."""

        profile_path = self._measurement_profile_path()
        if profile_path is None:
            return "Choose the measurements."
        if not profile_path.exists():
            return "The measurements file was not found."
        if not profile_path.is_file():
            return "Choose a measurements file, not a folder."
        return self._profile_gate_issue(
            profile_path,
            requires_minimum_nucleus_diameter=requires_minimum_nucleus_diameter,
        )

    def folder_measurement_profile_issue(self) -> str | None:
        """Validate the profile against the packages Measure all will read."""

        folder = self._folder_provider()
        store = getattr(folder, "store", None)
        requires_minimum = bool(
            store is not None and fields_require_minimum_nucleus_diameter(store)
        )
        return self._measurement_profile_issue(
            requires_minimum_nucleus_diameter=requires_minimum
        )

    def landing_buttons(self) -> tuple[QPushButton, ...]:
        """The doors shown when this image has no masks to measure."""

        return (self.draw_masks_button, self.find_objects_button)

    def _route(self, key: str) -> None:
        if self._open_surface is not None:
            self._open_surface(key)

    def _on_run_blocker_route_clicked(self) -> None:
        if self._run_blocker_route_key is not None:
            self._route(self._run_blocker_route_key)

    def _on_stop_folder_run(self) -> None:
        if self._stop_folder_run is not None:
            # The folder measurement finishes the image it is on, then stops.
            self._stop_folder_run()

    def _on_next_step(self, key: str) -> None:
        if self._open_surface is not None:
            self._open_surface(key)

    def _on_measure_all_clicked(self) -> None:
        # Re-evaluate at dispatch time rather than trusting a possibly stale
        # enabled state. A live image measurement may have claimed this same
        # canonical output directory since the last UI refresh.
        self._refresh_measure_all_state()
        if not self.measure_all_button.isEnabled():
            return
        concerns = self._calibration_concerns()
        if concerns and not self._ask_acknowledge_calibration(concerns):
            return
        output_dir = self._measurement_output_dir()
        if self._measure_folder is not None and output_dir is not None:
            self._measure_folder(output_dir)
        self._refresh_run_state()

    def _calibration_concerns(self) -> list[str]:
        """Measured images a folder run should not pool without asking."""

        folder = self._folder_provider()
        store = getattr(folder, "store", None)
        if store is None:
            return []
        measured_statuses = tuple(status for status in store.statuses() if status.has_package)
        if len(measured_statuses) <= 1:
            return []
        return calibration_concerns(measured_statuses)

    def _ask_acknowledge_calibration(self, names: list[str]) -> bool:
        """Ask whether to pool images whose calibration was entered or differs."""

        return (
            calibration_warning_box(self, names).exec_()
            == QMessageBox.StandardButton.Yes
        )

    def show_folder_results(self, run_dir: str | Path) -> None:
        """Render a folder attempt's exact terminal receipt and any tables.

        The result line counts what the run did: the images measured out of
        the folder, and the images left out by why, never by name; the names
        are in the list Which images… opens and in the folder table. Its
        colour follows what went wrong: images that failed are a warning, a
        run stopped by the person or one whose only unmeasured images had no
        masks is neutral, and a run that measured every image is a success
        however many single cilia it could not measure.
        """

        run_dir = Path(run_dir)
        # The replicate each field belongs to, named with its condition, over
        # which the clipping notice judges ratios; a field given none is
        # judged on its own.
        replicate_of: dict[str, str] = {}
        try:
            experiment = ExperimentMetadataStore(run_dir).read()
            self._folder_result_experiment_id = experiment.experiment_id
            replicate_of = replicate_labels(experiment.images)
        except (OSError, TypeError, ValueError, yaml.YAMLError):
            self._folder_result_experiment_id = None
        self._forget_unmeasured_images()

        try:
            terminal_status, _ = load_measurement_run_terminal(run_dir)
        except MeasurementResultsUnavailable as error:
            self.measurement_results_panel.invalidate_results(
                user_facing_failure("Reading the measurement record", error)
            )
            self.measurement_result_block.show_error(
                title="Couldn't read this result",
                body="",
                open_folder_path=run_dir,
            )
            # The folder is named on hover, as for every other outcome.
            self.measurement_result_block.title_label.setToolTip(str(run_dir))
            self.measurement_result_block.open_folder_button.setToolTip(
                f"Open {run_dir}"
            )
            self.measurement_notices_block.clear()
            self._reseed_automatic_output_dir(force=True)
            self._refresh_run_state()
            self._scroll_page_to_results()
            return

        # Why the run stopped, when it did: the record's plain sentence. The
        # exception the record holds beside it stays in the record; it is
        # not shown.
        stop_sentence, _stop_detail = measurement_run_stop(run_dir)
        folder = self._folder_provider()
        store = getattr(folder, "store", None)
        labels = row_labels(store.statuses()) if store is not None else {}
        if terminal_status in {"complete", "partial"}:
            self.measurement_results_panel.show_run(run_dir, row_labels=labels)
        else:
            self.measurement_results_panel.invalidate_results(
                "No table is shown for a run that did not finish."
            )

        result = self.measurement_results_panel.current_result()
        failed_objects = 0 if result is None else failed_object_count(result)
        objects_sentence = ""
        if failed_objects:
            noun = "cilium" if failed_objects == 1 else "cilia"
            objects_sentence = (
                f"{failed_objects} {noun} could not be measured (marked in the table)."
            )
        coverage = load_run_record_coverage(run_dir)
        block = self.measurement_result_block
        if terminal_status == "complete":
            measured = (
                coverage.measured_count
                if coverage is not None
                else (0 if result is None else len(result.field_summaries))
            )
            block.show_success(
                title=f"Measured {measured} {'image' if measured == 1 else 'images'}",
                body=objects_sentence,
                open_folder_path=run_dir,
            )
        elif terminal_status == "partial":
            unmeasured = () if coverage is None else coverage.unmeasured
            title = (
                f"Measured {coverage.images_text}"
                if coverage is not None
                else "Measured some of the images"
            )
            body = " ".join(
                part for part in (unmeasured_counts_text(unmeasured), objects_sentence) if part
            )
            if measurement_problem_message_for_coverage(terminal_status, coverage) is None:
                # Every image left out had nothing to measure: the run did
                # all it could, and measuring again would leave them out again.
                block.show_success(title=title, body=body, open_folder_path=run_dir)
                set_status_tier(block.title_label, "neutral")
            else:
                block.show_warning(title=title, body=body, open_folder_path=run_dir)
            self._remember_unmeasured_images(unmeasured, labels)
        elif terminal_status == "cancelled":
            title = (
                f"Stopped at {coverage.measured_count} of {coverage.planned_count} images"
                if coverage is not None
                else "Measurement stopped"
            )
            block.show_warning(title=title, body="", open_folder_path=run_dir)
            # The person stopped it; nothing went wrong.
            set_status_tier(block.title_label, "neutral")
        else:
            # A record of a run that stopped part way holds a plain sentence
            # saying why; the exception itself stays in the record.
            block.show_error(
                title="Measurement failed",
                body=stop_sentence or "",
                open_folder_path=run_dir,
            )
        # The folder path itself stays out of the sentence: an unbreakable
        # path token forces the panel past the dock width. It lives on the
        # Open folder button and on hover, after the plain reason if any.
        self.measurement_notices_block.show_notices(
            (
                *(folder_notice_sentence(notice) for notice in read_run_record_notices(run_dir)),
                *clipping_notices(
                    self.measurement_results_panel.current_result(),
                    self.state.marker_library(),
                    replicate_of=replicate_of,
                ),
            )
        )
        hover = str(run_dir) if not stop_sentence else f"{stop_sentence}\n{run_dir}"
        block.title_label.setToolTip(hover)
        block.body_label.setToolTip(hover)
        block.open_folder_button.setToolTip(f"Open {run_dir}")
        self._reseed_automatic_output_dir(force=True)
        self._refresh_run_state()
        self._scroll_page_to_results()

    def _remember_unmeasured_images(
        self, unmeasured: tuple[UnmeasuredField, ...], labels: dict[str, str]
    ) -> None:
        self._unmeasured_images = tuple(unmeasured)
        self._unmeasured_image_labels = dict(labels)
        self.unmeasured_images_button.setVisible(bool(unmeasured))

    def _forget_unmeasured_images(self) -> None:
        self._unmeasured_images = ()
        self._unmeasured_image_labels = {}
        self.unmeasured_images_button.setVisible(False)

    def _show_unmeasured_images(self) -> None:
        """Open the list of every image the last folder run left out, with why."""

        if not self._unmeasured_images:
            return
        if self.unmeasured_images_dialog is not None:
            self.unmeasured_images_dialog.deleteLater()
        dialog = UnmeasuredImagesDialog(
            self._unmeasured_images,
            self._unmeasured_image_labels,
            parent=self,
            open_image=self._open_image,
        )
        self.unmeasured_images_dialog = dialog
        dialog.open()

    def _scroll_page_to_results(self) -> None:
        """Bring the top of the page, where a run's result leads, into view.

        Measure is clicked at the foot of the setup, so a page left scrolled
        there would leave the result above the view.
        """

        widget = self.parentWidget()
        while widget is not None and not isinstance(widget, QScrollArea):
            widget = widget.parentWidget()
        if widget is not None:
            widget.verticalScrollBar().setValue(0)

    def _refresh_measure_all_state(self) -> None:
        folder = self._folder_provider()
        count = int(getattr(folder, "field_count", 0) or 0) if folder is not None else 0
        store = getattr(folder, "store", None)
        with_masks = len(fields_ready_to_measure(store)) if store is not None else count
        # The button promises what a click measures: the images with masks.
        # The others are left out of the run, not failed by it.
        if not count:
            label = "Measure all images"
        elif count == 1:
            label = "Measure 1 image"
        elif with_masks == 0 or with_masks >= count:
            label = f"Measure all {count} images"
        else:
            label = f"Measure {with_masks} {'image' if with_masks == 1 else 'images'} with masks"
        self.measure_all_button.setText(label)
        ok, reason = self._measure_folder_availability()
        profile_issue = self.folder_measurement_profile_issue()
        output_issue = measurement_output_directory_issue(
            self._measurement_output_dir()
        )
        ok = bool(
            ok
            and profile_issue is None
            and output_issue is None
            and self._measure_folder is not None
        )
        if self._folder_run_is_running() and reason is not None:
            # The running folder worker has already populated its claimed
            # destination, so the ordinary empty-directory check also fails.
            # Busy ownership is the actionable reason until that worker
            # settles.
            blocker = reason
        else:
            blocker = (
                output_issue
                or reason
                or profile_issue
                or "Can't measure all images."
            )
        self.measure_all_button.setEnabled(ok)
        if not ok:
            tooltip = active_voice_hint("measure every image in the run", blocker)
        elif 0 < with_masks < count:
            without = count - with_masks
            tooltip = f"{without} {'image has' if without == 1 else 'images have'} no masks yet."
        else:
            tooltip = ""
        self.measure_all_button.setToolTip(tooltip)

    def _refresh_measured_stains_tooltip(self) -> None:
        """Say on the Measurements picker which stains it measures in each cilium.

        Read from the chosen measurements and the open image's channels
        together, so it names only stains the run will write a column for.
        """

        from ciliascope.measurement.signal_roles import (
            markers_measured_within_mask,
            markers_profiled_along_cilium,
        )

        combo = self.measurement_profile_combo
        channels = self.state.channels
        profile = self._chosen_measurement_profile()
        if channels is None or not channels.assignments or profile is None:
            combo.setToolTip("")
            return
        if self.state.cilium_model_channel().reason == "named_channel_not_cilium_stain":
            # The run is held back with the sentence saying why; no stain is
            # measured on a channel the model cannot read.
            combo.setToolTip("")
            return
        library = self.state.marker_library()
        named = self.state.spec_overrides.cilium_bootstrap_channel_index
        try:
            along = markers_profiled_along_cilium(
                profile, channels, marker_library=library, named_channel_index=named
            )
            within = markers_measured_within_mask(
                profile, channels, marker_library=library, named_channel_index=named
            )
        except MeasurementRuntimeError as exc:
            combo.setToolTip(refusal_or_failure("Reading which stains are measured", exc))
            return

        def names(marker_ids) -> str:
            # A marker the library does not know is shown by its id as written.
            shown = []
            for marker_id in marker_ids:
                entry = library.get(marker_id)
                shown.append(marker_id if entry is None else entry.display_name)
            return some_names(shown, shown=TOOLTIP_NAMES_SHOWN)

        if not along and not within:
            combo.setToolTip("Measures no stain intensity in cilia.")
        elif tuple(along) == tuple(within):
            combo.setToolTip(f"Stains measured over and along each cilium: {names(within)}.")
        elif not along:
            combo.setToolTip(f"Stains measured over each cilium: {names(within)}.")
        elif not within:
            combo.setToolTip(f"Stains profiled along each cilium: {names(along)}.")
        else:
            combo.setToolTip(
                f"Stains measured over each cilium: {names(within)}.\n"
                f"Stains profiled along each cilium: {names(along)}."
            )

    def _refresh_run_state(self) -> None:
        self._apply_measurement_minimum_nucleus_diameter_state()
        self._apply_confluence_area_state()
        self._apply_minimum_cilium_length_state()
        self._apply_excluded_edges_state()
        self._refresh_measure_all_state()
        self._refresh_measured_stains_tooltip()
        has_masks, _mask_reason = self.activation_state()
        # With no masks in this image, the two ways to make some take the
        # place of Measure this image, and Measure all is the page's one
        # primary action; every other reason a button is disabled is in its
        # tooltip.
        self.landing_row.setVisible(not has_masks)
        self.run_button.setVisible(has_masks)
        measure_all_role = "secondary" if has_masks else "primary"
        if self.measure_all_button.property("role") != measure_all_role:
            set_button_role(self.measure_all_button, measure_all_role)
        if self._run_controller.is_running():
            self.run_button.setEnabled(False)
            self.run_button.setToolTip("Measuring this image…")
            self._show_run_blocker_route(None)
            return
        issue, route = self._run_blocker()
        self.run_button.setEnabled(issue is None)
        self.run_button.setToolTip(
            active_voice_hint("measure this image's masks", issue)
            if issue is not None
            else ""
        )
        self._show_run_blocker_route(route if has_masks else None)
        # The status line above the buttons belongs to the run: the
        # controller writes progress and the outcome there. A refresh clears
        # it, except the one that follows a run settling, so an outcome stays
        # until something changes.
        if not self._keep_run_outcome_on_status_line:
            self.measurement_status_label.setText("")

    def _show_run_blocker_route(self, route: tuple[str, str] | None) -> None:
        """Offer the one tab that clears what holds Measure this image back."""

        button = self.run_blocker_route_button
        if route is None:
            self._run_blocker_route_key = None
            button.setVisible(False)
            return
        key, title = route
        self._run_blocker_route_key = key
        button.setText(f"Go to {title}")
        button.setToolTip(self.run_button.toolTip())
        button.setVisible(True)

    def refresh_find_settings(self) -> None:
        """Refresh values Measure reuses from the Find surface."""

        self._refresh_run_state()

    def _build_live_measurement_request(self) -> LiveMeasurementRequest:
        """Snapshot the live layers and identity into a plain request.

        Called on the UI thread by the controller before the worker starts,
        so the worker receives arrays and values rather than live layers.
        The empty-optional identity fields collapse to ``None`` rather than
        an empty string, so each identity value is either real or absent.

        Every array is copied here, not merely made contiguous:
        ``np.ascontiguousarray`` returns the same object when its input is
        already C-contiguous, which a napari layer buffer normally is, so it
        would leave the request holding live references the user can paint
        over while the worker reads them on another thread. A torn read like
        that silently corrupts the measurement, so each array is snapshotted
        into a fresh C-contiguous copy on this thread instead.
        """

        image = self._current_image_array()
        assert image is not None  # the run gate refuses a missing image
        cilium_mask = self._current_cilium_mask_array()
        assert cilium_mask is not None  # the activation gate refuses no mask
        nucleus_mask = self._current_nucleus_mask_array()
        profile_path = self._measurement_profile_path()
        assert profile_path is not None  # the run gate refuses no profile
        output_dir = self._measurement_output_dir()
        assert output_dir is not None  # the run gate refuses no output dir
        pixel_size = self._sample_loader_export.current_pixel_size_um_exact()
        assert pixel_size is not None  # the run gate refuses no pixel size
        annotator = self._sample_loader_export.current_annotator().strip()
        slide_id = self._sample_loader_export.current_slide_id().strip()
        identity_slots = self._sample_loader_export.top_level_metadata_export_slots()

        def identity_source(field_name: str):
            slot = identity_slots.get(field_name)
            return None if slot is None else slot.source

        return LiveMeasurementRequest(
            image=np.array(image, copy=True, order="C"),
            cilium_instance_mask=np.array(cilium_mask, copy=True, order="C"),
            nucleus_mask=(
                None if nucleus_mask is None else np.array(nucleus_mask, copy=True, order="C")
            ),
            pixel_size_um=float(pixel_size),
            pixel_size_um_source=self._sample_loader_export.current_pixel_size_um_source(),
            sample_id=self._sample_loader_export.current_sample_id().strip(),
            sample_id_source=identity_source("sample_id"),
            annotator=annotator or None,
            annotator_source=identity_source("annotator") if annotator else None,
            slide_id=slide_id or None,
            slide_id_source=identity_source("slide_id") if slide_id else None,
            profile_path=profile_path,
            minimum_nucleus_diameter_um=self.stated_minimum_nucleus_diameter_for_run(),
            confluence_area=self.confluence_area_for_run(),
            excluded_edges=self.excluded_edges_for_run(),
            minimum_cilium_length_um=self.minimum_cilium_length_for_run(),
            image_channel_index=self._resolve_image_channel_index(),
            output_dir=output_dir,
            channels=self.state.channels,
            named_cilium_channel_index=self.state.spec_overrides.cilium_bootstrap_channel_index,
            marker_entries=tuple(self.state.marker_entries),
            pixel_size_um_cross_checked_sources=self.state.pixel_size.cross_checked_sources,
            pixel_size_um_cross_checked_stated_um_per_px=(
                self.state.pixel_size.cross_checked_stated_um_per_px
            ),
            pixel_size_um_stated_by_channel=self.state.pixel_size.stated_by_channel,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                self.state.pixel_size.drift_warning_um_per_px
            ),
            basal_body_annotations=tuple(self.state.basal_body.annotations.values()),
            parent_links=tuple(self.state.link.links.values()),
        )

    def _on_run_clicked(self) -> None:
        if self._run_issue() is not None:
            self._refresh_run_state()
            return
        output_dir = self._measurement_output_dir()
        assert output_dir is not None
        try:
            prepare_empty_measurement_output_directory(output_dir)
        except (OSError, ValueError) as error:
            # Refreshed first: a refresh clears the status line, and this
            # failure is the outcome of the click.
            self._refresh_run_state()
            self.measurement_status_label.setText(
                user_facing_failure("Preparing the results folder", error)
            )
            return
        # Capture the mask-mutation revision and the sample the run is about
        # to measure, so a completed run records freshness for these masks on
        # this sample, not for whatever the user paints while the worker
        # runs, and not for a different sample they switch to before the run
        # settles.
        self._pending_measurement_revision = (
            self._measurement_freshness_revision()
            if self._measurement_freshness_revision is not None
            else None
        )
        self._pending_measurement_sample_id = self.state.identity.sample_id
        self._pending_measurement_signature = self._measurement_mask_signature()
        self._run_controller.run()
        if self._run_controller.is_running():
            self.measurement_busy_changed.emit(True)
        self._refresh_run_state()

    def _measurement_mask_signature(self) -> str | None:
        if self._measurement_mask_signature_source is None:
            return None
        return self._measurement_mask_signature_source()

    def _on_run_succeeded(self) -> bool:
        current_revision = (
            self._measurement_freshness_revision()
            if self._measurement_freshness_revision is not None
            else self._pending_measurement_revision
        )
        result_is_current = (
            self._pending_measurement_sample_id == self.state.identity.sample_id
            and current_revision == self._pending_measurement_revision
            and self._measurement_mask_signature() == self._pending_measurement_signature
        )
        if not result_is_current:
            self.invalidate_live_results()
            self.measurement_status_label.setText("Masks changed while measuring. Measure again.")
            return False
        # The controller renders this successful live result immediately after
        # this callback. It is sample-owned, so discard any folder ownership
        # left by an earlier Measure-all receipt before navigation can inspect it.
        self._folder_result_experiment_id = None
        self._forget_unmeasured_images()
        if (
            self._note_measurement_recorded is not None
            and self._pending_measurement_revision is not None
        ):
            self._note_measurement_recorded(
                self._pending_measurement_sample_id,
                self._pending_measurement_revision,
                self._pending_measurement_signature,
            )
        self._reseed_automatic_output_dir(force=True)
        return True

    # Row <-> canvas link -------------------------------------------------

    def _anchor_cilium_from_row(self, cilium_id: int) -> None:
        """Center on and select the cilium a results-table row names."""

        if self.viewer is None or self.state.layers.mask_layer is None:
            return
        if not self.measurement_results_panel.link_enabled():
            return
        anchor = cilium_anchor_for_state(self.state, int(cilium_id))
        if anchor is None:
            return
        centroid, seed_yx = anchor
        self.viewer.camera.center = centroid
        self.state.selection.select_cilium_for_review(int(cilium_id), seed_yx=seed_yx)
        self.selection_changed.emit()

    def _on_selected_ids_changed(self, selected_ids: tuple[int, ...]) -> None:
        """Mirror a canvas selection into the results table row highlight."""

        if not selected_ids:
            return
        self.measurement_results_panel.highlight_row_for_label(int(selected_ids[0]))

    def _on_live_results_rendered(self) -> None:
        self._refresh_link_guard()
        self._scroll_page_to_results()

    def _refresh_link_guard(self) -> None:
        """Enable the row/canvas link only when the shown results match the live masks.

        The loaded bundle carries the sample id and cilium-mask digest it was
        measured on; if the live cilium mask changed before the success signal
        settled, a row could anchor to a cilium that no longer holds that
        label, so the link is disabled. Later mutation events remove the stale
        table through :meth:`invalidate_live_results`.
        """

        panel = self.measurement_results_panel
        result = panel.current_result()
        if result is None:
            return
        mask = self._current_cilium_mask_array()
        if mask is None:
            panel.set_link_enabled(False)
            return
        sample_id = self._sample_loader_export.current_sample_id().strip()
        matched = results_match_live(
            result, sample_id=sample_id, mask_sha256=hash_sample_array(mask)
        )
        panel.set_link_enabled(matched)

    def invalidate_live_results(
        self,
        reason: str = "Masks changed. Measure again.",
    ) -> None:
        """Remove a result that no longer describes the live sample context."""

        removed = self.measurement_results_panel.invalidate_results(reason)
        if removed:
            self.measurement_result_block.dismiss()
            self.measurement_notices_block.clear()
            self._forget_unmeasured_images()

    def on_sample_context_changed(self) -> None:
        """Drop a single-image result while retaining this cohort's folder table."""

        self._reseed_automatic_output_dir()
        result = self.measurement_results_panel.current_result()
        folder = self._folder_provider()
        if self._folder_result_experiment_id is not None:
            metadata_store = getattr(folder, "metadata_store", None)
            current_experiment_id: str | None = None
            try:
                if metadata_store is not None:
                    current_experiment_id = metadata_store.read().experiment_id
            except (OSError, TypeError, ValueError, yaml.YAMLError):
                current_experiment_id = None
            if current_experiment_id == self._folder_result_experiment_id:
                if result is not None:
                    # The rows of a run span several images, so none
                    # anchors to a cilium on the canvas.
                    self.measurement_results_panel.set_link_enabled(False)
                return
            if result is not None:
                self.measurement_results_panel.invalidate_results(
                    "These results were for another run."
                )
            self.measurement_result_block.dismiss()
            self.measurement_notices_block.clear()
            self._forget_unmeasured_images()
            self._folder_result_experiment_id = None
            return
        if result is None:
            return
        self.invalidate_live_results("These results were for another image.")

    def active_measurement_thread(self):
        """Return the live worker thread or ``None`` when idle.

        The dock's close handler folds this into the same wait-and-orphan
        grace as the inference workers so widget teardown never destroys a
        QThread mid-measurement.
        """

        return self._run_controller.active_measurement_thread()

    def is_measurement_running(self) -> bool:
        """Return whether the current-image measurement worker is active."""

        return self._run_controller.is_running()

    def _on_measurement_finished(self) -> None:
        self.measurement_busy_changed.emit(False)
        # Refresh the button state without blanking the controller's
        # just-written run receipt on the status line.
        self._keep_run_outcome_on_status_line = True
        try:
            self._refresh_run_state()
        finally:
            self._keep_run_outcome_on_status_line = False
        self.measurement_finished.emit()


__all__ = ["MeasureSection"]
