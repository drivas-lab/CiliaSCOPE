"""Corpus tab of the Workbench."""

from __future__ import annotations

import logging
import weakref
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

from qtpy.compat import isalive
from qtpy.QtCore import QEvent, Qt, QTimer, QUrl, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.provenance import named_source_lab
from ciliascope.contracts.cohort_state import (
    ANNOTATOR_NOT_RECORDED,
    COHORT_SAMPLE_COLUMNS,
    GROUP_BY_VALUES,
    STATE_FILTER_VALUES,
    CohortSampleRow,
    CohortTableState,
)
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.finalization import (
    build_annotated_data_folder,
    create_annotated_data_zip,
    package_is_finalized,
)
from ciliascope.finalization.finalized_packages import finalized_package_verdict
from ciliascope.io.package.finalization_records import FinalizedPackagePixelSizeOutOfRange
from ciliascope.finalization.annotated_data import (
    annotated_data_destination_issue,
    annotated_data_zip_destination_issue,
    target_annotated_data_root,
)
from ciliascope.datasets.package_batch_ops import (
    BatchOpResult,
    BatchOpsDispatcher,
)
from ciliascope.io.package.finalization_records import FinalizedPackageValidationError
from ciliascope.io.package.reader import load_sample_package
from ciliascope.io.package.sample_provenance import sample_provenance_summary
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope_napari.shared.status.names_list import ShowListButton, reasons_sentence
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_status_tier,
    style_section_group,
)
from ciliascope.state.corpus_selection import CorpusSelection
from ciliascope.state.session import (
    ANNOTATED_DATA_DATASET_ID,
    SAMPLE_PACKAGE_DATASET_ID,
    CiliaSCOPESession,
)
from ciliascope.finalization.package_folder_registration import DatasetManifestAssemblyError
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.pill import StatusPill

# The corpus readers refuse unusable input as ``InputRefusal``, which the
# failure helper passes through on its own. These are the package-level
# refusals that carry authored sentences under their own classes: a package
# that fails its finalization record, and a manifest whose contents do not
# describe a readable package. A bare ValueError reaching one of these
# except blocks comes from the manifest schema layer or a dependency, and
# its detail stays in the session log.
_PACKAGE_AUTHORED = (
    FinalizedPackageValidationError,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)


_LOG = logging.getLogger(__name__)

_COHORT_COLUMN_LABELS: dict[str, str] = {
    "sample_id": "Sample",
    "slide_id": "Slide",
    "condition": "Condition",
    "replicate": "Replicate",
    "position": "Position",
    "microscope": "Microscope",
    "objective": "Objective",
    "annotator": "Annotator",
    "state_pills": "State",
    "last_modified": "Modified",
}

# What the Group by list shows for each grouping.
_GROUP_BY_LABELS: dict[str, str] = {
    "none": "None",
    "condition": "Condition",
    "microscope": "Microscope",
    "annotator": "Annotator",
    "state": "State",
}

# The annotation states a sample package can be in, as the state filter
# buttons, the State column and the state group rows name them.
_STATE_LABELS: dict[str, str] = {
    "all": "All",
    "unmasked": "No masks",
    "mask only": "Not linked",
    "linked": "Linked",
    "complete": "Complete",
    "exported": "Finalized",
    "unassigned": "Not set",
}
_STATE_FILTER_TOOLTIPS: dict[str, str] = {
    "all": "Show every registered image.",
    "unmasked": "Show images whose cilium and nucleus masks are both unfinished.",
    "mask only": "Show images with masks whose cilia are not all linked to nuclei.",
    "linked": "Show images whose cilia are all linked to their nuclei.",
    "complete": (
        "Show images whose cilium and nucleus masks, links and "
        "basal bodies are all complete."
    ),
}

# Shown in place of a condition filter.
_ALL_CONDITIONS = "All"
# Shown in place of an annotator filter, and for the packages that name no
# annotator (the word the State column uses for an unset value).
_ALL_ANNOTATORS = "All annotators"
_ANNOTATOR_NOT_SET = "Not set"


_IMPORT_EXPORTS_TOOLTIP = (
    "Choose the folder holding the exports annotators sent you (one .zip file "
    "per image) and add them to your annotated data folder."
)
_PER_SAMPLE_OPEN_ACTION_TEXT = "CiliaSCOPE panel closed. Open it, then open a sample from its row."


# The longest run of characters a note on this page shows without a place to
# wrap at. The page is 178 px wide in a 360 px dock, and the widest letters of
# the font take 11.3 px each, so fourteen of them are 158 px.
_LONGEST_RUN_IN_PAGE = 14


def _counted(count: int, singular: str) -> str:
    return f"{count} {singular}" if count == 1 else f"{count} {singular}s"


# Qt's own "no maximum" for a widget's height (QWIDGETSIZE_MAX).
_NO_HEIGHT_LIMIT = 16777215


class _WrappedNote(QLabel):
    """A label whose sentence wraps inside the narrow page and is never cut in height.

    A wrapping label reports a height for the width it is given only to a
    layout that asks for it, and the page's scroll area does not: it sizes
    the page from size hints taken at another width, which cuts a long
    sentence at the top and bottom, or leaves a gap under a short one. The
    label therefore fixes its height at what its text needs at the width it
    has.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        allow_narrow_width(self)
        set_status_tier(self, "neutral")
        self.hide()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt name
        super().setText(text)
        self._fit_height()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt name
        super().resizeEvent(event)
        self._fit_height()

    def _fit_height(self) -> None:
        fixed = self.minimumHeight()
        # A label answers with its own fixed height while it has one.
        self.setMinimumHeight(0)
        self.setMaximumHeight(_NO_HEIGHT_LIMIT)
        needed = self.heightForWidth(self.width()) if self.text() else 0
        self.setFixedHeight(needed if needed >= 0 else fixed)


# The batch action that finds cilia in the selected sample packages, and the
# control that stops it while it runs.
FIND_CILIA_LABEL = "Find cilia"
BATCH_STOP_LABEL = "Stop after this image"
BATCH_STOP_TOOLTIP = "Finish the image under way, then stop."
BATCH_STOPPING_LABEL = "Stopping…"


class CorpusTabSection(QGroupBox):
    """Register sample packages, filter them, and launch batch actions."""

    sample_open_requested = Signal(object)  # Path
    status_event = Signal(str, str)
    # Emitted when a batch action on this tab rewrote what registered
    # packages record (their annotator, condition or review state), and when
    # Refresh asks for the packages to be read again; the Workbench refreshes
    # the corpus readiness counts from it. A change of which packages are
    # registered is announced once, by the session's
    # ``sample_package_dirs_changed``, which the Workbench's counts and this
    # tab's table both follow.
    packages_changed = Signal()
    # Emitted when the person asks a running batch to stop; the batch queue
    # the dock owns is connected to it.
    batch_stop_requested = Signal()

    def __init__(
        self,
        *,
        session: CiliaSCOPESession,
        selection: CorpusSelection | None = None,
        batch_ops: BatchOpsDispatcher | None = None,
        current_image_key: Callable[[], str | None] | None = None,
        can_open_sample: Callable[[], bool] | None = None,
        annotator_identity: Callable[[], str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Corpus", parent)
        style_section_group(self)
        self.session = session
        # The name set in Settings, which a built annotated-data folder
        # records as its creator. Without one nothing is built: a folder
        # that goes to someone else says who put it together.
        self._annotator_identity = annotator_identity or (lambda: None)
        # The Workbench injects the shared selection so Train reads the
        # same filtered set; constructed on its own the section creates
        # one so the corpus table still filters in isolation.
        self.selection = selection or CorpusSelection(session=session)
        # Each row's package, by the key of its image: rows may share a sample id.
        self._row_paths_by_image_key: dict[str, Path] = {}
        self._updating_table = False
        self._current_image_key = current_image_key or (lambda: None)
        self._can_open_sample = can_open_sample or (lambda: True)
        self.batch_ops = batch_ops or BatchOpsDispatcher(confirm=self._confirm)
        # Last (source, message) emitted through `status_event`. The
        # Workbench footer owns the visible status, so this record is how a
        # caller without a connected footer reads what the section just
        # reported.
        self._last_status_event: tuple[str, str] = ("training_event", "")
        # Whether a batch is finding cilia; Find cilia waits for it to end.
        self._batch_running = False
        # The folder registration under way, if any: (folder, what it is
        # called in a failure, how its outcome is taken, how it is reported).
        self._registration = None
        self._build_ui()
        self._follow_session_registrations()
        self.refresh_table()
        self.refresh_build_controls()

    def _follow_session_registrations(self) -> None:
        """Reload the table whenever the session's registered packages change.

        Whoever changes them (this tab's own buttons, a workspace change in
        Settings), the table follows once. The session is a plain object a
        caller may keep after the section is gone, so the connection holds the
        section weakly and does nothing once the section has been deleted.
        """

        section = weakref.ref(self)

        def reload() -> None:
            alive = section()
            if alive is not None and isalive(alive):
                alive.refresh_from_session()

        self.session.signals.sample_package_dirs_changed.connect(reload)

    def _emit_status(self, source: str, message: str) -> None:
        """Record and emit a status event with its footer source named.

        ``message`` may be the empty string to clear the prior text. The
        Workbench subscribes to ``status_event`` and routes it through the
        shared status footer; this section owns no visible status widget
        of its own.
        """

        self._last_status_event = (source, message)
        self.status_event.emit(source, message)

    def _clear_page_note(self) -> None:
        self.page_note.clear()
        self.page_note.hide()
        self.page_list_button.set_list("", ())

    def _say(
        self,
        source: str,
        message: str,
        *,
        listed: Sequence[str] = (),
        list_title: str = "",
    ) -> None:
        """Report a result or a refusal in the footer and, in full, on the page.

        The footer shows one line of about forty characters at the dock's
        narrowest, and what a build, a packing or a registration reports names
        folders: where the new folder or packed file is, which folder to choose
        instead. The page shows the whole sentence until the next action or
        Refresh. The sentence counts; ``listed`` names each image or folder it
        counts, one per line, behind the Show list button under it.
        """

        self._emit_status(source, message)
        self.page_list_button.set_list(list_title, listed if message else ())
        set_status_tier(self.page_note, "warning" if source == "runtime_error" else "neutral")
        self.page_note.setText(breakable(message, longest_run=_LONGEST_RUN_IN_PAGE))
        self.page_note.setVisible(bool(message))
        if message:
            # After the layout has made room for the sentence.
            QTimer.singleShot(0, self._bring_page_note_into_view)

    def _bring_page_note_into_view(self) -> None:
        """Scroll the page so that what the last action reported is in view."""

        area = self.parentWidget()
        while area is not None and not isinstance(area, QScrollArea):
            area = area.parentWidget()
        if area is None or not self.page_note.isVisible():
            # The note is hidden, or the Corpus page is not the one shown.
            return
        # The page takes its new height before the place to scroll to is read.
        for laid_out in (self, area.widget()):
            if laid_out is not None and laid_out.layout() is not None:
                laid_out.layout().activate()
        area.ensureWidgetVisible(self.page_note, 0, 8)

    def last_status_event(self) -> tuple[str, str]:
        """Return the last (source, message) emitted through ``status_event``."""

        return self._last_status_event

    def last_status_message(self) -> str:
        """Return the text of the last emitted status event."""

        return self._last_status_event[1]

    @property
    def _state(self) -> CohortTableState:
        return self.selection.state

    def column_index(self, column_name: str) -> int:
        offset = 1 if self.select_toggle.isChecked() else 0
        return offset + COHORT_SAMPLE_COLUMNS.index(column_name)

    def _fit_table_height(self) -> None:
        """Make the table as tall as its rows, so the page alone scrolls up and down.

        The Corpus page is itself a scrolling page; a table with a scrollbar
        of its own inside it left two scrollbars side by side and a second
        place to scroll. The table keeps its horizontal scrollbar, because
        its columns are as wide as their values and together are wider than
        the dock.
        """

        header = self.table.horizontalHeader()
        height = header.sizeHint().height()
        for row in range(self.table.rowCount()):
            height += self.table.rowHeight(row)
        if header.length() > self.table.viewport().width():
            height += self.table.horizontalScrollBar().sizeHint().height()
        height += 2 * self.table.frameWidth()
        self.table.setFixedHeight(height)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt name
        # The view's width is known only once the table is laid out, and
        # changes with the dock's width.
        if watched is self.table.viewport() and event.type() == QEvent.Type.Resize:
            self._fit_table_height()
        return super().eventFilter(watched, event)

    # --- registering a folder -------------------------------------------------
    #
    # A registration reads and hashes every array of every package it checks,
    # which takes tens of seconds for a corpus of a few dozen images. The scan
    # runs on a worker thread and changes no session state; the session takes
    # its outcome on the UI thread, where the table follows it. Until then the
    # buttons that register, import, refresh, build or pack are disabled and
    # the page says which folder is being checked.

    def is_registering(self) -> bool:
        """Whether a folder registration or export import is still being checked."""

        return self._registration is not None

    def register_package_folder(self, path: str | Path) -> None:
        folder = Path(path)
        self._start_registration(
            folder,
            "Registering the folder",
            lambda session: session.scan_package_folder(
                folder, dataset_id=SAMPLE_PACKAGE_DATASET_ID, require_finalized=False
            ),
            CiliaSCOPESession.adopt_registration,
            self._finish_package_folder,
            report=self._emit_status,
        )

    def register_annotated_data_folder(self, path: str | Path) -> None:
        folder = Path(path)
        self._start_registration(
            folder,
            "Registering the annotated data folder",
            lambda session: session.scan_package_folder(
                folder, dataset_id=ANNOTATED_DATA_DATASET_ID, require_finalized=True
            ),
            CiliaSCOPESession.adopt_registration,
            self._finish_annotated_data_folder,
            report=self._say,
        )

    def register_annotator_export_zip_folder(
        self, path: str | Path, *, source_lab: str | None = None
    ) -> None:
        folder = Path(path)
        self._start_registration(
            folder,
            "Importing annotator exports",
            lambda session: session.intake_annotator_export_zip_folder(
                folder, source_lab=source_lab
            ),
            CiliaSCOPESession.adopt_annotator_export_intake,
            self._finish_annotator_export_import,
            report=self._say,
        )

    def _start_registration(
        self,
        folder: Path,
        action: str,
        scan: Callable[[CiliaSCOPESession], object],
        adopt: Callable[[CiliaSCOPESession, object], object],
        finish: Callable[[Path, object], None],
        *,
        report: Callable[[str, str], None],
    ) -> None:
        if self._registration is not None:
            # The controls that start one are disabled while one runs.
            return
        session = self.session

        def work() -> tuple[bool, object]:
            # The exception is handed to the UI thread, which says what it means.
            try:
                return True, scan(session)
            except Exception as err:  # noqa: BLE001
                return False, err

        # The scan has already written the dataset manifest when it returns, so
        # the session takes the outcome even when this tab has been closed
        # meanwhile; otherwise the manifest on disk would name packages the
        # session does not hold. Only the report needs the tab. The callbacks
        # hold the tab weakly and the session strongly.
        section = weakref.ref(self)

        def taken(outcome: tuple[bool, object]) -> None:
            succeeded, value = outcome
            if succeeded:
                try:
                    outcome = (True, adopt(session, value))
                except Exception as err:  # noqa: BLE001
                    outcome = (False, err)
            elif isinstance(value, DatasetManifestAssemblyError):
                # The folder was read but its manifest could not be written: the
                # registered corpus is cleared rather than left naming no manifest.
                session.adopt_failed_manifest()
            alive = section()
            if alive is not None and isalive(alive):
                alive._on_registration_scanned(outcome)

        def crashed(message: str) -> None:
            alive = section()
            if alive is not None and isalive(alive):
                alive._on_registration_crashed(message)

        self._registration = (folder, action, finish, report)
        for button in self._registration_controls():
            button.setEnabled(False)
        self._say("training_event", f"Checking the images in {folder.name}…")
        run_in_background(work, taken, crashed)

    def _end_registration(self):
        request = self._registration
        self._registration = None
        for button in self._registration_controls():
            button.setEnabled(True)
        self.refresh_build_controls()
        self._clear_page_note()
        return request

    def _registration_controls(self) -> tuple[QPushButton, ...]:
        return (
            self.folder_browse_button,
            self.import_zips_button,
            self.refresh_button,
            self.build_annotated_data_button,
            self.create_zip_button,
            *self.empty_state_banner_buttons,
        )

    def _on_registration_scanned(self, outcome: tuple[bool, object]) -> None:
        """Report what the session took from a scan, or why the registration failed."""

        folder, action, finish, report = self._end_registration()
        succeeded, value = outcome
        if succeeded:
            try:
                finish(folder, value)
                return
            except Exception as err:  # noqa: BLE001
                value = err
        if not isinstance(value, (OSError, ValueError, RuntimeError, zipfile.BadZipFile)):
            # Not a failure the registration knows how to word: the sentence
            # says where to look, and the log keeps the traceback.
            _LOG.error("%s failed", action, exc_info=value)
        report("runtime_error", user_facing_failure(action, value, authored=_PACKAGE_AUTHORED))

    def _on_registration_crashed(self, message: str) -> None:
        _folder, action, _finish, report = self._end_registration()
        report("runtime_error", f"{action} failed: {message}")

    def _say_repeated(self, repeated, where: str) -> None:
        """Refuse a folder that holds an image twice: a count on the page, each pair in the list."""

        count = len(repeated)
        self._say(
            "runtime_error",
            f"{_counted(count, 'image')} {'is' if count == 1 else 'are'} in {where} twice; "
            "nothing was registered.",
            listed=[item.describe() for item in repeated],
            list_title="Images found twice",
        )

    def _finish_package_folder(self, folder: Path, result) -> None:
        if result.repeated_images:
            self._say_repeated(result.repeated_images, "the folder")
            return
        # The session announced the registration, and the table has followed it
        # (see ``_follow_session_registrations``).
        count = len(result.registered_package_dirs)
        if count == 0:
            self._say("runtime_error", "No saved training images found in this folder.")
            return
        self._report_registered(f"Registered {_counted(count, 'image')}.")

    def _finish_annotated_data_folder(self, folder: Path, result) -> None:
        if result.repeated_images:
            self._say_repeated(result.repeated_images, "the annotated data")
            return
        count = len(result.registered_package_dirs)
        if result.ambiguous_annotated_data_root is not None:
            # The folder holds a built annotated-data folder and packages
            # outside it, so what to register is the user's to say.
            built = result.ambiguous_annotated_data_root
            self._say(
                "runtime_error",
                f"{folder.name} holds both saved images and the built data folder "
                f"{built.name}, so nothing was registered. Choose the folder that holds your "
                "images, or the built data folder itself.",
            )
            return
        if count == 0:
            # Some of these failed the finalization check and some could not
            # be read at all (a package CiliaML wrote, say); the headline says
            # what is true of each, and the reason for each is behind it.
            not_accepted = len(result.invalid_children)
            if not_accepted:
                verb = "is" if not_accepted == 1 else "are"
                message = (
                    f"Nothing was registered: {_counted(not_accepted, 'image')} in the "
                    f"folder {verb} not accepted as finalized."
                )
            else:
                message = "No finalized images found."
            # Nothing was registered: a refusal, shown as one, with each image
            # not accepted and why behind it.
            self._say(
                "runtime_error",
                message,
                listed=[
                    f"{item.package_dir.name}: {item.said}" for item in result.invalid_packages
                ],
                list_title="Images not accepted as finalized",
            )
            return
        self._report_registered(f"Registered {_counted(count, 'finalized image')}.")

    def _finish_annotator_export_import(self, folder: Path, result) -> None:
        # The annotated data is built from every export file ever received,
        # so what this import added and what the folder now holds are said
        # apart.
        received = (
            f"Received {_counted(len(result.received_archives), 'new export file')} "
            f"from {folder.name}"
            if result.received_archives
            else f"Every export file in {folder.name} was received before"
        )
        # Where the data folder and its readiness report are is in the list
        # behind the sentence; a full path is one word too long for the page.
        self._say(
            "training_event",
            f"{received}. The data folder holds "
            f"{_counted(result.package_count, 'image')} from "
            f"{_counted(len(result.source_archives), 'export file')}.",
            listed=[
                f"Data folder: {result.annotated_data_root}",
                f"Readiness report: {result.readiness_report_path}",
            ],
            list_title="Files written",
        )

    def _report_registered(self, sentence: str) -> None:
        """Report a registration that took packages.

        The count under the buttons already reads how many are registered,
        so the page note is cleared and the footer has the sentence.
        """

        self._clear_page_note()
        self._emit_status("training_event", sentence)

    def _on_refresh_clicked(self) -> None:
        """Read the registered packages again, for what may have changed on disk since."""

        self.refresh_from_session()
        # A package may have been written to outside this tab; the readiness
        # counts read it again too (its files changed, so it is judged again).
        self.packages_changed.emit()

    def refresh_from_session(self) -> None:
        # What the page reported was about the packages registered until now.
        self._clear_page_note()
        self._reload_rows_from_session()
        unreadable = self.selection.unreadable_packages
        if unreadable:
            # A package whose image cannot be read has no row; the page counts
            # them by reason, so the table's count is not taken for the
            # corpus, and names each in the list behind the sentence.
            faults = [fault.strip().rstrip(".") for _path, fault in unreadable]
            self._say(
                "runtime_error",
                f"{_counted(len(unreadable), 'registered image')} could not be read and "
                f"{'is' if len(unreadable) == 1 else 'are'} left out of the table: "
                f"{reasons_sentence(faults)}.",
                listed=[f"{path.name}: {fault}" for (path, _fault), fault in zip(unreadable, faults)],
                list_title="Images that could not be read",
            )

    def refresh_table(self) -> None:
        """Redraw the table for the current rows, filters, grouping and selection.

        Reads nothing from disk: the rows were read when the packages were
        registered, and a filter or grouping change only redraws them.
        """

        self._sync_condition_filter_options()
        self._sync_annotator_filter_options()
        display_rows = self._display_rows()
        rows = [item for item in display_rows if isinstance(item, CohortSampleRow)]
        self._row_paths_by_image_key = {row.image_key: row.package_dir for row in rows}
        current_image_key = (
            self._current_image_key()
            if rows and (self.select_toggle.isChecked() or self._state.selected_image_keys)
            else None
        )
        self._updating_table = True
        try:
            select_mode = self.select_toggle.isChecked()
            columns = (("Select",) if select_mode else ()) + COHORT_SAMPLE_COLUMNS
            self.table.setColumnCount(len(columns))
            self.table.setHorizontalHeaderLabels(
                [
                    column
                    if column == "Select"
                    else _COHORT_COLUMN_LABELS[column]
                    for column in columns
                ]
            )
            self.table.clearSpans()
            self.table.setSortingEnabled(self._state.group_by == "none")
            self.table.setRowCount(len(display_rows))
            for row_index, row in enumerate(display_rows):
                if isinstance(row, str):
                    item = QTableWidgetItem(row)
                    item.setFlags(Qt.ItemIsEnabled)
                    self.table.setItem(row_index, 0, item)
                    self.table.setSpan(row_index, 0, 1, len(columns))
                    continue
                if select_mode:
                    item = QTableWidgetItem("")
                    flags = Qt.ItemIsSelectable
                    if row.image_key == current_image_key:
                        item.setToolTip(
                            "Close the open image to include it."
                        )
                    else:
                        flags |= Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
                    item.setFlags(flags)
                    check_state = (
                        Qt.Checked
                        if row.image_key in self._state.selected_image_keys
                        else Qt.Unchecked
                    )
                    item.setCheckState(check_state)
                    item.setData(Qt.UserRole, row.image_key)
                    self.table.setItem(row_index, 0, item)
                for column_name in COHORT_SAMPLE_COLUMNS:
                    value = _display_value(row, column_name)
                    item = QTableWidgetItem(value)
                    # A column narrower than its value shows it shortened;
                    # the whole value is on hover.
                    item.setToolTip(value)
                    item.setData(Qt.UserRole, row.image_key)
                    self.table.setItem(
                        row_index,
                        self.column_index(column_name),
                        item,
                    )
        finally:
            self._updating_table = False
        self.table.resizeColumnsToContents()
        self._fit_table_height()
        self._refresh_counts()
        self._refresh_batch_action_bar(
            package_dirs=tuple(
                row.package_dir for row in self._state.visible_selected_rows()
                if row.image_key != current_image_key
            )
        )
        self._refresh_empty_state_visibility()

    def _refresh_empty_state_visibility(self) -> None:
        has_rows = bool(self._state.rows)
        self.empty_state_banner.setVisible(not has_rows)
        # The empty-state banner already says that nothing is registered.
        self.coverage_pill.setVisible(has_rows)
        self.header_panel.setVisible(has_rows)
        self.filter_panel.setVisible(has_rows)
        self.table.setVisible(has_rows)
        if not has_rows:
            self.batch_action_bar.hide()

    def open_row(self, row_index: int) -> None:
        if not self._can_open_sample():
            self._emit_status("training_event", _PER_SAMPLE_OPEN_ACTION_TEXT)
            return
        sample_item = self.table.item(row_index, self.column_index("sample_id"))
        if sample_item is None:
            return
        package_dir = self._row_paths_by_image_key.get(str(sample_item.data(Qt.UserRole)))
        if package_dir is None:
            self._emit_status("training_event", "Open an image from its own row.")
            return
        self.sample_open_requested.emit(package_dir)

    def on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table or not self.select_toggle.isChecked():
            return
        if item.column() != 0:
            return
        image_key = str(item.data(Qt.UserRole))
        self.selection.set_state(
            self._state.toggle_selected(
                image_key,
                selected=item.checkState() == Qt.Checked,
            )
        )
        self._refresh_batch_action_bar()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignTop)

        # One button to a row: beside the sidebar the surface is about 200 px
        # wide in a 360 px dock, and two of these labels do not fit one row.
        self.header_panel = QWidget(self)
        header = QVBoxLayout(self.header_panel)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(2)
        self.folder_browse_button = set_button_role(
            QPushButton("Register folder...", self), "primary"
        )
        self.folder_browse_button.clicked.connect(self._browse_folder)
        self.import_zips_button = set_button_role(
            QPushButton("Import exports...", self), "secondary"
        )
        self.import_zips_button.setToolTip(_IMPORT_EXPORTS_TOOLTIP)
        self.import_zips_button.clicked.connect(self._browse_annotator_zip_folder)
        self.build_annotated_data_button = set_button_role(
            QPushButton("Build data folder", self), "secondary"
        )
        self.build_annotated_data_button.clicked.connect(self._build_annotated_data_folder)
        self.create_zip_button = set_button_role(
            QPushButton("Pack for sending", self), "secondary"
        )
        self.create_zip_button.clicked.connect(self._create_transport_zip)
        self.refresh_button = set_button_role(
            QPushButton("Refresh", self), "secondary"
        )
        self.refresh_button.clicked.connect(self._on_refresh_clicked)
        # Why Build data folder or Pack for sending is unavailable is each
        # button's tooltip (see ``refresh_build_controls``).
        for widget in (
            self.folder_browse_button,
            self.import_zips_button,
            self.build_annotated_data_button,
            self.create_zip_button,
            self.refresh_button,
        ):
            allow_narrow_width(widget)
            header.addWidget(widget)
        outer.addWidget(self.header_panel)

        # The last result or refusal in full (see ``_say``).
        self.page_note = _WrappedNote(self)
        outer.addWidget(self.page_note)
        self.page_list_button = ShowListButton(self)
        outer.addWidget(self.page_list_button, 0, Qt.AlignLeft)

        # Shown while a batch finds cilia: which sample package is under way
        # and where it is in the queue, with the control that stops the
        # batch. It sits above the table, where it is seen without scrolling.
        self.batch_progress_panel = QWidget(self)
        progress_layout = QVBoxLayout(self.batch_progress_panel)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(2)
        self.batch_progress_label = _WrappedNote(self.batch_progress_panel)
        self.batch_progress_label.show()
        self.batch_stop_button = set_button_role(
            QPushButton(BATCH_STOP_LABEL, self.batch_progress_panel), "secondary"
        )
        self.batch_stop_button.setToolTip(BATCH_STOP_TOOLTIP)
        self.batch_stop_button.clicked.connect(self._on_batch_stop_clicked)
        allow_narrow_width(self.batch_stop_button)
        progress_layout.addWidget(self.batch_progress_label)
        progress_layout.addWidget(self.batch_stop_button)
        self.batch_progress_panel.hide()
        outer.addWidget(self.batch_progress_panel)

        # One structured count pill rather than prose labels: the closed
        # taxonomy tier word plus a single count noun survives truncation at
        # the dock width floor, where a prose label reads as "6 samp 0 rema".
        # It sits on its own row beneath the header buttons so the pill's
        # Expanding noun_label does not crowd the toolbar.
        self.coverage_pill = StatusPill(
            tier="idle",
            noun="No images",
            elide_noun=True,
            parent=self,
        )
        # The count is the whole message ("6 images",
        # "No images"). The state word ("Done") and its coloured
        # mark would add nothing the count does not say, and a mark alone
        # would carry the state by colour, so both are hidden; the count
        # then fits whole at the dock's narrowest.
        self.coverage_pill.glyph_label.hide()
        self.coverage_pill.state_label.hide()
        allow_narrow_width(self.coverage_pill)
        outer.addWidget(self.coverage_pill)

        register_button = set_button_role(
            QPushButton("Register folder...", self), "primary"
        )
        register_button.clicked.connect(self._browse_folder)
        import_zips_button = set_button_role(
            QPushButton("Import exports...", self), "secondary"
        )
        import_zips_button.setToolTip(_IMPORT_EXPORTS_TOOLTIP)
        import_zips_button.clicked.connect(self._browse_annotator_zip_folder)
        self.empty_state_banner_buttons = (register_button, import_zips_button)
        # The title and its two buttons say what is missing and how to add it.
        self.empty_state_banner = EmptyStateBanner(
            "No annotated data folder registered",
            "",
            (register_button, import_zips_button),
            parent=self,
        )
        self.empty_state_banner.reason_label.setVisible(False)
        outer.addWidget(self.empty_state_banner)

        self.filter_panel = QWidget(self)
        filter_panel_layout = QVBoxLayout(self.filter_panel)
        filter_panel_layout.setContentsMargins(0, 0, 0, 0)
        filters = QGridLayout()
        filters.setContentsMargins(0, 0, 0, 0)
        filters.setHorizontalSpacing(4)
        filters.setVerticalSpacing(2)
        self.filter_controls_layout = filters
        self.group_by_combo = DockComboBox(self)
        for value in GROUP_BY_VALUES:
            self.group_by_combo.addItem(_GROUP_BY_LABELS[value], value)
        self.group_by_combo.setToolTip("Group the rows of the table by this column.")
        self.group_by_combo.currentIndexChanged.connect(
            lambda _index: self._on_group_by_changed(self.group_by_combo.currentData())
        )
        self.condition_filter_combo = DockComboBox(self)
        self.condition_filter_combo.addItem(_ALL_CONDITIONS, None)
        self.condition_filter_combo.setToolTip("Show only the samples of one condition.")
        self.condition_filter_combo.currentIndexChanged.connect(
            lambda _index: self._on_condition_filter_changed(
                self.condition_filter_combo.currentData()
            )
        )
        self.annotator_filter_combo = DockComboBox(self)
        self.annotator_filter_combo.addItem(_ALL_ANNOTATORS, None)
        self.annotator_filter_combo.setToolTip(
            "Show only the samples one annotator annotated."
        )
        self.annotator_filter_combo.currentIndexChanged.connect(
            lambda _index: self._on_annotator_filter_changed(
                self.annotator_filter_combo.currentData()
            )
        )
        self.free_text_edit = QLineEdit(self)
        self.free_text_edit.setPlaceholderText("Find sample…")
        self.free_text_edit.setAccessibleName("Find sample")
        self.free_text_edit.setToolTip("Filter the corpus by sample name.")
        self.free_text_edit.textChanged.connect(self._on_free_text_changed)
        self.select_toggle = set_button_role(QPushButton("Select", self), "secondary")
        self.select_toggle.setCheckable(True)
        self.select_toggle.toggled.connect(lambda _checked: self.refresh_table())
        group_by_label = QLabel("Group by", self)
        condition_label = QLabel("Condition", self)
        annotator_label = QLabel("Annotator", self)
        labelled = (
            (group_by_label, self.group_by_combo),
            (condition_label, self.condition_filter_combo),
            (annotator_label, self.annotator_filter_combo),
        )
        for row, (label, widget) in enumerate(labelled):
            label.setBuddy(widget)
            allow_narrow_width(widget)
            filters.addWidget(label, row, 0)
            filters.addWidget(widget, row, 1)
        allow_narrow_width(self.free_text_edit)
        allow_narrow_width(self.select_toggle)
        filters.addWidget(self.free_text_edit, len(labelled), 0, 1, 2)
        filters.addWidget(self.select_toggle, len(labelled) + 1, 0, 1, 2)
        filters.setColumnStretch(1, 1)
        filter_panel_layout.addLayout(filters)

        self.state_chip_buttons: dict[str, QPushButton] = {}
        self._state_chip_container = QWidget(self)
        chip_layout = QGridLayout(self._state_chip_container)
        chip_layout.setContentsMargins(0, 0, 0, 0)
        chip_layout.setHorizontalSpacing(4)
        chip_layout.setVerticalSpacing(2)
        # Every registered package is finalized, so a "Finalized" filter would
        # list the same packages as "All"; the state still reads as a pill.
        chip_states = [s for s in STATE_FILTER_VALUES if s != "exported"]
        for index, state_name in enumerate(chip_states):
            button = set_button_role(
                QPushButton(_STATE_LABELS[state_name], self), "secondary"
            )
            button.setToolTip(_STATE_FILTER_TOOLTIPS[state_name])
            button.setCheckable(True)
            button.setChecked(state_name == "all")
            button.clicked.connect(
                lambda _checked=False, value=state_name: self._on_state_chip_clicked(value)
            )
            allow_narrow_width(button)
            # Two to a row: the longest label ("Not linked") needs about
            # 80 px, and the surface is about 180 px wide in a 360 px dock.
            chip_layout.addWidget(button, index // 2, index % 2)
            self.state_chip_buttons[state_name] = button
        filter_panel_layout.addWidget(self._state_chip_container)
        outer.addWidget(self.filter_panel)

        self.table = QTableWidget(self)
        self.table.setSortingEnabled(True)
        # Each column is as wide as its longest value, so no value is
        # shortened; the columns past the dock's edge are reached with the
        # table's horizontal scrollbar. Up and down, the page scrolls (see
        # ``_fit_table_height``).
        self.table.setWordWrap(False)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table.viewport().installEventFilter(self)
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        self.table.itemChanged.connect(self.on_table_item_changed)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_context_menu)
        allow_narrow_width(self.table)
        outer.addWidget(self.table)

        self.batch_action_bar = QWidget(self)
        batch_layout = QGridLayout(self.batch_action_bar)
        batch_layout.setContentsMargins(0, 0, 0, 0)
        batch_layout.setHorizontalSpacing(4)
        batch_layout.setVerticalSpacing(2)
        self.assign_annotator_button = set_button_role(
            QPushButton("Set annotator…", self), "secondary"
        )
        self.assign_annotator_button.setToolTip("Assign annotator")
        self.assign_annotator_button.clicked.connect(self._assign_annotator)
        self.set_condition_button = set_button_role(
            QPushButton("Set condition…", self), "secondary"
        )
        self.set_condition_button.setToolTip("Set condition")
        self.set_condition_button.clicked.connect(self._set_condition)
        self.set_replicate_button = set_button_role(
            QPushButton("Set replicate…", self), "secondary"
        )
        self.set_replicate_button.setToolTip("Set replicate")
        self.set_replicate_button.clicked.connect(self._set_replicate)
        self.set_microscope_button = set_button_role(
            QPushButton("Set microscope…", self), "secondary"
        )
        self.set_microscope_button.setToolTip("Set microscope")
        self.set_microscope_button.clicked.connect(self._set_microscope)
        self.mark_re_review_button = set_button_role(
            QPushButton("Re-review", self), "secondary"
        )
        self.mark_re_review_button.setToolTip("Mark for re-review")
        self.mark_re_review_button.clicked.connect(self._mark_for_re_review)
        self.run_inference_button = set_button_role(
            QPushButton(FIND_CILIA_LABEL, self), "primary"
        )
        self.run_inference_button.clicked.connect(self._run_inference)
        self.export_finalized_button = set_button_role(
            QPushButton("Write finalized CSV", self), "primary"
        )
        self.export_finalized_button.setToolTip("Write finalized-package CSV")
        self.export_finalized_button.clicked.connect(self._export_finalized)
        batch_buttons = (
            self.assign_annotator_button,
            self.set_condition_button,
            self.set_replicate_button,
            self.set_microscope_button,
            self.mark_re_review_button,
            self.run_inference_button,
        )
        # One action to a row, for the same reason as the header buttons.
        for index, button in enumerate((*batch_buttons, self.export_finalized_button)):
            allow_narrow_width(button)
            batch_layout.addWidget(button, index, 0)
        outer.addWidget(self.batch_action_bar)

        # The Workbench owns the visible status surface via its shared
        # StatusAggregator-backed footer. This section emits the
        # `status_event` signal and tracks the last (source, message)
        # in `_last_status_event` for direct callers.
        self._emit_status("training_event", "No annotated data folder registered")

        if not self._can_open_sample():
            self.table.setToolTip(
                _PER_SAMPLE_OPEN_ACTION_TEXT
            )
            self._emit_status("training_event", _PER_SAMPLE_OPEN_ACTION_TEXT)

    def _reload_rows_from_session(self) -> None:
        self.selection.reload_rows_from_session()
        self.refresh_table()
        # Whether Build data folder may start depends on the packages, not on
        # the filters, so it is worked out again here and not on every redraw.
        self.refresh_build_controls()

    def _sync_condition_filter_options(self) -> None:
        combo = self.condition_filter_combo
        current = combo.currentData()
        conditions = sorted(
            {
                row.condition
                for row in self._state.rows
                if row.condition is not None and row.condition.strip()
            }
        )
        desired = [None, *conditions]
        if current not in desired and self._state.condition_filter is not None:
            self.selection.set_state(self._state.with_filter(condition_filter=None))
        existing = [combo.itemData(index) for index in range(combo.count())]
        if existing == desired:
            return
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(_ALL_CONDITIONS, None)
            for condition in conditions:
                combo.addItem(condition, condition)
            combo.setCurrentIndex(desired.index(current) if current in desired else 0)
        finally:
            combo.blockSignals(False)

    def _sync_annotator_filter_options(self) -> None:
        """Offer each annotator the registered packages name, and Not set when one names none."""

        combo = self.annotator_filter_combo
        current = combo.currentData()
        annotators = sorted(
            {
                row.annotator
                for row in self._state.rows
                if row.annotator is not None and row.annotator.strip()
            },
            key=lambda name: (name.casefold(), name),
        )
        unnamed = any(
            row.annotator is None or not row.annotator.strip() for row in self._state.rows
        )
        desired: list[object] = [None, *annotators]
        if unnamed:
            desired.append(ANNOTATOR_NOT_RECORDED)
        if current not in desired and self._state.annotator_filter is not None:
            self.selection.set_state(self._state.with_filter(annotator_filter=None))
        existing = [combo.itemData(index) for index in range(combo.count())]
        if existing == desired:
            return
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(_ALL_ANNOTATORS, None)
            for annotator in annotators:
                combo.addItem(annotator, annotator)
            if unnamed:
                combo.addItem(_ANNOTATOR_NOT_SET, ANNOTATOR_NOT_RECORDED)
            combo.setCurrentIndex(desired.index(current) if current in desired else 0)
        finally:
            combo.blockSignals(False)

    def _refresh_counts(self) -> None:
        total = len(self._state.rows)
        if total == 0:
            self.coverage_pill.set_tier("idle")
            self.coverage_pill.set_noun("No images")
            return
        noun = "1 image" if total == 1 else f"{total} images"
        self.coverage_pill.set_tier("success")
        self.coverage_pill.set_noun(noun)

    def _refresh_batch_action_bar(self, *, package_dirs: tuple[Path, ...] | None = None) -> None:
        if package_dirs is None:
            package_dirs = self._selected_package_dirs()
        selected_count = len(package_dirs)
        self.batch_action_bar.setVisible(
            self.select_toggle.isChecked() and selected_count > 0
        )
        disabled_tooltip = "Select one or more samples before running a batch action."
        actions = (
            (self.assign_annotator_button, "Assign annotator"),
            (self.set_condition_button, "Set condition"),
            (self.set_replicate_button, "Set replicate"),
            (self.set_microscope_button, "Set microscope"),
            (self.mark_re_review_button, "Mark for re-review"),
            (self.run_inference_button, "Find cilia"),
            (self.export_finalized_button, "Write finalized-package CSV"),
        )
        for button, action_label in actions:
            button.setEnabled(selected_count > 0)
            button.setToolTip(
                f"{action_label} for {selected_count} selected {'image' if selected_count == 1 else 'images'}."
                if selected_count
                else disabled_tooltip
            )
        metadata_buttons = (
            self.assign_annotator_button,
            self.set_condition_button,
            self.set_replicate_button,
            self.set_microscope_button,
            self.mark_re_review_button,
        )
        if any(package_is_finalized(path) for path in package_dirs):
            immutable_tooltip = (
                "These images are saved for training; change their details in "
                "Masks › Save for training."
            )
            for button in metadata_buttons:
                button.setEnabled(False)
                button.setToolTip(immutable_tooltip)
        if selected_count == 0 and self._state.selected_image_keys:
            self._emit_status(
                "training_event",
                "Close the open image to include it."
            )
        if selected_count > 0 and not getattr(self.batch_ops, "inference_available", True):
            self.run_inference_button.setEnabled(False)
            self.run_inference_button.setToolTip("")
        if selected_count > 0 and not getattr(self.batch_ops, "export_available", True):
            self.export_finalized_button.setEnabled(False)
            self.export_finalized_button.setToolTip("")
        if selected_count > 0 and not self._can_open_sample():
            self.run_inference_button.setEnabled(False)
            self.run_inference_button.setToolTip(
                "Open the per-sample dock from the row's Open action before "
                "finding cilia in a batch."
            )
        if self._batch_running:
            self.run_inference_button.setEnabled(False)
            self.run_inference_button.setToolTip(
                "Cilia are being found in a batch; wait for it to end or stop it."
            )

    def show_batch_progress(self, line: str | None, stopping: bool) -> None:
        """Show the running batch's progress line, or take the panel down once it ends.

        ``stopping`` is whether Stop was pressed; the button then says so and
        stays disabled until the sample under way is finished.
        """

        self._batch_running = line is not None
        self.batch_progress_panel.setVisible(line is not None)
        self.batch_progress_label.setText(line or "")
        self.batch_stop_button.setEnabled(line is not None and not stopping)
        self.batch_stop_button.setText(BATCH_STOPPING_LABEL if stopping else BATCH_STOP_LABEL)
        self._refresh_batch_action_bar()

    def _on_batch_stop_clicked(self) -> None:
        self.batch_stop_button.setEnabled(False)
        self.batch_stop_button.setText(BATCH_STOPPING_LABEL)
        self.batch_stop_requested.emit()

    def _selected_package_dirs(self) -> tuple[Path, ...]:
        rows = self._state.visible_selected_rows()
        current_image_key = self._current_image_key() if rows else None
        return tuple(row.package_dir for row in rows if row.image_key != current_image_key)

    def _on_group_by_changed(self, value: str) -> None:
        self.selection.set_state(self._state.with_group_by(value))  # type: ignore[arg-type]
        self.refresh_table()

    def _on_condition_filter_changed(self, value: str | None) -> None:
        self.selection.set_state(self._state.with_filter(condition_filter=value))
        self.refresh_table()

    def _on_annotator_filter_changed(self, value: object) -> None:
        self.selection.set_state(self._state.with_filter(annotator_filter=value))
        self.refresh_table()

    def _on_table_cell_clicked(self, row: int, column: int) -> None:
        if self.select_toggle.isChecked() and column == 0:
            return
        self.open_row(row)

    def _on_free_text_changed(self, value: str) -> None:
        self.selection.set_state(self._state.with_filter(free_text=value))
        self.refresh_table()

    def _on_state_chip_clicked(self, value: str) -> None:
        for name, button in self.state_chip_buttons.items():
            button.setChecked(name == value)
        self.selection.set_state(self._state.with_filter(state_filter=value))  # type: ignore[arg-type]
        self.refresh_table()

    def _browse_folder(self) -> None:
        # Opened at the Packages folder: the workspace itself holds the built
        # data folder as well as the packages, and cannot be registered whole.
        packages = Path(self.session.package_export_root)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose a folder of saved training images",
            str(packages if packages.is_dir() else self.session.workspace_root),
        )
        if chosen:
            self.register_annotated_data_folder(Path(chosen))

    def _browse_annotator_zip_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose the folder of annotator exports",
            str(self.session.workspace_root),
        )
        if not chosen:
            return
        folder = Path(chosen)
        source_lab = None
        needing = self.session.annotator_export_zips_needing_a_lab(folder)
        if needing:
            # Asked once for the whole import, and only when some package
            # does not say which lab sent it.
            count = len(needing)
            entered, ok = QInputDialog.getText(
                self,
                "Lab that sent these exports",
                f"{count} export file{'' if count == 1 else 's'} in {folder.name} "
                f"{'does' if count == 1 else 'do'} not say which lab sent "
                f"{'it' if count == 1 else 'them'}. Lab:",
            )
            source_lab = named_source_lab(entered) if ok else None
            if source_lab is None:
                self._say(
                    "training_event",
                    f"Nothing was imported from {folder.name}: name the lab that "
                    "sent the exports to import them.",
                )
                return
        self.register_annotator_export_zip_folder(folder, source_lab=source_lab)

    def _build_annotated_data_folder(self) -> None:
        """Build the annotated-data folder of the workspace from the registered packages.

        The registered packages stay registered as they are, so the next
        build copies from the same folder again and not from this build. The
        built folder becomes the one Pack for sending packs.
        """
        build_issue = self._annotated_data_build_issue()
        if build_issue is not None:
            self._say("runtime_error", build_issue)
            self.refresh_build_controls()
            return
        try:
            result = build_annotated_data_folder(
                finalized_package_paths=tuple(self.session.sample_package_dirs),
                output_root=self.session.workspace_root,
                created_by=self._annotator_identity(),
            )
        except (OSError, ValueError, RuntimeError) as err:
            self._say("runtime_error", user_facing_failure(
                "Building the annotated data folder",
                err,
                authored=_PACKAGE_AUTHORED,
            ))
            self.refresh_build_controls()
            return
        self.session.annotated_data_root = result.root
        self._say(
            "training_event",
            f"Built: {_counted(result.package_count, 'image')}.",
            listed=[str(result.root)],
            list_title="Data folder",
        )
        self.refresh_build_controls()

    def _create_transport_zip(self) -> None:
        issue = self._annotated_data_zip_issue()
        if issue is not None:
            self._say("runtime_error", issue)
            self.refresh_build_controls()
            return
        assert self.session.annotated_data_root is not None
        try:
            zip_path = create_annotated_data_zip(self.session.annotated_data_root)
        except (OSError, ValueError, RuntimeError) as err:
            self._say(
                "runtime_error",
                user_facing_failure("Packing the data folder for sending", err),
            )
            self.refresh_build_controls()
            return
        self._say(
            "training_event",
            "Packed for sending.",
            listed=[str(zip_path)],
            list_title="File to send",
        )
        self.refresh_build_controls()

    def refresh_build_controls(self) -> None:
        """Enable Build and Pack for sending, or say in each one's tooltip why it is disabled.

        Called whenever something they depend on changes: the table of
        packages, a build or packing finishing, or the annotator name a build
        records, which is set outside this tab.
        """

        build_issue = self._annotated_data_build_issue()
        target = target_annotated_data_root(self.session.workspace_root)
        # Neither starts while a registration is checking packages.
        self.build_annotated_data_button.setEnabled(build_issue is None and not self.is_registering())
        self.build_annotated_data_button.setToolTip(
            (
                f"Copy the registered finalized images into the training data folder ({target})."
            )
            if build_issue is None
            else build_issue
        )
        zip_issue = self._annotated_data_zip_issue()
        self.create_zip_button.setEnabled(zip_issue is None and not self.is_registering())
        if zip_issue is not None:
            zip_tooltip = zip_issue
        else:
            zip_path = Path(self.session.annotated_data_root).with_suffix(".zip")
            zip_tooltip = (
                f"Pack the training data folder into one file to send ({zip_path})."
            )
        self.create_zip_button.setToolTip(zip_tooltip)

    def _annotated_data_zip_issue(self) -> str | None:
        root = self.session.annotated_data_root
        if root is None:
            return "Build the data folder first."
        root = Path(root)
        if not root.exists():
            return "The built folder is gone. Build it again."
        if not (root / "dataset.yaml").exists():
            return "The built folder is incomplete. Build it again."
        if not (root / "annotated-data.yaml").exists():
            return "The built folder is incomplete. Build it again."
        # Said before the click: the packer replaces only a .zip file it made.
        destination_issue = annotated_data_zip_destination_issue(root.with_suffix(".zip"))
        if destination_issue is not None:
            return destination_issue[:1].upper() + destination_issue[1:]
        return None

    def _annotated_data_build_issue(self) -> str | None:
        if not self.session.sample_package_dirs:
            return "Register saved images first."
        for package_dir in self.session.sample_package_dirs:
            # The gate's verdict, reused while the package's files are unchanged.
            failure = finalized_package_verdict(package_dir).failure
            if isinstance(failure, FinalizedPackagePixelSizeOutOfRange):
                # The package is finalized; what keeps it out is its pixel size.
                # The refusal is a clause written for the person; the note
                # ends it with one full stop whatever its own ending.
                reason = str(failure).strip().rstrip(".")
                return (
                    f"Registered package {Path(package_dir).name} cannot be included: "
                    f"{reason}."
                )
            if failure is not None:
                return f"The registered package {Path(package_dir).name} is not finalized."
        if not (self._annotator_identity() or "").strip():
            return (
                "Add your name in Settings to build."
            )
        # Said before the click: the builder replaces only a folder it built.
        destination_issue = annotated_data_destination_issue(
            target_annotated_data_root(self.session.workspace_root)
        )
        if destination_issue is not None:
            return destination_issue[:1].upper() + destination_issue[1:]
        return None

    def _assign_annotator(self) -> None:
        value, ok = QInputDialog.getText(self, "Assign annotator", "Annotator")
        if ok:
            self._apply_batch_result(
                self.batch_ops.assign_annotator(
                    self._selected_package_dirs(),
                    annotator=value,
                )
            )

    def _set_condition(self) -> None:
        value, ok = QInputDialog.getText(self, "Set condition", "Condition")
        if ok:
            self._apply_batch_result(
                self.batch_ops.set_condition(
                    self._selected_package_dirs(),
                    condition=value,
                )
            )

    def _set_replicate(self) -> None:
        value, ok = QInputDialog.getText(self, "Set replicate", "Replicate")
        if ok:
            self._apply_batch_result(
                self.batch_ops.set_replicate(
                    self._selected_package_dirs(),
                    replicate_id=value,
                )
            )

    def _set_microscope(self) -> None:
        value, ok = QInputDialog.getText(self, "Set microscope", "Microscope")
        if ok:
            self._apply_batch_result(
                self.batch_ops.set_microscope(
                    self._selected_package_dirs(),
                    microscope=value,
                )
            )

    def _mark_for_re_review(self) -> None:
        self._apply_batch_result(
            self.batch_ops.mark_for_re_review(self._selected_package_dirs())
        )

    def _run_inference(self) -> None:
        self._apply_batch_result(
            self.batch_ops.run_inference(self._selected_package_dirs())
        )

    def _export_finalized(self) -> None:
        self._apply_batch_result(
            self.batch_ops.export_finalized(self._selected_package_dirs())
        )

    def _apply_batch_result(self, result: BatchOpResult) -> None:
        source = "runtime_error" if result.failed else "training_event"
        self._emit_status(source, result.message)
        if result.changed_sample_ids:
            self._reload_rows_from_session()
            # What a package records changed (its review state, say), which
            # the readiness counts read.
            self.packages_changed.emit()

    def _display_rows(self) -> list[CohortSampleRow | str]:
        if self._state.group_by == "none":
            return list(self._state.filtered_rows())
        display: list[CohortSampleRow | str] = []
        for group_name, rows in self._state.grouped_rows():
            heading = _GROUP_BY_LABELS[self._state.group_by]
            if self._state.group_by == "state" or group_name == "unassigned":
                group_name = _STATE_LABELS.get(group_name, group_name)
            display.append(f"{heading}: {group_name}")
            display.extend(rows)
        return display

    def filtered_package_dirs(self) -> tuple[Path, ...]:
        """Package directories selected by the current Corpus filters."""

        return self.selection.filtered_package_dirs()

    def _show_context_menu(self, position) -> None:
        row_index = self.table.rowAt(position.y())
        if row_index < 0:
            return
        sample_item = self.table.item(row_index, self.column_index("sample_id"))
        if sample_item is None:
            return
        package_dir = self._row_paths_by_image_key.get(str(sample_item.data(Qt.UserRole)))
        sample_id = sample_item.text()
        if package_dir is None:
            self._emit_status("training_event", "Group rows do not have sample actions.")
            return
        menu = QMenu(self)
        open_action = menu.addAction("Open")
        open_action.setEnabled(self._can_open_sample())
        provenance_action = menu.addAction("Show details")
        folder_action = menu.addAction("Open package folder")
        rereview_action = menu.addAction("Mark for re-review")
        if str(sample_item.data(Qt.UserRole)) == self._current_image_key():
            rereview_action.setEnabled(False)
            rereview_action.setToolTip(
                "Close the open image to include it."
            )
        elif package_is_finalized(package_dir):
            rereview_action.setEnabled(False)
            rereview_action.setToolTip(
                "These images are saved for training; change their details in "
                "Masks › Save for training."
            )
        else:
            rereview_action.setEnabled(True)
        chosen = self._exec_context_menu(menu, position)
        if chosen is None or not chosen.isEnabled():
            return
        if chosen is open_action:
            self.open_row(row_index)
        elif chosen is provenance_action:
            try:
                package = load_sample_package(package_dir)
                summary = sample_provenance_summary(package)
            except (OSError, ValueError) as err:
                self._emit_status("runtime_error", user_facing_failure(
                    f"Reading provenance for {sample_id}",
                    err,
                    authored=_PACKAGE_AUTHORED,
                ))
                return
            message = "\n".join(f"{label}: {value}" for label, value in summary)
            QMessageBox.information(
                self,
                f"Provenance: {sample_id}",
                message,
            )
            self._emit_status("training_event", f"Shown provenance for {sample_id}.")
        elif chosen is folder_action:
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(package_dir)))
            if not opened:
                self._emit_status("runtime_error", f"Could not open package folder: {package_dir}")
                return
            self._emit_status("training_event", f"Opened package folder: {package_dir}")
        elif chosen is rereview_action:
            self._apply_batch_result(
                self.batch_ops.mark_for_re_review((package_dir,))
            )

    def _exec_context_menu(self, menu: QMenu, position):
        return menu.exec(self.table.viewport().mapToGlobal(position))

    def _confirm(self, message: str) -> bool:
        return (
            QMessageBox.question(
                self,
                "Confirm batch operation",
                message,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )


def _display_value(row: CohortSampleRow, column_name: str) -> str:
    value = getattr(row, column_name)
    if value is None:
        return ""
    if column_name == "state_pills":
        return ", ".join(_STATE_LABELS.get(str(item), str(item)) for item in value)
    if isinstance(value, tuple):
        return ", ".join(str(item) for item in value)
    return str(value)
