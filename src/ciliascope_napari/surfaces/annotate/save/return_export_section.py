"""Save-tab section for exporting finalized annotation packages."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from pathlib import Path

from qtpy.compat import isalive
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.provenance import is_unacceptable_annotator_identity, named_source_lab
from ciliascope.finalization.annotated_export import (
    ExportError,
    ExportResult,
    LedgerCorruptError,
    MissingAnnotatorIdentity,
    MissingSourceLab,
    NoSamplesToExport,
    PartialLedgerWriteError,
    SkippedPackage,
    export_annotated_data,
    finalizing_would_give_something_to_export,
    package_named,
    packages_in_need_of_repair,
)
from ciliascope.io.package.inventory import (
    ExportHistoryState,
    InventoryIssueKind,
    PackageMetadataState,
    WorkspaceInventory,
    read_workspace_inventory,
)
from ciliascope.io.package.package_faults import manifest_fault
from ciliascope.io.workspace.audit_events import record_export
from ciliascope.io.workspace.ledger import reset_workspace_ledger
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.preferences.annotator_copy import annotator_identity_instruction
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.labeled_rows import LabeledLineEditRow
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_status_tier,
)
from ciliascope_napari.shared.copy.failure_text import (
    plain_failure_reason,
    user_facing_failure,
)
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.names_list import ShowListButton, reasons_sentence
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.surfaces.annotate.save.export_result_block import (
    LONGEST_RUN_IN_EXPORT_SECTION,
    ExportResultBlock,
)


def _human_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} bytes"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


# Export is refused until the annotator's name is entered; the sentence names
# Settings, where the Annotator field is.
ENTER_NAME_BEFORE_EXPORTING = annotator_identity_instruction("exporting")
# Export is refused until the lab sending it is named in the Lab field.
NAME_LAB_BEFORE_EXPORTING = "Enter your lab to enable export."
_LAB_FIELD_TOOLTIP = "The lab sending these annotations; remembered for later exports."
# The title of the window that lists every package an export left out.
LEFT_OUT_LIST_TITLE = "Images left out of the export"


def _images(count: int) -> str:
    return "image" if count == 1 else "images"


def _was(count: int) -> str:
    return "was" if count == 1 else "were"


def left_out_lines(skipped_packages: tuple[SkippedPackage, ...]) -> list[str]:
    """One count-first sentence for each kind of package an export left out.

    A package that was never finalized is unfinished work; the rest need
    repair, and their reasons are counted, the most frequent first. The packages themselves are named in
    the list behind the result's Show list button (:func:`left_out_list`).
    """

    lines: list[str] = []
    never_finalized = [skipped for skipped in skipped_packages if skipped.never_finalized]
    if never_finalized:
        count = len(never_finalized)
        lines.append(f"{count} {_images(count)} not finalized {_was(count)} left out.")
    in_need_of_repair = packages_in_need_of_repair(skipped_packages)
    if in_need_of_repair:
        count = len(in_need_of_repair)
        reasons = reasons_sentence(
            skipped.explanation or skipped.reason for skipped in in_need_of_repair
        )
        lines.append(
            f"{count} {_images(count)} {'needs' if count == 1 else 'need'} repair: {reasons}."
        )
    return lines


def left_out_list(skipped_packages: tuple[SkippedPackage, ...]) -> list[str]:
    """Every package an export left out, by folder and place, with why."""

    def why(skipped: SkippedPackage) -> str:
        if skipped.never_finalized:
            return "not finalized"
        return (skipped.explanation or skipped.reason).strip().rstrip(".")

    return [f"{skipped.named}: {why(skipped)}" for skipped in skipped_packages]


def _success_body(result: ExportResult) -> str:
    lines = [
        f"Exported {result.sample_count} {_images(result.sample_count)} "
        f"({_human_size(result.size_bytes)})."
    ]
    lines.extend(left_out_lines(result.skipped_packages))
    if result.warnings:
        lines.append(some_names((f"Warning: {warning}" for warning in result.warnings), separator="\n"))
    return "\n".join(lines)


def _reexport_label(eligible_count: int) -> str:
    """The re-export button's text, naming how many images it writes."""

    if eligible_count == 0:
        return "Re-export all finalized images"
    if eligible_count == 1:
        return "Re-export the 1 finalized image"
    return f"Re-export all {eligible_count} finalized images"


def _turned_away(skipped_packages: tuple[SkippedPackage, ...]) -> list[SkippedPackage]:
    """The left-out packages an export warns about: those in need of repair.

    A package that was never finalized is not among them. It is left out
    as any unfinished work is, and the result says so without a warning.
    """

    return [skipped for skipped in skipped_packages if not skipped.never_finalized]


def _keys_tooltip(skipped_packages: tuple[SkippedPackage, ...]) -> str:
    """The inventory's key of each package an export left out, for a tooltip.

    The key is what the export history and the command's output know a
    package by; the sentence on the page counts them.
    """

    if not skipped_packages:
        return ""
    return "Package keys:\n" + some_names(
        (f"{skipped.rel_path}: {skipped.stable_key}" for skipped in skipped_packages),
        shown=TOOLTIP_NAMES_SHOWN,
        separator="\n",
    )


_REEXPORT_TOOLTIP = "Write one export file with every finalized image, even ones already exported."
_FINALIZE_TO_EXPORT = "Finalize an image to enable export."
_REPAIR_TO_EXPORT = "Repair the images listed above to enable export."

_UNEXPECTED_EXPORT_ERROR = (
    "An unexpected error stopped the export; the details are in the session log."
)


class _ExportWorkerFailed(Exception):
    """A fault of the export itself, carrying the worker's plain sentence for it."""

    def __init__(self, sentence: str) -> None:
        super().__init__(sentence)
        # Already in plain words: the background runner put the error itself
        # in the session log.
        self.sentence = sentence


class ReturnExportSection(SectionGroup):
    def __init__(
        self,
        *,
        workspace_root: Path | None,
        annotator_identity: str | None,
        packages_dir: Path | None = None,
        annotator_identity_provider: Callable[[], str | None] | None = None,
        source_lab_provider: Callable[[], str | None] | None = None,
        remember_source_lab: Callable[[str | None], object] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Export annotations", "", parent)
        self._workspace_root = Path(workspace_root) if workspace_root else None
        # The folder finalization writes packages to; None means the
        # workspace's own ``packages`` folder.
        self._packages_dir = Path(packages_dir) if packages_dir else None
        self._export_thread = None
        self._annotator_identity = annotator_identity
        self._annotator_identity_provider = annotator_identity_provider
        # Where the lab entered on the form is remembered between exports;
        # without one, the field holds it for this form only.
        self._remember_source_lab = remember_source_lab
        self._last_inventory: WorkspaceInventory | None = None
        # Whether the last inventory read had finalized images and nothing
        # new to export; Advanced, which holds Re-export all, opens when
        # that becomes so.
        self._nothing_new_to_export = False
        self._inventory_refresh_epoch = 0
        self._inventory_refresh_running = False
        self._inventory_refresh_queued = False

        layout = self.layout()
        layout.setSpacing(tokens.control_gap_px)

        # The lab sending the export, asked here because the export is
        # what carries it; the button stays disabled until it is entered.
        self.source_lab_row = LabeledLineEditRow("Lab", _LAB_FIELD_TOOLTIP, parent=self)
        self.source_lab_row.line_edit.setPlaceholderText("Your lab's name")
        remembered = source_lab_provider() if source_lab_provider is not None else None
        self.source_lab_row.line_edit.setText(named_source_lab(remembered) or "")
        layout.addWidget(self.source_lab_row)

        self.primary_button = set_button_role(
            QPushButton("Export annotations", self),
            "primary",
        )
        self.primary_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(self.primary_button)
        self.primary_button.clicked.connect(self._export_new_samples)
        layout.addWidget(self.primary_button)

        # One line: how many images are finalized, and how many of them
        # have not been exported yet.
        self.finalized_label = set_status_tier(
            self._add_state_label(layout), "neutral"
        )
        # Shown only while the workspace holds packages that were never
        # finalized: they are not among the count above and cannot be
        # exported until they are saved for training.
        self.not_finalized_label = set_status_tier(
            self._add_state_label(layout), "neutral"
        )
        self.not_finalized_label.setVisible(False)

        # Packages left out of every export until they are repaired, counted
        # by reason; each by name behind the button under the line.
        self.rejected_label = set_status_tier(
            self._add_state_label(layout), "warning"
        )
        self.rejected_label.setVisible(False)
        self.rejected_list_button = ShowListButton(self)
        layout.addWidget(self.rejected_list_button)

        # Says only that reading the packages folder failed; why the buttons
        # are unavailable is in their tooltips.
        self.status_label = QLabel("", self)
        self.status_label.setProperty("ciliascope_text_role", "helper")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        allow_narrow_width(self.status_label)
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)

        self.result_block = ExportResultBlock(self)
        layout.addWidget(self.result_block)

        self.advanced_toggle = QToolButton(self)
        self.advanced_toggle.setText("Advanced")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setArrowType(Qt.RightArrow)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced_toggle.toggled.connect(self._set_advanced_visible)
        self.source_lab_row.line_edit.textChanged.connect(self._on_source_lab_edited)
        self.source_lab_row.text_submitted.connect(self._remember_entered_lab)
        allow_narrow_width(self.advanced_toggle)
        layout.addWidget(self.advanced_toggle)

        self.advanced_frame = QFrame(self)
        allow_narrow_width(self.advanced_frame)
        advanced_layout = QVBoxLayout(self.advanced_frame)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setSpacing(tokens.control_gap_px)
        self.reexport_all_button = set_button_role(
            QPushButton(_reexport_label(0), self.advanced_frame),
            "secondary",
        )
        self.reexport_all_button.setToolTip(_REEXPORT_TOOLTIP)
        self.reexport_all_button.clicked.connect(self._export_all_samples)
        allow_narrow_width(self.reexport_all_button)
        advanced_layout.addWidget(self.reexport_all_button)
        layout.addWidget(self.advanced_frame)
        self._set_advanced_visible(False)

        if self._workspace_root is None:
            self.hide()
        self.refresh()

    def _add_state_label(self, layout: QVBoxLayout) -> QLabel:
        label = QLabel("", self)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        allow_narrow_width(label)
        layout.addWidget(label)
        return label

    def current_source_lab(self) -> str | None:
        """The lab entered on the form, or ``None`` while none is named."""

        return named_source_lab(self.source_lab_row.line_edit.text())

    def _on_source_lab_edited(self, _text: str) -> None:
        # The buttons follow the field as it is typed in; the inventory they
        # count from is the one last read.
        if self._last_inventory is not None:
            self._apply_inventory(self._last_inventory)

    def _remember_entered_lab(self, _text: str) -> None:
        if self._remember_source_lab is None:
            return
        lab = self.current_source_lab()
        if lab is None:
            return
        try:
            self._remember_source_lab(lab)
        except (OSError, ValueError) as exc:
            # The export still names the lab in the field; only remembering
            # it for the next export failed.
            user_facing_failure("Remembering the lab", exc)

    def is_inert_for_no_workspace(self) -> bool:
        return self._workspace_root is None

    def set_workspace_root(
        self,
        workspace_root: Path | None,
        packages_dir: Path | None = None,
    ) -> None:
        """Update the workspace and the packages folder this section exports from.

        ``packages_dir`` is the folder finalization writes packages to;
        None means ``<workspace_root>/packages``.
        """
        next_root = Path(workspace_root) if workspace_root else None
        next_packages = Path(packages_dir) if packages_dir else None
        if next_root == self._workspace_root and next_packages == self._packages_dir:
            return
        self._workspace_root = next_root
        self._packages_dir = next_packages
        self._last_inventory = None
        if self._workspace_root is None:
            self.hide()
            self._inventory_refresh_epoch += 1
            self.refresh()
        else:
            self.show()
            self.refresh_async()
        self.result_block.dismiss()

    def refresh(self) -> None:
        if self._workspace_root is None:
            self.primary_button.setEnabled(False)
            self.primary_button.setToolTip("Open a workspace to enable export.")
            self.reexport_all_button.setEnabled(False)
            self.reexport_all_button.setToolTip(
                "Open a workspace to enable export."
            )
            self.finalized_label.setText("")
            self.not_finalized_label.setText("")
            self.not_finalized_label.setVisible(False)
            self.rejected_label.setText("")
            self.rejected_label.setVisible(False)
            self.rejected_list_button.set_list("", ())
            self._set_status_text("")
            return

        inventory = read_workspace_inventory(
            self._workspace_root, packages_dir=self._packages_dir
        )
        self._apply_inventory(inventory)

    def refresh_async(self) -> None:
        """Refresh package metadata without blocking the Qt event loop."""

        if self._workspace_root is None:
            self.refresh()
            return
        self._inventory_refresh_epoch += 1
        if self._inventory_refresh_running:
            self._inventory_refresh_queued = True
            return
        self._start_inventory_refresh()

    def _start_inventory_refresh(self) -> None:
        root = self._workspace_root
        if root is None:
            self.refresh()
            return
        packages_dir = self._packages_dir
        epoch = self._inventory_refresh_epoch
        self._inventory_refresh_running = True
        self._inventory_refresh_queued = False
        owner_ref = weakref.ref(self)

        def done(inventory: WorkspaceInventory) -> None:
            owner = owner_ref()
            if owner is None or not isalive(owner):
                return
            owner._finish_inventory_refresh(
                epoch=epoch,
                root=root,
                inventory=inventory,
            )

        def failed(message: str) -> None:
            owner = owner_ref()
            if owner is None or not isalive(owner):
                return
            owner._fail_inventory_refresh(epoch=epoch, root=root, message=message)

        run_in_background(
            lambda: read_workspace_inventory(root, packages_dir=packages_dir),
            done,
            failed,
        )

    def _finish_inventory_refresh(
        self,
        *,
        epoch: int,
        root: Path,
        inventory: WorkspaceInventory,
    ) -> None:
        self._inventory_refresh_running = False
        if epoch == self._inventory_refresh_epoch and root == self._workspace_root:
            self._apply_inventory(inventory)
        self._start_queued_inventory_refresh_if_needed()

    def _fail_inventory_refresh(
        self,
        *,
        epoch: int,
        root: Path,
        message: str,
    ) -> None:
        self._inventory_refresh_running = False
        if epoch == self._inventory_refresh_epoch and root == self._workspace_root:
            self._set_status_text(f"Could not read the packages folder: {message}")
            self.primary_button.setEnabled(False)
            self.reexport_all_button.setEnabled(False)
        self._start_queued_inventory_refresh_if_needed()

    def _start_queued_inventory_refresh_if_needed(self) -> None:
        if self._inventory_refresh_queued and self._workspace_root is not None:
            self._start_inventory_refresh()

    def _apply_inventory(self, inventory: WorkspaceInventory) -> None:
        self._apply_inventory_state(inventory)
        if self._export_thread is not None and self._export_thread.isRunning():
            # An inventory refresh that lands mid-export must not hand the
            # user a second click before the first export finishes.
            for button in (self.primary_button, self.reexport_all_button):
                button.setEnabled(False)
                button.setToolTip("Wait for the current export to finish.")

    def _apply_inventory_state(self, inventory: WorkspaceInventory) -> None:
        self._last_inventory = inventory
        # A package is counted as finalized, and offered for export, only
        # when its manifest holds a finalization record. One that reads and
        # holds none is unfinished work; one whose metadata was rejected is
        # listed with its reason and needs repair.
        rejected_count = sum(
            record.state is PackageMetadataState.METADATA_REJECTED
            for record in inventory.records
        )
        not_finalized_count = sum(
            record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
            and not record.carries_finalization_record
            for record in inventory.records
        )
        # With nothing ready to export, repair is the way forward only when
        # every package found is a listed one; with unfinished packages
        # present, finalizing one is.
        only_repair_helps = bool(rejected_count) and not not_finalized_count
        eligible_count = sum(
            record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
            and record.carries_finalization_record
            for record in inventory.records
        )
        self._render_inventory(inventory, eligible_count=eligible_count)
        self._set_status_text("")
        if self._export_thread is None or not self._export_thread.isRunning():
            # A running re-export reads "Exporting…" until it finishes.
            self.reexport_all_button.setText(_reexport_label(eligible_count))
        self.reexport_all_button.setEnabled(eligible_count > 0)
        self.reexport_all_button.setToolTip(_REEXPORT_TOOLTIP)

        annotator_identity = self._current_annotator_identity()
        if not annotator_identity or is_unacceptable_annotator_identity(
            annotator_identity
        ):
            identity_tooltip = ENTER_NAME_BEFORE_EXPORTING
            self.primary_button.setEnabled(False)
            self.primary_button.setToolTip(identity_tooltip)
            self.reexport_all_button.setEnabled(False)
            self.reexport_all_button.setToolTip(identity_tooltip)
            return
        if self.current_source_lab() is None:
            self.primary_button.setEnabled(False)
            self.primary_button.setToolTip(NAME_LAB_BEFORE_EXPORTING)
            self.reexport_all_button.setEnabled(False)
            self.reexport_all_button.setToolTip(NAME_LAB_BEFORE_EXPORTING)
            return

        history_unknown = inventory.export_history_state is ExportHistoryState.UNKNOWN
        new_count = inventory.not_yet_returned_count or 0
        nothing_new = not history_unknown and eligible_count > 0 and new_count == 0
        if nothing_new and not self._nothing_new_to_export:
            # Everything finalized was exported before: Re-export all is the
            # one export left, so the section it sits in is opened.
            self.expand_advanced()
        self._nothing_new_to_export = nothing_new
        if eligible_count == 0:
            self.primary_button.setEnabled(False)
            blocked = _REPAIR_TO_EXPORT if only_repair_helps else _FINALIZE_TO_EXPORT
            self.primary_button.setToolTip(blocked)
            self.reexport_all_button.setToolTip(blocked)
            return
        if history_unknown:
            self.primary_button.setEnabled(True)
            self.primary_button.setToolTip(
                "Reset the unreadable export history and export every finalized image."
            )
            return
        if new_count == 0:
            self.primary_button.setEnabled(False)
            self.primary_button.setToolTip("Nothing new to export.")
            return

        self.primary_button.setEnabled(True)
        self.primary_button.setToolTip(
            f"Export the {new_count} finalized {_images(new_count)} not exported yet, "
            "from every run, into one file."
        )

    def _set_status_text(self, text: str) -> None:
        """Show ``text`` on the status line, hiding the line while it is empty."""

        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def _render_inventory(
        self,
        inventory: WorkspaceInventory,
        *,
        eligible_count: int,
    ) -> None:
        finalized_count = sum(
            record.carries_finalization_record for record in inventory.records
        )
        not_finalized_count = sum(
            record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
            and not record.carries_finalization_record
            for record in inventory.records
        )
        not_exported = (
            "not exported yet: unknown"
            if inventory.export_history_state is ExportHistoryState.UNKNOWN
            else f"{inventory.not_yet_returned_count or 0} not exported yet"
        )
        self.finalized_label.setText(
            f"{finalized_count} finalized {_images(finalized_count)}, {not_exported}."
        )
        self.not_finalized_label.setText(
            f"{not_finalized_count} {_images(not_finalized_count)} not finalized."
            if not_finalized_count
            else ""
        )
        self.not_finalized_label.setVisible(bool(not_finalized_count))

        rejected_keys = {
            record.stable_key
            for record in inventory.records
            if record.state is PackageMetadataState.METADATA_REJECTED
        }
        rejected_issues = [
            issue
            for issue in inventory.issues
            if issue.stable_key in rejected_keys
        ]
        if not rejected_issues:
            self.rejected_label.setText("")
            self.rejected_label.setVisible(False)
            self.rejected_list_button.set_list("", ())
            return
        workspace_root = self._workspace_root
        reasons: list[str] = []
        listed: list[str] = []
        for issue in rejected_issues:
            try:
                display_path = issue.path.relative_to(workspace_root).as_posix()
            except ValueError:
                display_path = issue.path.as_posix()
            # A manifest that cannot be read is said in words about the
            # package; the inventory's reason for it is the parser's report,
            # with its line and column.
            damaged_manifest = (
                manifest_fault(issue.path)
                if issue.kind is InventoryIssueKind.MALFORMED_MANIFEST
                else None
            )
            reason = (damaged_manifest or issue.reason).strip().rstrip(".")
            reasons.append(reason)
            # Named as a person knows the package; its key is in the tooltip.
            listed.append(f"{package_named(display_path)}: {reason}")
        count = len(rejected_issues)
        self.rejected_label.setText(
            breakable(
                # These packages are left out of every export, each for its
                # reason; the reasons are counted, the packages listed.
                f"{count} {_images(count)} left out of export: {reasons_sentence(reasons)}.",
                longest_run=LONGEST_RUN_IN_EXPORT_SECTION,
            )
        )
        self.rejected_label.setToolTip(
            "Package keys:\n"
            + some_names(
                (f"{issue.path.name}: {issue.stable_key}" for issue in rejected_issues),
                shown=TOOLTIP_NAMES_SHOWN,
                separator="\n",
            )
        )
        self.rejected_label.setVisible(True)
        self.rejected_list_button.set_list(LEFT_OUT_LIST_TITLE, listed)

    def _export_new_samples(self) -> None:
        self._run_export(include_all=False)

    def _export_all_samples(self) -> None:
        self._run_export(include_all=True)

    def _current_annotator_identity(self) -> str | None:
        if self._annotator_identity_provider is None:
            return self._annotator_identity
        identity = self._annotator_identity_provider()
        if identity is None:
            return None
        return identity.strip()

    def _run_export(
        self,
        *,
        include_all: bool,
        button: QPushButton | None = None,
    ) -> None:
        if self._workspace_root is None:
            return
        # button is supplied by the ledger-recovery re-entry so the visible
        # status updates land on the control the user actually clicked,
        # rather than the Advanced re-export button the user never saw.
        if button is None:
            button = (
                self.reexport_all_button if include_all else self.primary_button
            )
        annotator_identity = self._current_annotator_identity()
        if not annotator_identity or is_unacceptable_annotator_identity(
            annotator_identity
        ):
            self._show_export_error(
                MissingAnnotatorIdentity(
                    "Annotator identity is required for export."
                ),
                originating_button=button,
            )
            return
        source_lab = self.current_source_lab()
        if source_lab is None:
            self._show_export_error(
                MissingSourceLab("The lab sending the export is required."),
                originating_button=button,
            )
            return
        self._remember_entered_lab(source_lab)
        if self._export_thread is not None and self._export_thread.isRunning():
            self.result_block.show_warning(
                title="Export already running",
                body="Wait for the current export to finish.",
            )
            return
        original_text = button.text()
        button.setEnabled(False)
        button.setText("Exporting…")
        workspace_root = self._workspace_root
        packages_dir = self._packages_dir

        def call() -> tuple[str, object]:
            try:
                return (
                    "ok",
                    export_annotated_data(
                        workspace_root=workspace_root,
                        annotator_identity=annotator_identity,
                        source_lab=source_lab,
                        packages_dir=packages_dir,
                        include_all=include_all,
                        record_export_event=record_export,
                    ),
                )
            except (ExportError, OSError) as exc:
                return ("error", exc)
            except (ImportError, RuntimeError, TypeError, ValueError) as exc:
                # Expected data/runtime failures must not escape into Qt's
                # event loop on Windows. Surface them inline and retain the
                # traceback for a console-attached run.
                import traceback

                traceback.print_exc()
                return ("error", exc)

        owner_ref = weakref.ref(self)

        def done(outcome: object) -> None:
            owner = owner_ref()
            if owner is None or not isalive(owner):
                return
            owner._export_thread = None
            kind, value = outcome
            button.setText(original_text)
            if kind == "error":
                owner._show_export_error(value, originating_button=button)
            else:
                owner._show_export_success(value)
            owner.refresh_async()

        def failed(message: str) -> None:
            # Only a bug in ``call`` itself lands here; the export errors are
            # caught inside the worker and returned as an outcome.
            owner = owner_ref()
            if owner is None or not isalive(owner):
                return
            owner._export_thread = None
            button.setText(original_text)
            owner._show_export_error(
                _ExportWorkerFailed(message), originating_button=button
            )
            owner.refresh_async()

        self._export_thread = run_in_background(call, done, failed)

    def active_export_thread(self):
        """The live export QThread, or None. The close path joins it so the
        dock cannot tear down while annotation files are still being written."""

        thread = self._export_thread
        if thread is not None and thread.isRunning():
            return thread
        return None

    def _show_export_success(self, result: ExportResult) -> None:
        body = _success_body(result)
        show = (
            self.result_block.show_warning
            if _turned_away(result.skipped_packages)
            else self.result_block.show_success
        )
        show(
            title="Annotations exported",
            body=body,
            open_folder_path=result.zip_path.parent,
            detail_tooltip=_keys_tooltip(result.skipped_packages),
            listed=left_out_list(result.skipped_packages),
            list_title=LEFT_OUT_LIST_TITLE,
        )

    def _show_export_error(
        self,
        exc: BaseException,
        *,
        originating_button: QPushButton | None = None,
    ) -> None:
        if isinstance(exc, LedgerCorruptError):
            self._show_ledger_recovery_prompt(
                exc, originating_button=originating_button
            )
            return
        if isinstance(exc, PartialLedgerWriteError):
            # The export file is written whole; only the record of which
            # images it holds is short, so those go out again next time.
            count = len(exc.unrecorded_sample_ids)
            self.result_block.show_warning(
                title="Annotations exported",
                body=(
                    f"Exported, but {count} {_images(count)} {_was(count)} not marked as "
                    f"sent; {'it' if count == 1 else 'they'} will be included next time."
                ),
                open_folder_path=exc.result.zip_path.parent,
                listed=exc.unrecorded_sample_ids,
                list_title="Images not marked as sent",
            )
            return
        if isinstance(exc, NoSamplesToExport):
            # "Finalize one first" is said when finalizing is what the person
            # can do: no package was turned away, or one of them was never
            # finalized. For packages in need of repair the sentences alone
            # say why each was left out.
            sentences = ["No finalized images to export yet."]
            sentences.extend(left_out_lines(exc.skipped_packages))
            if finalizing_would_give_something_to_export(exc.skipped_packages):
                sentences.append("Finalize an image first.")
            body = " ".join(sentences)
        elif isinstance(exc, MissingAnnotatorIdentity):
            body = ENTER_NAME_BEFORE_EXPORTING
        elif isinstance(exc, MissingSourceLab):
            body = NAME_LAB_BEFORE_EXPORTING
        elif isinstance(exc, OSError):
            exports_path = (
                self._workspace_root / "exports"
                if self._workspace_root is not None
                else "the exports folder"
            )
            # The cause in plain words; the error itself, with its code and
            # the path of the file, goes to the session log.
            user_facing_failure("Writing the export file", exc)
            reason = plain_failure_reason(exc)
            body = (
                f"Could not write the export file to {exports_path}"
                f"{f': {reason}' if reason else ''}. "
                "Check that the folder is writable and has enough free space, "
                "then try again."
            )
        elif isinstance(exc, _ExportWorkerFailed):
            # A fault of the export itself: the worker gives the cause in
            # plain words, or says that only the session log has it.
            reason = exc.sentence
            body = (
                _UNEXPECTED_EXPORT_ERROR
                if reason == "details are in the session log."
                else f"{reason[:1].upper()}{reason[1:]}"
            )
        else:
            user_facing_failure("Export", exc)
            reason = plain_failure_reason(exc)
            body = (
                f"{reason[:1].upper()}{reason[1:]}."
                if reason
                else _UNEXPECTED_EXPORT_ERROR
            )
        skipped = tuple(getattr(exc, "skipped_packages", ()))
        self.result_block.show_error(
            title="Export failed",
            body=body,
            detail_tooltip=_keys_tooltip(skipped),
            listed=left_out_list(skipped),
            list_title=LEFT_OUT_LIST_TITLE,
        )

    def _show_ledger_recovery_prompt(
        self,
        exc: LedgerCorruptError,
        *,
        originating_button: QPushButton | None = None,
    ) -> None:
        # Resetting keeps the unreadable file beside the new history; the
        # finalized images are not touched.

        def on_reset() -> None:
            self._run_ledger_reset(originating_button=originating_button)

        self.result_block.show_recovery_prompt(
            title="Export history unreadable",
            body="Export history is damaged. Reset it and export all finalized images?",
            on_reset=on_reset,
        )

    def _run_ledger_reset(
        self,
        *,
        originating_button: QPushButton | None,
    ) -> None:
        if self._workspace_root is None:
            return
        try:
            reset_workspace_ledger(self._workspace_root)
        except OSError as reset_exc:
            # Recovery itself can fail (workspace folder read-only, the
            # .broken target locked by another process). Surface it inline
            # rather than letting the OSError propagate out of the click
            # handler: the corrupt ledger is preserved on disk because the
            # rename never landed.
            body = user_facing_failure("Resetting the export history", reset_exc)
            self.result_block.show_error(title="Reset failed", body=body)
            return
        self._run_export(include_all=True, button=originating_button)

    def _set_advanced_visible(self, visible: bool) -> None:
        self.advanced_frame.setVisible(visible)
        self.advanced_toggle.setArrowType(
            Qt.DownArrow if visible else Qt.RightArrow
        )

    def expand_advanced(self) -> None:
        self.advanced_toggle.setChecked(True)

__all__ = ["ReturnExportSection"]
