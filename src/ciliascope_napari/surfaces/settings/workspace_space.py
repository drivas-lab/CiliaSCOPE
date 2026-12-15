"""Space the workspace takes per run, and the step that removes superseded copies.

Shown in Settings under the workspace folder. The sizes are measured off
the UI thread each time Settings is shown: the total, the largest runs, and
the rest counted in one row. **Free up space…** lists the superseded copies
it would remove, grouped by kind and named by run, and removes exactly that
list only when the person presses Remove; nothing is removed otherwise.
Which copies are superseded, and the removal itself, are the core's
(:mod:`ciliascope.cohort.workspace_cleanup`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.cohort.workspace_cleanup import (
    CLEANUP_KIND_WORDS,
    CleanupPlan,
    CleanupPlanChanged,
    CleanupResult,
    WorkspaceSize,
    plan_workspace_cleanup,
    remove_superseded_copies,
    workspace_size,
)
from ciliascope.name_lists import NAMES_SHOWN, TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    make_subsection_caption,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.elided_line import ElidedLine
from ciliascope_napari.shared.chrome.wrapping_controls import WrappingPushButton
from ciliascope_napari.shared.copy.sizes import human_size
from ciliascope_napari.shared.workers import run_in_background

REMOVE_COPIES_TEXT = "Free up space…"
# The largest runs listed by name; the rest are counted in one row.
RUNS_SHOWN = NAMES_SHOWN


def _copies(count: int) -> str:
    return f"{count} cop{'y' if count == 1 else 'ies'}"


class WorkspaceSpaceBlock(QWidget):
    """The workspace's space per run and the button that reviews superseded copies."""

    def __init__(
        self,
        *,
        workspace_root: Callable[[], Path],
        measurement_roots: Callable[[], Sequence[Path]],
        refusal: Callable[[], str | None],
        status: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEWorkspaceSpaceBlock")
        allow_narrow_width(self)
        self._workspace_root = workspace_root
        self._measurement_roots = measurement_roots
        self._refusal = refusal
        self._status = status
        self._measuring = False
        self._listing = False
        self._listing_note: QProgressDialog | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, tokens.related_group_gap_px, 0, 0)
        layout.setSpacing(tokens.control_gap_px)
        # The caption carries the total; one row per run follows it, the
        # run's name on the left and its size on the right. Each row is one
        # line whatever the name's length, so the list's height depends only
        # on how many runs there are, never on the dock's width, and no row
        # can be laid out over another while the page takes up a new height.
        self.total_label = make_subsection_caption("Space used", self)
        layout.addWidget(self.total_label)
        self.runs_grid = QGridLayout()
        self.runs_grid.setContentsMargins(0, 0, 0, 0)
        self.runs_grid.setHorizontalSpacing(tokens.field_gap_px)
        self.runs_grid.setVerticalSpacing(tokens.dense_row_gap_px)
        self.runs_grid.setColumnStretch(0, 1)
        layout.addLayout(self.runs_grid)
        self.no_runs_label = QLabel("No runs in this workspace yet.", self)
        self.no_runs_label.setProperty("ciliascope_text_role", "helper")
        self.no_runs_label.setWordWrap(True)
        allow_narrow_width(self.no_runs_label)
        self.no_runs_label.setVisible(False)
        layout.addWidget(self.no_runs_label)
        self._rows: list[tuple[ElidedLine, QLabel]] = []

        # The label takes a second line in the narrow dock rather than being cut.
        self.remove_copies_button = set_button_role(
            WrappingPushButton(REMOVE_COPIES_TEXT, self), "secondary"
        )
        self.remove_copies_button.setObjectName("CiliaSCOPERemoveSupersededCopiesButton")
        allow_narrow_width(self.remove_copies_button)
        layout.addWidget(self.remove_copies_button)
        self.remove_copies_button.clicked.connect(self.review_superseded_copies)
        self.refresh_enabled()

    # -- space --------------------------------------------------------------

    def measure(self) -> None:
        """Measure the workspace off the UI thread and show it when done."""

        if self._measuring:
            return
        self._measuring = True
        self.total_label.setText("Space used: measuring…")
        root = self._workspace_root()
        roots = tuple(self._measurement_roots())
        run_in_background(
            lambda: workspace_size(root, measurement_roots=roots),
            self._on_measured,
            self._on_measure_failed,
        )

    def show_size(self, size: WorkspaceSize) -> None:
        self.total_label.setText(f"Space used: {human_size(size.total_bytes)}")
        runs = sorted(size.runs, key=lambda entry: -entry.bytes)
        rows = [(f"Run {entry.run.name}", human_size(entry.bytes)) for entry in runs[:RUNS_SHOWN]]
        rest = runs[RUNS_SHOWN:]
        if rest:
            rows.append(
                (f"{len(rest)} more {'run' if len(rest) == 1 else 'runs'}",
                 human_size(sum(entry.bytes for entry in rest)))
            )
        # Saved training images, training data, saved comparisons and the trash.
        if size.other_bytes:
            rows.append(("Other files", human_size(size.other_bytes)))
        self._show_rows(rows)
        self.no_runs_label.setVisible(not rows)

    def listed_sizes(self) -> tuple[tuple[str, str], ...]:
        """Each row of the list as (what takes the space, how much), top to bottom."""

        return tuple((name.full_text(), amount.text()) for name, amount in self._rows)

    def _show_rows(self, rows: Sequence[tuple[str, str]]) -> None:
        for name, amount in self._rows:
            for label in (name, amount):
                self.runs_grid.removeWidget(label)
                label.hide()
                label.deleteLater()
        self._rows = []
        for index, (what, how_much) in enumerate(rows):
            name = ElidedLine(what, self, elide=Qt.TextElideMode.ElideRight)
            amount = QLabel(how_much, self)
            amount.setTextFormat(Qt.PlainText)
            amount.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            allow_narrow_width(name)
            for label in (name, amount):
                label.setProperty("ciliascope_text_role", "helper")
                # A row is one line tall and never gives up height to its neighbours.
                policy = label.sizePolicy()
                policy.setVerticalPolicy(QSizePolicy.Fixed)
                label.setSizePolicy(policy)
            self.runs_grid.addWidget(name, index, 0)
            self.runs_grid.addWidget(amount, index, 1)
            self._rows.append((name, amount))

    def _on_measured(self, size: object) -> None:
        self._measuring = False
        if isinstance(size, WorkspaceSize):
            self.show_size(size)

    def _on_measure_failed(self, message: str) -> None:
        self._measuring = False
        self.total_label.setText(f"Space used: not measured ({message})")
        self._show_rows(())
        self.no_runs_label.setVisible(False)

    # -- superseded copies --------------------------------------------------

    def refresh_enabled(self) -> None:
        reason = self._refusal()
        busy = self._listing
        self.remove_copies_button.setEnabled(reason is None and not busy)
        self.remove_copies_button.setToolTip(
            reason
            or (
                "Looking for old copies…"
                if busy
                else "List the old copies no run uses any longer; nothing is removed until you press Remove."
            )
        )

    def review_superseded_copies(self) -> None:
        """List the superseded copies off the UI thread, then show them for review."""

        if self._refusal() is not None or self._listing:
            self.refresh_enabled()
            return
        self._listing = True
        self.refresh_enabled()
        # Looking at a working copy takes its edit lock for a moment. The
        # dock waits behind a modal note meanwhile, so opening another image
        # here never meets a lock the listing holds.
        self._listing_note = QProgressDialog("Looking for old copies…", "", 0, 0, self)
        self._listing_note.setCancelButton(None)
        self._listing_note.setWindowTitle("Free up space")
        self._listing_note.setWindowModality(Qt.ApplicationModal)
        self._listing_note.setMinimumDuration(0)
        self._listing_note.show()
        root = self._workspace_root()
        roots = tuple(self._measurement_roots())
        run_in_background(
            lambda: plan_workspace_cleanup(root, measurement_roots=roots),
            self._on_listed,
            self._on_list_failed,
        )

    def _close_listing_note(self) -> None:
        note, self._listing_note = self._listing_note, None
        if note is not None:
            note.close()
            note.deleteLater()

    def _on_listed(self, plan: object) -> None:
        self._listing = False
        self._close_listing_note()
        self.refresh_enabled()
        if not isinstance(plan, CleanupPlan):
            return
        dialog = SupersededCopiesDialog(plan, parent=self)
        try:
            dialog.exec_()
            result = dialog.result_of_removal()
        finally:
            dialog.deleteLater()
        if result is None:
            return
        self._say(_result_sentence(result))
        self.measure()

    def _on_list_failed(self, message: str) -> None:
        self._listing = False
        self._close_listing_note()
        self.refresh_enabled()
        self._say(f"Couldn't look for old copies: {message}")

    def _say(self, message: str) -> None:
        if self._status is not None:
            self._status(message)


def _result_sentence(result: CleanupResult) -> str:
    freed = sum(item.bytes for item in result.removed)
    sentence = f"Removed {_copies(len(result.removed))}, {human_size(freed)}."
    if result.failed:
        sentence += f" {_copies(len(result.failed))} could not be removed."
    return sentence


class SupersededCopiesDialog(QDialog):
    """Shows what removing superseded copies would remove; removes it only on Remove."""

    def __init__(self, plan: CleanupPlan, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPESupersededCopiesDialog")
        self.setWindowTitle("Free up space")
        self.setModal(True)
        self._plan = plan
        self._result: CleanupResult | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(tokens.field_gap_px)
        count = len(plan.items)
        self.intro_label = QLabel(
            f"Old copies no run uses any longer: {human_size(plan.bytes)}."
            if count
            else "Nothing to remove: this workspace holds no old copies.",
            self,
        )
        # What is never offered for removal, for whoever wants to check
        # before pressing Remove.
        self.intro_label.setToolTip(
            "Never among them: the masks each image uses now, the latest "
            "measurement of each run with each profile, measurements a "
            "comparison saved in the workspace uses, and anything outside the "
            "workspace. Nothing is removed until you press Remove."
            if count
            else ""
        )
        self.intro_label.setWordWrap(True)
        layout.addWidget(self.intro_label)

        self.copy_tree = QTreeWidget(self)
        self.copy_tree.setObjectName("CiliaSCOPESupersededCopiesTree")
        self.copy_tree.setColumnCount(2)
        self.copy_tree.setHeaderLabels(["Copy", "Size"])
        self.copy_tree.setRootIsDecorated(True)
        self.copy_tree.setUniformRowHeights(True)
        for kind, words in CLEANUP_KIND_WORDS.items():
            items = [item for item in plan.items if item.kind == kind]
            if not items:
                continue
            group = QTreeWidgetItem(
                self.copy_tree,
                [f"{words} ({len(items)})", human_size(sum(item.bytes for item in items))],
            )
            group.setToolTip(0, words)
            for item in items:
                owner = item.run_name or "No run"
                text = f"{owner} · {item.subject}"
                row = QTreeWidgetItem(group, [text, human_size(item.bytes)])
                row.setToolTip(0, f"{text}\n{item.path}")
                row.setData(0, Qt.UserRole, str(item.path))
        self.copy_tree.resizeColumnToContents(1)
        self.copy_tree.header().setStretchLastSection(False)
        self.copy_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.copy_tree.setVisible(bool(count))
        layout.addWidget(self.copy_tree, 1)

        self.not_checked_label = QLabel(some_names(plan.not_checked, separator="\n"), self)
        self.not_checked_label.setProperty("ciliascope_text_role", "hint")
        self.not_checked_label.setWordWrap(True)
        self.not_checked_label.setVisible(bool(plan.not_checked))
        layout.addWidget(self.not_checked_label)

        self.outcome_label = QLabel("", self)
        self.outcome_label.setWordWrap(True)
        self.outcome_label.setVisible(False)
        layout.addWidget(self.outcome_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.remove_button = set_button_role(
            QPushButton(
                f"Remove {_copies(count)} ({human_size(plan.bytes)})" if count else "Remove",
                self,
            ),
            "destructive",
        )
        self.remove_button.setEnabled(bool(count))
        self.remove_button.setToolTip(
            "Remove the copies listed above." if count else "There is nothing to remove."
        )
        # Return and Enter never remove: only a press of Remove does.
        for button in (self.cancel_button, self.remove_button):
            button.setAutoDefault(False)
            button.setDefault(False)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.remove_button)
        layout.addLayout(buttons)

        self.cancel_button.clicked.connect(self.reject)
        self.remove_button.clicked.connect(self._remove)
        # Each row names its run and what the copy is; narrower than this the
        # names are cut short, so the dialog keeps the width they need.
        self.setMinimumWidth(520)
        self.resize(620, 460)

    def plan(self) -> CleanupPlan:
        return self._plan

    def listed_paths(self) -> tuple[Path, ...]:
        """Every path the list shows, in the order it shows them."""

        paths: list[Path] = []
        for index in range(self.copy_tree.topLevelItemCount()):
            group = self.copy_tree.topLevelItem(index)
            for child in range(group.childCount()):
                paths.append(Path(group.child(child).data(0, Qt.UserRole)))
        return tuple(paths)

    def result_of_removal(self) -> CleanupResult | None:
        """What Remove removed; ``None`` when nothing was removed."""

        return self._result

    def _relative(self, path: Path) -> str:
        try:
            return str(path.relative_to(self._plan.workspace_root))
        except ValueError:
            return str(path)

    def _remove(self) -> None:
        """Remove the listed copies off the UI thread; the dialog waits, saying so."""

        self.remove_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self._show_outcome("Removing…")
        plan = self._plan

        def work() -> CleanupResult | CleanupPlanChanged:
            try:
                return remove_superseded_copies(plan)
            except CleanupPlanChanged as changed:
                return changed

        run_in_background(work, self._on_removed, self._on_remove_failed)

    def _on_remove_failed(self, message: str) -> None:
        self._show_outcome(f"The copies could not be removed: {message}")
        self._offer_close()

    def _on_removed(self, outcome: object) -> None:
        if isinstance(outcome, CleanupPlanChanged):
            self._show_outcome(str(outcome))
            self._offer_close()
            return
        if not isinstance(outcome, CleanupResult):
            return
        self._result = outcome
        if self._result.failed:
            # The count and the first copy that stayed; the rest on hover.
            failures = [f"{self._relative(item.path)}: {reason}" for item, reason in self._result.failed]
            self._show_outcome(f"{_result_sentence(self._result)} First: {failures[0]}.")
            self.outcome_label.setToolTip(
                some_names(failures, separator="\n", shown=TOOLTIP_NAMES_SHOWN) if len(failures) > 1 else ""
            )
            self._offer_close()
            return
        self.accept()

    def _offer_close(self) -> None:
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Close")

    def _show_outcome(self, text: str) -> None:
        self.outcome_label.setText(text)
        self.outcome_label.setVisible(True)


__all__ = [
    "REMOVE_COPIES_TEXT",
    "SupersededCopiesDialog",
    "WorkspaceSpaceBlock",
]
