"""The two ways the Load images tab opens images: a new run, or a run held before.

A run is one image folder with the masks and measurements made from it,
named by the person. **New run** asks for the folder first, in the system's
folder picker, then for the name, offering the folder's own; a name is
required. A folder that already has a run is said to have it, with the offer
to open that run, so its edits never go on under a second name.
**Load prior run** lists the workspace's runs with their image count and
last activity, and marks a run whose images are no longer in the folder they
were opened from; such a run cannot be opened until they are back. It also
deletes a run, after saying what goes and that the images stay, into the
workspace's trash, lists the runs deleted there, and restores them or empties
the trash (:mod:`ciliascope.cohort.run_trash`).

Which runs exist and whether a folder has one are the core's answers
(:mod:`ciliascope.cohort.workspace_runs`); these dialogs only ask and show.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.cohort.run_trash import (
    TRASH_RETENTION,
    RunRemoval,
    TrashedRun,
    delete_run,
    describe_run_removal,
    empty_trash,
    restore_run,
    trashed_runs,
)
from ciliascope.cohort.workspace_runs import (
    WorkspaceRun,
    require_run_name,
    run_for_folder,
)
from ciliascope.errors import InputRefusal
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.inline_banner import InlineBanner

RUN_NAME_REQUIRED_HINT = "Type a name for the run."
FOLDER_REQUIRED_HINT = "Choose the folder of images to start the run."


@dataclass(frozen=True)
class NewRunAnswer:
    """Start a new run on ``folder`` under ``name``.

    ``convention`` is the naming convention that pairs the folder's files
    with channels: a convention's name, or ``None`` to detect it from the
    file names.
    """

    folder: Path
    name: str
    convention: str | None = None


@dataclass(frozen=True)
class OpenRunAnswer:
    """Open the run the workspace already holds."""

    run: WorkspaceRun


def run_summary(run: WorkspaceRun) -> str:
    """``12 images · last active 21 Oct 2026``, leaving out what is not known."""

    parts: list[str] = []
    if run.image_count is not None:
        noun = "image" if run.image_count == 1 else "images"
        parts.append(f"{run.image_count} {noun}")
    if run.last_activity is not None:
        parts.append(f"last active {_day(run.last_activity)}")
    return " · ".join(parts)


def run_cannot_open_reason(run: WorkspaceRun) -> str | None:
    """Why ``run`` cannot be opened from the list, or ``None`` when it can."""

    if run.source_folder is None:
        return "This run's image folder was not recorded, so it cannot be opened here."
    if run.source_missing:
        return (
            f"The images are no longer at {run.source_folder}. Move them back there, "
            "or attach the drive they are on, to open this run."
        )
    return None


def _day(when: datetime) -> str:
    local = when.astimezone()
    return f"{local.day} {local.strftime('%b %Y')}"


def _wrapped_path(path: Path) -> str:
    # A path has no spaces to wrap at; fourteen of the widest letters fit
    # the narrowest dialog width, as the workspace choice wraps its folder.
    return breakable(str(path), longest_run=14)


class NewRunDialog(QDialog):
    """Asks for the image folder and the run's name; refuses a second run on a folder.

    The name starts as the folder's own, selected so typing replaces it. A
    folder that already has a run shows only that run and the button that
    opens it. The naming convention is not asked here: the folder opens
    under ``convention``, and the Channels block changes it afterwards.
    """

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        convention: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """``convention`` names the naming convention the folder opens under, ``None``
        to detect it from the file names."""

        super().__init__(parent)
        self.setObjectName("CiliaSCOPENewRunDialog")
        self.setWindowTitle("New run")
        self.setModal(True)
        self._workspace_root = Path(workspace_root)
        self._folder: Path | None = None
        self._existing: WorkspaceRun | None = None
        self._answer: NewRunAnswer | OpenRunAnswer | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(tokens.field_gap_px)

        self.folder_heading = QLabel("Image folder", self)
        layout.addWidget(self.folder_heading)
        folder_row = QHBoxLayout()
        folder_row.setSpacing(tokens.field_gap_px)
        self.folder_label = QLabel("No folder chosen.", self)
        self.folder_label.setWordWrap(True)
        allow_narrow_width(self.folder_label)
        folder_row.addWidget(self.folder_label, 1)
        self.choose_folder_button = set_button_role(
            QPushButton("Choose folder…", self), "secondary"
        )
        self.choose_folder_button.setToolTip("Pick the folder that holds the run's images.")
        folder_row.addWidget(self.choose_folder_button, 0, Qt.AlignTop)
        layout.addLayout(folder_row)

        self.existing_banner = InlineBanner("", parent=self, tier="neutral")
        self.open_existing_button = set_button_role(QPushButton("", self), "primary")
        self.existing_banner.add_widget(self.open_existing_button)
        self.existing_banner.setVisible(False)
        layout.addWidget(self.existing_banner)
        layout.addSpacing(tokens.related_group_gap_px)

        self.name_heading = QLabel("Run name", self)
        layout.addWidget(self.name_heading)
        self.name_edit = QLineEdit(self)
        self.name_edit.setObjectName("CiliaSCOPENewRunNameEdit")
        self.name_edit.setPlaceholderText("For example: Control plate 3")
        self.name_edit.setToolTip("Measurement folders are named after the run.")
        self.name_heading.setBuddy(self.name_edit)
        layout.addWidget(self.name_edit)
        # The name the folder offered, while the person has not changed it;
        # choosing another folder offers that folder's name in its place.
        self._offered_name: str | None = None
        self._convention = convention

        layout.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.start_button = set_button_role(QPushButton("Start run", self), "primary")
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.start_button)
        layout.addLayout(buttons)

        self.choose_folder_button.clicked.connect(self._choose_folder)
        self.name_edit.textChanged.connect(lambda _text: self._refresh())
        self.open_existing_button.clicked.connect(self._open_existing)
        self.start_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self.reject)
        self.resize(460, self.sizeHint().height())
        self._refresh()

    def answer(self) -> NewRunAnswer | OpenRunAnswer | None:
        """What the person chose, once the dialog was accepted; ``None`` otherwise."""

        return self._answer

    def set_folder(self, folder: str | Path) -> None:
        """Take ``folder`` as the run's image folder and say whether it already has a run."""

        self._folder = Path(folder)
        self.folder_label.setText(_wrapped_path(self._folder))
        self.folder_label.setToolTip(str(self._folder))
        self._existing = run_for_folder(self._workspace_root, self._folder)
        if self._existing is not None:
            detail = (
                ""
                if self._existing.image_count is None
                else f" ({_plural(self._existing.image_count, 'image')})"
            )
            self.existing_banner.setText(f"Already a run: “{self._existing.name}”{detail}.")
            self.open_existing_button.setText(f"Open “{self._existing.name}”")
            self.open_existing_button.setToolTip(
                f"Open the run “{self._existing.name}” this folder already has."
            )
        self.existing_banner.setVisible(self._existing is not None)
        # A folder with a run is opened as that run; naming it or starting
        # another is not offered.
        for widget in (self.name_heading, self.name_edit, self.start_button):
            widget.setVisible(self._existing is None)
        if self._existing is None and self.name_edit.text().strip() in ("", self._offered_name):
            self._offered_name = self._folder.name
            self.name_edit.setText(self._offered_name)
            self.name_edit.selectAll()
            self.name_edit.setFocus()
        self._refresh()
        self.fit_height()

    def fit_height(self) -> None:
        """Grow to show every line at the dialog's width, as wrapped text needs."""

        layout = self.layout()
        needed = (
            layout.heightForWidth(self.width())
            if layout.hasHeightForWidth()
            else layout.sizeHint().height()
        )
        if needed > self.height():
            self.resize(self.width(), needed)

    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose the run's image folder", "")
        if chosen:
            self.set_folder(chosen)

    def _blocking_reason(self) -> str | None:
        if self._folder is None:
            return FOLDER_REQUIRED_HINT
        if self._existing is not None:
            return f"Open “{self._existing.name}” instead."
        if not self.name_edit.text().strip():
            return RUN_NAME_REQUIRED_HINT
        return None

    def _refresh(self) -> None:
        # What still keeps the run from starting is the tooltip of the
        # disabled Start run.
        reason = self._blocking_reason()
        self.start_button.setEnabled(reason is None)
        self.start_button.setToolTip(
            "Open the folder as a new run under this name." if reason is None else reason
        )

    def _start(self) -> None:
        if self._blocking_reason() is not None or self._folder is None:
            return
        try:
            name = require_run_name(self.name_edit.text())
        except InputRefusal:
            self._refresh()
            return
        self._answer = NewRunAnswer(folder=self._folder, name=name, convention=self._convention)
        self.accept()

    def _open_existing(self) -> None:
        if self._existing is None:
            return
        self._answer = OpenRunAnswer(run=self._existing)
        self.accept()


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _names(paths: Sequence[Path]) -> str:
    """The folders' names, the first few of them and how many more."""

    return some_names((path.name for path in paths), shown=TOOLTIP_NAMES_SHOWN)


def removal_question(removal: RunRemoval) -> str:
    """The question put before a run is deleted: what goes, in counts, and that it comes back."""

    run = removal.run
    counts = _plural(removal.image_count, "image")
    if removal.measurement_folders:
        counts += f", {_plural(len(removal.measurement_folders), 'measurement folder')}"
    return (
        f"Move “{run.name}” ({counts}) to Recently deleted? "
        "Its images are not touched. "
        f"It can be restored for {TRASH_RETENTION.days} days."
    )


def removal_text(removal: RunRemoval) -> str:
    """What deleting a run moves to Recently deleted and what it leaves, in full.

    The details behind :func:`removal_question`, shown on request.
    """

    run = removal.run
    images = _plural(removal.image_count, "image")
    masks = removal.images_with_masks
    tables = removal.images_with_measurement_tables
    folders = removal.measurement_folders
    copies = len(removal.working_copies)
    lines = [
        f"Deleting “{run.name}” ({images}) moves to Recently deleted:",
        f"• the masks of {masks} of its {images}" if masks else "• no masks: no image has any yet",
        f"• the measurement tables of {_plural(tables, 'image')}"
        if tables
        else "• no measurement tables: no image is measured yet",
        f"• {_plural(len(folders), 'measurement folder')} in the workspace: {_names(folders)}"
        if folders
        else "• no measurement folders in the workspace",
        f"• the working copies of edits to {_plural(copies, 'image')}"
        if copies
        else "• no working copies of edits",
        "• the run's records and per-image settings",
    ]
    if removal.measurement_folders_kept:
        lines += [
            "",
            "These measurement folders are outside the workspace and stay where they are:",
        ]
        lines.append(
            some_names(
                (f"  {path}" for path in removal.measurement_folders_kept),
                separator="\n",
                shown=TOOLTIP_NAMES_SHOWN,
            )
        )
    if removal.comparisons:
        lines += [
            "",
            "These saved comparisons will no longer show this run until it is restored: "
            + some_names(removal.comparisons, shown=TOOLTIP_NAMES_SHOWN),
        ]
    if removal.comparisons_unread:
        lines += ["", removal.comparisons_unread]
    lines += [
        "",
        f"The images in {run.source_folder} are not touched."
        if run.source_folder is not None
        else "The images themselves are not touched.",
        "",
        f"The run is kept under Recently deleted for {TRASH_RETENTION.days} days and "
        "can be restored until then; after that it is removed for good.",
    ]
    return "\n".join(lines)


def confirmation_box(
    parent: QWidget | None, title: str, text: str, details: str, action: str
) -> QMessageBox:
    """A question whose answer is the named ``action`` or Cancel, the default.

    ``details`` (the full list of what the action touches) sits behind the
    box's details button; the question itself says it in counts.
    """

    box = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.NoButton, parent)
    box.addButton(action, QMessageBox.DestructiveRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    if details:
        box.setDetailedText(details)
    return box


def _ask(parent: QWidget | None) -> Callable[[str, str, str, str], bool]:
    def ask(title: str, text: str, details: str, action: str) -> bool:
        box = confirmation_box(parent, title, text, details, action)
        try:
            box.exec_()
            return box.buttonRole(box.clickedButton()) == QMessageBox.DestructiveRole
        finally:
            box.deleteLater()

    return ask


def _by_activity(run: WorkspaceRun) -> tuple:
    # The order the workspace lists its runs in: most recently active first.
    return (
        run.last_activity is None,
        -(run.last_activity.timestamp() if run.last_activity else 0.0),
        run.name.casefold(),
    )


class LoadPriorRunDialog(QDialog):
    """Lists the workspace's runs; opens the one picked when its images are where they were.

    ``runs`` are the workspace's runs as :func:`workspace_runs` lists them,
    read before the dialog opens (they look at every run's image folder,
    which on a detached network drive can take a while).

    With ``workspace_root`` the dialog also deletes a run into the
    workspace's trash and lists, restores and empties what is there.
    ``open_run_dir`` is the slot of the run open in the dock, which is not
    deleted. ``measurement_roots`` are the folders measurements are written
    under besides the workspace's own. ``confirm`` puts a question (title, text, details,
    action) to the person and returns whether they took the named action; Cancel is
    the default.
    """

    def __init__(
        self,
        *,
        runs: Sequence[WorkspaceRun],
        workspace_root: str | Path | None = None,
        open_run_dir: str | Path | None = None,
        measurement_roots: Sequence[str | Path] = (),
        confirm: Callable[[str, str, str, str], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPELoadPriorRunDialog")
        self.setWindowTitle("Load prior run")
        self.setModal(True)
        self._runs = tuple(runs)
        self._answer: OpenRunAnswer | None = None
        self._workspace_root = None if workspace_root is None else Path(workspace_root)
        self._open_run_dir = None if open_run_dir is None else Path(open_run_dir)
        self._measurement_roots = tuple(Path(path) for path in measurement_roots)
        self._confirm = confirm or _ask(self)
        deleting = self._workspace_root is not None

        layout = QVBoxLayout(self)
        layout.setSpacing(tokens.field_gap_px)

        self.run_list = QListWidget(self)
        self.run_list.setObjectName("CiliaSCOPEPriorRunList")
        self.run_list.setWordWrap(True)
        self.run_list.setAlternatingRowColors(False)
        self.run_list.setSpacing(2)
        layout.addWidget(self.run_list, 2)

        self.empty_label = QLabel(
            "This workspace holds no runs yet. Start one with New run.", self
        )
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        # Delete acts on the run picked in the list, so it sits right under it.
        run_actions = QHBoxLayout()
        self.delete_button = set_button_role(QPushButton("Delete run…", self), "destructive")
        self.delete_button.setVisible(deleting)
        run_actions.addWidget(self.delete_button)
        run_actions.addStretch(1)
        layout.addLayout(run_actions)

        self.outcome_label = QLabel("", self)
        self.outcome_label.setWordWrap(True)
        self.outcome_label.setVisible(False)
        layout.addWidget(self.outcome_label)

        # Recently deleted: the workspace's trash, under the run list.
        self.trash_heading = QLabel("Recently deleted", self)
        self.trash_heading.setObjectName("CiliaSCOPERecentlyDeletedHeading")
        heading_font = self.trash_heading.font()
        heading_font.setBold(True)
        self.trash_heading.setFont(heading_font)
        # Each row names the day its run is removed for good; when that
        # happens is the heading's tooltip.
        self.trash_heading.setToolTip(
            f"Deleted runs are kept here for {TRASH_RETENTION.days} days, then removed "
            "for good when the workspace is opened."
        )
        self.trash_list = QListWidget(self)
        self.trash_list.setObjectName("CiliaSCOPERecentlyDeletedList")
        self.trash_list.setWordWrap(True)
        self.trash_list.setSpacing(2)
        self.trash_empty_label = QLabel("No deleted runs.", self)
        self.trash_empty_label.setProperty("ciliascope_text_role", "hint")
        trash_buttons = QHBoxLayout()
        self.restore_button = set_button_role(QPushButton("Restore", self), "secondary")
        self.empty_trash_button = set_button_role(
            QPushButton("Empty trash now…", self), "destructive"
        )
        trash_buttons.addWidget(self.restore_button)
        trash_buttons.addWidget(self.empty_trash_button)
        trash_buttons.addStretch(1)
        layout.addSpacing(tokens.related_group_gap_px)
        layout.addWidget(self.trash_heading)
        layout.addWidget(self.trash_list, 1)
        layout.addWidget(self.trash_empty_label)
        layout.addLayout(trash_buttons)
        for widget in (
            self.trash_heading,
            self.trash_list,
            self.trash_empty_label,
            self.empty_trash_button,
            self.restore_button,
        ):
            widget.setVisible(deleting)

        # The dialog's own answer, at its foot.
        layout.addSpacing(tokens.related_group_gap_px)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.open_button = set_button_role(QPushButton("Open run", self), "primary")
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.open_button)
        layout.addLayout(buttons)
        # Return and Enter open a run; they never delete, restore or empty.
        for button in (self.delete_button, self.empty_trash_button, self.restore_button):
            button.setAutoDefault(False)
            button.setDefault(False)

        self.run_list.currentItemChanged.connect(lambda *_args: self._refresh())
        self.run_list.itemDoubleClicked.connect(lambda _item: self._open())
        self.trash_list.currentItemChanged.connect(lambda *_args: self._refresh_trash())
        self.open_button.clicked.connect(self._open)
        self.cancel_button.clicked.connect(self.reject)
        self.delete_button.clicked.connect(self._delete)
        self.restore_button.clicked.connect(self._restore)
        self.empty_trash_button.clicked.connect(self._empty_trash)
        self.resize(480, 600 if deleting else 420)
        self._fill_runs()
        self._fill_trash()

    def runs(self) -> tuple[WorkspaceRun, ...]:
        return self._runs

    def trashed(self) -> tuple[TrashedRun, ...]:
        """The deleted runs the dialog lists, the most recently deleted first."""

        return tuple(
            self.trash_list.item(row).data(Qt.UserRole) for row in range(self.trash_list.count())
        )

    def answer(self) -> OpenRunAnswer | None:
        return self._answer

    def select_run(self, run: WorkspaceRun) -> None:
        for row in range(self.run_list.count()):
            if self.run_list.item(row).data(Qt.UserRole) == run:
                self.run_list.setCurrentRow(row)
                return

    @staticmethod
    def _row_text(run: WorkspaceRun) -> str:
        lines = [run.name]
        summary = run_summary(run)
        if summary:
            lines.append(summary)
        if run.source_folder is None:
            lines.append("⚠ Image folder not recorded")
        elif run.source_missing:
            # Where they were is the row's tooltip.
            lines.append("⚠ Images not found")
        return "\n".join(lines)

    @staticmethod
    def _trash_row_text(trashed: TrashedRun) -> str:
        return (
            f"{trashed.run_name}\n"
            f"Deleted {_day(trashed.deleted_at)} · removed for good after "
            f"{_day(trashed.removed_for_good_after)}"
        )

    def _fill_runs(self, select: WorkspaceRun | None = None) -> None:
        self.run_list.clear()
        for run in self._runs:
            item = QListWidgetItem(self._row_text(run), self.run_list)
            item.setData(Qt.UserRole, run)
            reason = run_cannot_open_reason(run)
            item.setToolTip(reason or str(run.source_folder))
        self.empty_label.setVisible(not self._runs)
        self.run_list.setVisible(bool(self._runs))
        if select is not None:
            self.select_run(select)
        elif self._runs:
            self.run_list.setCurrentRow(0)
        self._refresh()

    def _fill_trash(self) -> None:
        self.trash_list.clear()
        if self._workspace_root is not None:
            for trashed in trashed_runs(self._workspace_root):
                item = QListWidgetItem(self._trash_row_text(trashed), self.trash_list)
                item.setData(Qt.UserRole, trashed)
                item.setToolTip(
                    f"Images: {trashed.source_folder}"
                    if trashed.source_folder is not None
                    else "Image folder not recorded"
                )
            listed = self.trash_list.count() > 0
            self.trash_list.setVisible(listed)
            self.trash_empty_label.setVisible(not listed)
            if listed:
                self.trash_list.setCurrentRow(0)
        self._refresh_trash()

    def _selected(self) -> WorkspaceRun | None:
        item = self.run_list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    def _selected_trashed(self) -> TrashedRun | None:
        item = self.trash_list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    def _is_open(self, run: WorkspaceRun) -> bool:
        if self._open_run_dir is None:
            return False
        try:
            return self._open_run_dir.resolve() == run.store_dir.resolve()
        except OSError:
            return self._open_run_dir == run.store_dir

    def _delete_blocked_reason(self, run: WorkspaceRun | None) -> str | None:
        if run is None:
            return "Pick a run to delete it."
        if self._is_open(run):
            return f"“{run.name}” is open now. Open another run or image to delete this one."
        return None

    def _refresh(self) -> None:
        # Why the picked run cannot be opened is the tooltip of the
        # disabled Open run and of the run's row, whose text marks it.
        run = self._selected()
        if run is None:
            reason = (
                "Start a run with New run to open it here later."
                if not self._runs
                else "Pick a run to open it."
            )
        else:
            reason = run_cannot_open_reason(run)
        self.open_button.setEnabled(run is not None and reason is None)
        self.open_button.setToolTip(
            f"Open the run “{run.name}”." if run is not None and reason is None else reason or ""
        )
        blocked = self._delete_blocked_reason(run)
        self.delete_button.setEnabled(blocked is None)
        self.delete_button.setToolTip(
            blocked
            or f"Move “{run.name}” to Recently deleted, after saying what goes; "
            "its images stay where they are."
        )

    def _refresh_trash(self) -> None:
        chosen = self._selected_trashed()
        self.restore_button.setEnabled(chosen is not None)
        self.restore_button.setToolTip(
            f"Put “{chosen.run_name}” back on the run list."
            if chosen is not None
            else "Pick a deleted run to restore it."
        )
        listed = self.trash_list.count()
        self.empty_trash_button.setEnabled(listed > 0)
        self.empty_trash_button.setToolTip(
            f"Remove the {_plural(listed, 'deleted run')} above for good."
            if listed
            else "There are no deleted runs to remove."
        )

    def _say(self, text: str) -> None:
        self.outcome_label.setText(text)
        self.outcome_label.setToolTip("")
        self.outcome_label.setVisible(bool(text))

    def _open(self) -> None:
        run = self._selected()
        if run is None or run_cannot_open_reason(run) is not None:
            return
        self._answer = OpenRunAnswer(run=run)
        self.accept()

    def _delete(self) -> None:
        run = self._selected()
        if (
            self._workspace_root is None
            or run is None
            or self._delete_blocked_reason(run) is not None
        ):
            return
        removal = describe_run_removal(
            self._workspace_root, run, measurement_roots=self._measurement_roots
        )
        if not self._confirm(
            f"Delete the run “{run.name}”?",
            removal_question(removal),
            removal_text(removal),
            "Delete run",
        ):
            return
        try:
            delete_run(
                self._workspace_root,
                run,
                open_run_dir=self._open_run_dir,
                measurement_roots=self._measurement_roots,
            )
        except (InputRefusal, OSError) as error:
            self._say(refusal_or_failure(f"Deleting “{run.name}”", error))
            return
        self._runs = tuple(r for r in self._runs if r != run)
        self._fill_runs()
        self._fill_trash()
        self._say(f"“{run.name}” was moved to Recently deleted.")

    def _restore(self) -> None:
        chosen = self._selected_trashed()
        if self._workspace_root is None or chosen is None:
            return
        try:
            restored = restore_run(self._workspace_root, chosen)
        except (InputRefusal, OSError) as error:
            self._say(refusal_or_failure(f"Restoring “{chosen.run_name}”", error))
            return
        self._runs = tuple(sorted((*self._runs, restored), key=_by_activity))
        self._fill_runs(select=restored)
        self._fill_trash()
        self._say(f"“{restored.name}” is back on the run list.")

    def _empty_trash(self) -> None:
        listed = self.trashed()
        if self._workspace_root is None or not listed:
            return
        names = some_names(
            (f"{t.run_name} (deleted {_day(t.deleted_at)})" for t in listed),
            separator="\n",
            shown=TOOLTIP_NAMES_SHOWN,
        )
        if not self._confirm(
            "Empty the trash?",
            f"Remove {_plural(len(listed), 'deleted run')} for good, with their masks, "
            "measurement tables and records? This cannot be undone. "
            "The images are not touched.",
            names,
            "Empty trash",
        ):
            return
        result = empty_trash(self._workspace_root, listed)
        self._fill_trash()
        if result.failed:
            failed = [trashed for trashed, _reason in result.failed]
            self._say(
                f"{_plural(len(failed), 'deleted run')} could not be removed: "
                f"{some_names(t.run_name for t in failed)}."
            )
            # The reason each one gave, on hover.
            self.outcome_label.setToolTip(
                some_names(
                    (f"{t.run_name}: {reason}" for t, reason in result.failed),
                    separator="\n",
                    shown=TOOLTIP_NAMES_SHOWN,
                )
            )
        else:
            self._say(f"{_plural(len(result.removed), 'deleted run')} removed for good.")


def ask_for_new_run(
    parent: QWidget | None,
    *,
    workspace_root: str | Path,
    convention: str | None = None,
) -> NewRunAnswer | OpenRunAnswer | None:
    """Ask for the image folder, then show the New run dialog for it.

    Returns the person's answer, or ``None`` when the folder picker or the
    dialog is cancelled.
    """

    chosen = QFileDialog.getExistingDirectory(parent, "Choose the run's image folder", "")
    if not chosen:
        return None
    dialog = NewRunDialog(
        workspace_root=workspace_root,
        convention=convention,
        parent=parent,
    )
    dialog.set_folder(chosen)
    try:
        if dialog.exec_() != QDialog.Accepted:
            return None
        return dialog.answer()
    finally:
        dialog.deleteLater()


def ask_for_prior_run(
    parent: QWidget | None,
    *,
    runs: Sequence[WorkspaceRun],
    workspace_root: str | Path | None = None,
    open_run_dir: str | Path | None = None,
    measurement_roots: Sequence[str | Path] = (),
) -> OpenRunAnswer | None:
    """Show the Load prior run dialog over ``runs`` and return the run picked, or ``None``.

    With ``workspace_root`` runs can be deleted and restored there too; the
    run whose slot is ``open_run_dir`` is not deleted.
    """

    dialog = LoadPriorRunDialog(
        runs=runs,
        workspace_root=workspace_root,
        open_run_dir=open_run_dir,
        measurement_roots=measurement_roots,
        parent=parent,
    )
    try:
        if dialog.exec_() != QDialog.Accepted:
            return None
        return dialog.answer()
    finally:
        dialog.deleteLater()


__all__ = [
    "FOLDER_REQUIRED_HINT",
    "LoadPriorRunDialog",
    "NewRunAnswer",
    "NewRunDialog",
    "OpenRunAnswer",
    "RUN_NAME_REQUIRED_HINT",
    "ask_for_new_run",
    "ask_for_prior_run",
    "confirmation_box",
    "removal_question",
    "removal_text",
    "run_cannot_open_reason",
    "run_summary",
]
