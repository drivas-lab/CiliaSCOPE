"""Carries out New run and Load prior run for the dock.

The Load images tab asks for one or the other; this asks the workspace's
questions (which folder and name, which run), loads the folder through the
tab, and holds a new run's name until the folder's record is made, when the
dock takes it (:meth:`RunRouting.take_new_run_name`). A run is opened only
from where its images are; the list refuses one whose images moved. The list
also deletes and restores runs, never the one open in the dock.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QObject
from qtpy.QtWidgets import QWidget

from ciliascope.cohort.workspace_runs import WorkspaceRun, workspace_runs
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.surfaces.load import run_dialogs
from ciliascope_napari.surfaces.load.run_dialogs import NewRunAnswer, OpenRunAnswer


def _folder_key(folder: Path) -> str:
    try:
        return str(folder.resolve())
    except OSError:
        return str(folder)


class RunRouting(QObject):
    """Answers the Load images tab's New run and Load prior run requests."""

    def __init__(
        self,
        *,
        loader,
        dialog_parent: QWidget,
        workspace_root: Callable[[], Path],
        open_refusal: Callable[[], str | None],
        say: Callable[[str], None],
        open_run_dir: Callable[[], Path | None] = lambda: None,
        measurement_roots: Callable[[], tuple[Path, ...]] = lambda: (),
        parent: QObject | None = None,
    ) -> None:
        """``open_run_dir`` gives the working slot of the run open in the dock, if any;
        ``measurement_roots`` the folders measurements are written under besides the
        workspace's own, whose folders of a deleted run go or stay with it."""

        super().__init__(parent)
        self._loader = loader
        self._dialog_parent = dialog_parent
        self._workspace_root = workspace_root
        self._open_refusal = open_refusal
        self._say = say
        self._open_run_dir = open_run_dir
        self._measurement_roots = measurement_roots
        self._pending: tuple[str, str] | None = None
        self._reading_runs = False
        loader.new_run_requested.connect(self.ask_for_new_run)
        loader.load_prior_run_requested.connect(self.ask_for_prior_run)

    def ask_for_new_run(self) -> None:
        if self._refused():
            return
        answer = run_dialogs.ask_for_new_run(
            self._dialog_parent,
            workspace_root=self._workspace_root(),
            convention=self._loader.current_naming_convention(),
        )
        if isinstance(answer, NewRunAnswer):
            self._pending = (_folder_key(answer.folder), answer.name)
            self._loader.choose_naming_convention(answer.convention)
            self._loader.load_folder(answer.folder)
        elif isinstance(answer, OpenRunAnswer):
            self.open_run(answer.run)

    def ask_for_prior_run(self) -> None:
        """Read the workspace's runs off the UI thread, then ask which to open."""

        if self._refused() or self._reading_runs:
            return
        self._reading_runs = True
        root = self._workspace_root()
        run_in_background(
            lambda: workspace_runs(root), self._show_prior_runs, self._runs_unread
        )

    def _show_prior_runs(self, runs: object) -> None:
        self._reading_runs = False
        answer = run_dialogs.ask_for_prior_run(
            self._dialog_parent,
            runs=tuple(runs),
            workspace_root=self._workspace_root(),
            open_run_dir=self._open_run_dir(),
            measurement_roots=self._measurement_roots(),
        )
        if answer is not None:
            self.open_run(answer.run)

    def _runs_unread(self, message: str) -> None:
        self._reading_runs = False
        self._say(f"The workspace's runs could not be read: {message}")

    def open_run(self, run: WorkspaceRun) -> None:
        """Open ``run`` from the folder its images were opened from."""

        reason = run_dialogs.run_cannot_open_reason(run)
        if reason is not None or run.source_folder is None:
            self._say(reason or "This run cannot be opened here.")
            return
        self._pending = None
        self._loader.load_folder(run.source_folder)

    def take_new_run_name(self, folder: Path) -> str | None:
        """The name New run gave ``folder``, once; ``None`` for a folder opened otherwise.

        Called when the dock makes the record of a newly loaded folder. The
        name is given up whichever folder that is, so a New run whose load
        was cancelled does not name a folder opened later.
        """

        pending, self._pending = self._pending, None
        if pending is None or pending[0] != _folder_key(Path(folder)):
            return None
        return pending[1]

    def _refused(self) -> bool:
        reason = self._open_refusal()
        if reason is None:
            return False
        self._say(reason)
        return True


__all__ = ["RunRouting"]
