"""Dock tab that opens standalone comparison projects."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope.analysis.compare.project import PROJECT_FILENAME_SUFFIX
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, zero_margins
from ciliascope_napari.shared.chrome.dock_recipes import action_stack, section_stack
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.chrome.qt_utils import dock_widget_for, main_window_for
from ciliascope_napari.shared.chrome.section_group import SectionGroup
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope_napari.shared.status.footer import StatusAggregator
from ciliascope_napari.shared.status.hint_card import HintCard


class CompareTabSection(QWidget):
    """Open the Compare window, or open a saved comparison in it.

    The list holds the comparisons saved in the workspace. A comparison
    saved anywhere else, such as the one an export writes beside its figures,
    is opened by choosing its file. The workspace's runs are offered inside
    the window, beside adding a run folder by path.
    """

    def __init__(self, *, session, viewer, workspace_root: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.viewer = viewer
        self._workspace_root = Path(workspace_root)
        self._window = None
        self._project_paths: list[Path] = []
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        allow_narrow_width(self)
        outer = zero_margins(QVBoxLayout(self))

        # One way in; a new comparison is started from inside the window.
        open_group = SectionGroup("Compare", "")
        self.open_button = set_button_role(QPushButton("Open Compare", open_group), "primary")
        open_group.layout().addLayout(action_stack((self.open_button,)))

        self.projects_group = SectionGroup("Saved comparisons", "")
        self.project_list = QListWidget(self.projects_group)
        # Shown in place of the list while it would be an empty box. It says
        # how a comparison comes to be listed and what the saved file holds:
        # the setup, with the results computed again when it is opened.
        self.no_projects_hint = HintCard(
            "No comparison is saved in this workspace. Saving or exporting one in "
            "Compare keeps its runs, groups and settings here; opening it analyzes "
            "it again.",
            parent=self.projects_group,
        )
        self.open_selected_button = set_button_role(
            QPushButton("Open selected", self.projects_group), "secondary"
        )
        self.open_file_button = set_button_role(
            QPushButton("Open comparison file…", self.projects_group), "secondary"
        )
        self.open_file_button.setToolTip(
            "Open a comparison saved outside the workspace, such as the "
            f"project{PROJECT_FILENAME_SUFFIX} an export writes beside its figures."
        )
        self.projects_group.layout().addWidget(self.no_projects_hint)
        self.projects_group.layout().addWidget(self.project_list)
        self.projects_group.layout().addLayout(
            action_stack((self.open_selected_button, self.open_file_button))
        )

        outer.addWidget(section_stack((open_group, self.projects_group)), 1)
        self.status_label = QLabel(self)
        self.status_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        set_status_tier(self.status_label, "idle")
        outer.addWidget(self.status_label)
        self.status_footer = StatusAggregator(self.status_label, idle_text="", parent=self)

        self.open_button.clicked.connect(lambda _checked: self.open_window())
        self.open_selected_button.clicked.connect(self._open_selected)
        self.open_file_button.clicked.connect(lambda _checked: self._choose_project_file())
        self.project_list.itemDoubleClicked.connect(lambda _item: self._open_selected())

    def refresh(self) -> None:
        project_dir = self._workspace_root / "compare-projects"
        self._project_paths = sorted(project_dir.glob(f"*{PROJECT_FILENAME_SUFFIX}"))
        self.project_list.clear()
        for path in self._project_paths:
            name = path.name.removesuffix(PROJECT_FILENAME_SUFFIX)
            saved = _saved_on(path)
            item = QListWidgetItem(name if saved is None else f"{name} · {saved}")
            # The comparison's name alone, without the day it was saved.
            item.setData(Qt.UserRole, name)
            self.project_list.addItem(item)
        has_projects = bool(self._project_paths)
        self.project_list.setVisible(has_projects)
        self.no_projects_hint.setVisible(not has_projects)
        if has_projects:
            self.project_list.setCurrentRow(0)
        self.open_selected_button.setEnabled(has_projects)
        self.open_selected_button.setToolTip(
            "Open the selected comparison."
            if has_projects
            else active_voice_hint("open a saved comparison", "Save a comparison first")
        )
        if self._window is not None:
            # A run measured since the window last read the workspace is
            # offered in its picker.
            self._window.refresh_run_picker()

    def set_workspace_root(self, workspace_root: str | Path) -> None:
        """List the comparisons of ``workspace_root`` from now on.

        Called when the workspace folder is changed in Settings. A Compare
        window that is open keeps the comparison it shows and saves new ones
        to the new workspace and offers its runs.
        """

        self._workspace_root = Path(workspace_root)
        if self._window is not None:
            self._window.set_workspace_root(self._workspace_root)
        self.refresh()

    def open_window(self, project_path: Path | None = None):
        from ciliascope_napari.surfaces.compare.window import CompareWindow

        if self._window is None:
            dock = dock_widget_for(self)
            parent = main_window_for(dock) if dock is not None else None
            self._window = CompareWindow(
                workspace_root=self._workspace_root, viewer=self.viewer, parent=parent
            )
            self._window.project_saved.connect(lambda _path: self.refresh())
        if project_path is not None:
            self._window.open_project(project_path)
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()
        return self._window

    def _open_selected(self) -> None:
        index = self.project_list.currentRow()
        if index >= 0:
            self.open_window(self._project_paths[index])

    def _choose_project_file(self) -> None:
        """Open a saved comparison the person picks, wherever it was saved."""

        saved_here = self._workspace_root / "compare-projects"
        path, _selected = QFileDialog.getOpenFileName(
            self,
            "Open comparison",
            str(saved_here if saved_here.is_dir() else self._workspace_root),
            f"CiliaSCOPE comparison (*{PROJECT_FILENAME_SUFFIX})",
        )
        if path:
            self.open_window(Path(path))


def _saved_on(path: Path) -> str | None:
    """The day the comparison file was last written, as "3 Sep 2026"; None if unreadable."""

    try:
        when = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None
    return f"{when.day} {when.strftime('%b %Y')}"


__all__ = ["CompareTabSection"]
