"""Sample-context routing for the per-sample dock shell."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ciliascope_napari.shell.registry import (
    activation_aliases,
    sub_section_for_alias,
    tabs_with_undo,
)


class SampleContextRoutingController:
    """Route activation aliases, sample picks, and footer undo visibility."""

    def __init__(
        self,
        *,
        workflow_tabs: Any,
        workflow_tab_indices: dict[str, int],
        sample_context_strip: Any,
        sample_loader_section: Any,
        session: Any,
        export_controller_getter: Callable[[], Any],
        state: Any,
        footer_controls_getter: Callable[[], Any],
        activate_tab_aliases: dict[str, str] | None = None,
        tabs_with_undo_ids: frozenset[str] | None = None,
        open_sub_section: Callable[[str], None] | None = None,
    ) -> None:
        self._open_sub_section = open_sub_section
        self._workflow_tabs = workflow_tabs
        self._workflow_tab_indices = workflow_tab_indices
        self._sample_context_strip = sample_context_strip
        self._sample_loader_section = sample_loader_section
        self._session = session
        self._export_controller_getter = export_controller_getter
        self._state = state
        self._footer_controls_getter = footer_controls_getter
        self._activate_tab_aliases = (
            activation_aliases()
            if activate_tab_aliases is None
            else activate_tab_aliases
        )
        self._tabs_with_undo = (
            tabs_with_undo() if tabs_with_undo_ids is None else tabs_with_undo_ids
        )

    def activate_tab(self, name: str) -> None:
        target = self._activate_tab_aliases.get(name, name)
        index = self._workflow_tab_indices.get(target)
        if index is not None:
            self._workflow_tabs.setCurrentIndex(index)
        sub_section = sub_section_for_alias(name)
        if sub_section is not None and self._open_sub_section is not None:
            self._open_sub_section(sub_section)

    def on_sample_chosen(self, sample_id: str) -> None:
        if not sample_id:
            return
        fov_index = self.fov_index_for_header_sample(sample_id)
        if fov_index is not None:
            if fov_index != self._sample_loader_section._current_fov_index():
                self._sample_loader_section.fov_switch_requested.emit(fov_index)
            return
        package_dir = self.switcher_package_dir(sample_id)
        if package_dir is None:
            return
        self._sample_loader_section.load_package(package_dir)

    def switcher_package_dir(self, sample_id: str) -> Path | None:
        """Resolve the on-disk package directory for a switcher pick.

        A finalized package lives at ``<packages>/<slide_id>/<sample_id>/``.
        The slide the annotator is working in composes the path directly;
        otherwise the slide id comes from the workspace finalization ledger.
        Packages the ledger has no slide for resolve to the flat layout
        ``<packages>/<sample_id>/`` that workspaces used before packages were
        nested by slide. An unreadable ledger returns None and puts the
        switcher into its error state, rather than guessing a path the
        ledger might contradict.
        """

        export_controller = self._export_controller_getter()
        current_slide = self._sample_loader_section.slide_id_edit.text().strip()
        if current_slide:
            scoped = export_controller.target_package_dir(current_slide, sample_id)
            if (scoped / "sample.yaml").exists():
                return scoped

        from ciliascope.io.workspace.ledger import read_workspace_ledger

        workspace_root = self._session.workspace_root
        try:
            entries = read_workspace_ledger(Path(workspace_root))
        except ValueError:
            switcher = self._sample_context_strip.sample_switcher
            switcher.populate_from_workspace(workspace_root, slide_id=current_slide or None)
            switcher.setVisible(True)
            return None
        ledger_entry = next(
            (e for e in entries if e.sample_id == sample_id),
            None,
        )
        if ledger_entry is not None and ledger_entry.slide_id is not None:
            return export_controller.target_package_dir(ledger_entry.slide_id, sample_id)
        return export_controller.export_root / sample_id

    def fov_index_for_header_sample(self, sample_id: str) -> int | None:
        survey = getattr(self._sample_loader_section, "_folder_survey", None)
        if survey is None or len(survey.fov_groups) <= 1:
            return None
        for index, group in enumerate(survey.fov_groups):
            if group.prefix == sample_id:
                return index
        return None

    def sync_header_sample_switcher(self) -> None:
        switcher = self._sample_context_strip.sample_switcher
        survey = getattr(self._sample_loader_section, "_folder_survey", None)
        if survey is not None and len(survey.fov_groups) > 1:
            fov_ids = [group.prefix for group in survey.fov_groups]
            fov_count = len(fov_ids)
            switcher.set_sample_ids(
                fov_ids,
                display_labels=[
                    f"Image {index + 1}/{fov_count} - {sample_id}"
                    for index, sample_id in enumerate(fov_ids)
                ],
                empty_label="No images",
                previous_tooltip="Previous image",
                next_tooltip="Next image",
            )
            switcher.setVisible(True)
            index = self._sample_loader_section._current_fov_index()
            if 0 <= index < len(fov_ids):
                switcher.set_current_sample(fov_ids[index])
            return

        current_slide = (
            self._sample_loader_section.slide_id_edit.text().strip() or None
        )
        switcher.populate_from_workspace(
            self._session.workspace_root, slide_id=current_slide
        )
        sample_id = self._state.identity.sample_id
        if sample_id is not None:
            switcher.set_current_sample(sample_id)
        # An open image that is not one of the saved samples would leave the
        # switcher naming a sample that is not on the canvas, so it hides.
        open_image_is_elsewhere = (
            sample_id is not None and sample_id not in switcher.sample_ids()
        )
        switcher.setVisible(
            switcher.ledger_error() is not None
            or (bool(switcher.sample_ids()) and not open_image_is_elsewhere)
        )

    def refresh_footer_undo_visibility(self) -> None:
        footer_controls = self._footer_controls_getter()
        if footer_controls is None:
            return
        index = self._workflow_tabs.currentIndex()
        current_label = None
        for label, tab_index in self._workflow_tab_indices.items():
            if tab_index == index:
                current_label = label
                break
        footer_controls.set_undo_visible(current_label in self._tabs_with_undo)
