"""Workspace preference routing for the per-sample dock shell."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ciliascope.io.package.export import (
    SamplePackageExporter,
)


@dataclass(frozen=True)
class WorkspacePreferenceRoutingPorts:
    """Explicit shell ports used by workspace preference propagation."""

    session: Any
    export_section_getter: Callable[[], Any | None]
    metadata_section_getter: Callable[[], Any | None]
    settings_section_getter: Callable[[], Any | None]
    sync_header_sample_switcher: Callable[[], None]
    export_controller_factory: Callable[..., SamplePackageExporter]
    sync_export_annotations_roots: Callable[[], None]


class WorkspacePreferenceRoutingController:
    """Apply workspace-related preferences without root-widget reach-through."""

    def __init__(
        self,
        *,
        session: Any,
        export_section_getter: Callable[[], Any | None],
        metadata_section_getter: Callable[[], Any | None],
        settings_section_getter: Callable[[], Any | None],
        sync_header_sample_switcher: Callable[[], None],
        export_controller_factory: Callable[..., SamplePackageExporter] = (
            SamplePackageExporter
        ),
        sync_export_annotations_roots: Callable[[], None] = lambda: None,
    ) -> None:
        self._ports = WorkspacePreferenceRoutingPorts(
            session=session,
            export_section_getter=export_section_getter,
            metadata_section_getter=metadata_section_getter,
            settings_section_getter=settings_section_getter,
            sync_header_sample_switcher=sync_header_sample_switcher,
            export_controller_factory=export_controller_factory,
            sync_export_annotations_roots=sync_export_annotations_roots,
        )

    def on_workspace_root_preference_changed(
        self,
        _old_value: object,
        new_value: object,
    ) -> None:
        if not new_value:
            return
        self.apply_workspace_root(Path(str(new_value)))

    def on_package_export_root_preference_changed(
        self,
        _old_value: object,
        new_value: object,
    ) -> None:
        session = self._ports.session
        session.package_export_root_override = Path(str(new_value)) if new_value else None
        self._refresh_export_roots()

    def apply_workspace_root(self, chosen_path: Path) -> None:
        session = self._ports.session
        session.workspace_root = Path(chosen_path)
        session.sample_package_dirs = []
        session.sample_metadata_path = None
        session.dataset_manifest_path = None
        session.split_manifest_path = None
        session.annotated_data_root = None
        session.signals.sample_package_dirs_changed.emit()
        self._refresh_export_roots()
        metadata_section = self._ports.metadata_section_getter()
        if metadata_section is not None:
            metadata_section.session = session
            metadata_section._sync_path_edit_from_session()
            metadata_section.refresh()
        self._ports.sync_header_sample_switcher()
        settings_section = self._ports.settings_section_getter()
        if settings_section is not None:
            settings_section.refresh_workspace_root(session.workspace_root)

    def _refresh_export_roots(self) -> None:
        session = self._ports.session
        export_section = self._ports.export_section_getter()
        if export_section is not None:
            export_section.set_workspace_root(session.workspace_root)
            export_section.controller = self._ports.export_controller_factory(
                export_root=session.package_export_root
            )
        # Export annotations reads the packages folder finalization writes
        # to and the workspace that holds its ledger, so it follows both.
        self._ports.sync_export_annotations_roots()
