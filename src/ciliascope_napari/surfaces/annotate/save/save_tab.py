"""Composed Save for training body for saved-draft and finalization surfaces."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtWidgets import (
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.surfaces.annotate.save.export_presentation import (
    UNFINALIZE_RUNNING_TOOLTIP,
)
from ciliascope_napari.surfaces.annotate.save.return_export_section import (
    ReturnExportSection,
)
from ciliascope_napari.surfaces.annotate.save.working_copy_section import (
    NEWER_EDITS_PENDING,
    RESTORE_DRAFT_LABEL,
    SAVE_DRAFT_LABEL,
    WORKING_COPY_RESTORED,
)

if TYPE_CHECKING:
    from ciliascope.state.annotation_state import AnnotationState
    from ciliascope_napari.surfaces.annotate.save.export_section import ExportSection
    from ciliascope_napari.surfaces.annotate.save.working_copy_section import WorkingCopySection


def has_save_surface_mask_state(state: AnnotationState) -> bool:
    """Whether any mask exists to save: a live layer, an instance mask, or a
    non-empty cilium/nucleus inference array. Drives Save for training's empty-state
    banner versus the save body.
    """
    if (
        state.layers.mask_layer is not None
        or state.layers.nucleus_mask_layer is not None
        or bool(state.nucleus_object_masks)
    ):
        return True
    prediction = state.prediction
    for mask in (
        prediction.predicted_cilium_mask,
        prediction.cilium_imported_from_prediction_mask,
        prediction.nucleus_view.predicted_mask,
        prediction.nucleus_view.imported_from_prediction_mask,
    ):
        if mask is not None and np.any(np.asarray(mask) != 0):
            return True
    return False


class SaveTabSection(QWidget):
    """Render saved-draft status around the existing save surfaces."""

    def __init__(
        self,
        *,
        working_copy_section: WorkingCopySection,
        export_section: ExportSection,
        source_lab_provider: Callable[[], str | None] | None = None,
        remember_source_lab: Callable[[str | None], object] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.working_copy_section = working_copy_section
        self.export_section = export_section
        self._source_lab_provider = source_lab_provider
        self._remember_source_lab = remember_source_lab
        allow_narrow_width(self)
        self._build_ui()

    @property
    def unfinalize_button(self) -> QPushButton:
        return self.export_section.unfinalize_button

    def has_surface_mask_state(self) -> bool:
        return has_save_surface_mask_state(self.export_section.state)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.control_gap_px)

        layout.addWidget(self._build_action_panel())
        layout.addWidget(self.export_section)
        self.return_export_section = ReturnExportSection(
            workspace_root=self._workspace_root(),
            packages_dir=self._packages_dir(),
            annotator_identity=self._current_annotator_identity(),
            annotator_identity_provider=self._current_annotator_identity,
            source_lab_provider=self._source_lab_provider,
            remember_source_lab=self._remember_source_lab,
            parent=self,
        )
        layout.addWidget(self.return_export_section)
        self.export_section.export_succeeded.connect(self._on_export_succeeded)
        self.working_copy_section.state_changed.connect(self.refresh_actions)
        self.working_copy_section.checkpoint_state_changed.connect(
            self.refresh_checkpoint_actions
        )
        self.export_section.unfinalize_pending_changed.connect(
            self.refresh_checkpoint_actions
        )

        self.refresh_actions()

    def _build_action_panel(self) -> QWidget:
        # The description names only the control shown under it; the line
        # below it says whether a draft exists and how it was written.
        panel = SectionGroup("Saved draft", "", self)
        panel.setObjectName("CiliaSCOPESaveActionPanel")
        layout = panel.layout()
        layout.setSpacing(tokens.control_gap_px)

        self.save_button = set_button_role(
            QPushButton(SAVE_DRAFT_LABEL, panel), "primary"
        )
        self.save_button.clicked.connect(self._save_button_clicked)
        self.save_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(self.save_button)
        layout.addWidget(self.save_button)

        self.restore_button = set_button_role(
            QPushButton(RESTORE_DRAFT_LABEL, panel), "secondary"
        )
        self.restore_button.clicked.connect(self._restore_button_clicked)
        self.restore_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(self.restore_button)
        layout.addWidget(self.restore_button)

        self.status_label = QLabel("", panel)
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Preferred,
        )
        allow_narrow_width(self.status_label)
        layout.addWidget(self.status_label)

        return panel

    def _save_button_clicked(self) -> None:
        logger = session_log.get_session_logger()
        logger.info("save-clicked begin")
        try:
            self.working_copy_section.save_working_copy()
            self.refresh_actions()
        finally:
            logger.info(
                f"save-clicked end status={self.status_label.text()!r}"
            )

    def _restore_button_clicked(self) -> None:
        logger = session_log.get_session_logger()
        logger.info("restore-clicked begin")
        try:
            self.working_copy_section.restore_working_copy()
            self.refresh_actions()
        finally:
            logger.info(
                f"restore-clicked end status={self.status_label.text()!r}"
            )

    def _workspace_root(self) -> Path | None:
        """The workspace finalization records its ledger in.

        This is not the parent of the packages folder: a Packages folder
        chosen in Settings can sit anywhere.
        """
        workspace_root = getattr(self.export_section, "workspace_root", None)
        if workspace_root is not None:
            return Path(workspace_root)
        packages_dir = self._packages_dir()
        return packages_dir.parent if packages_dir is not None else None

    def _packages_dir(self) -> Path | None:
        """The folder finalization writes sample packages to."""
        controller = getattr(self.export_section, "controller", None)
        export_root = getattr(controller, "export_root", None)
        return Path(export_root) if export_root is not None else None

    def sync_export_roots(self) -> None:
        """Point Export annotations at the workspace and packages folder finalization uses."""
        self.return_export_section.set_workspace_root(
            self._workspace_root(), self._packages_dir()
        )

    def _current_annotator_identity(self) -> str | None:
        current_annotator = getattr(self.export_section, "_current_annotator", None)
        if not callable(current_annotator):
            return None
        return current_annotator()

    def _on_export_succeeded(self, _package: object) -> None:
        self.sync_export_roots()
        self.return_export_section.refresh_async()

    def refresh_actions(self) -> None:
        self.working_copy_section.refresh_state()
        self.export_section.refresh_enabled()
        # Pick up the live workspace root before refreshing so a mid-session
        # workspace swap lands the next export in the new location instead of
        # the one this tab was constructed against.
        self.sync_export_roots()
        self.refresh_checkpoint_actions()

    def refresh_checkpoint_actions(self) -> None:
        """Refresh saved-draft controls without rescanning annotation integrity."""

        self.export_section.refresh_pending_state()
        self.save_button.setEnabled(
            self.working_copy_section.save_button.isEnabled()
        )
        self.save_button.setToolTip(
            self.working_copy_section.save_button.toolTip()
        )
        self.restore_button.setEnabled(
            self.working_copy_section.restore_button.isEnabled()
        )
        self.restore_button.setToolTip(
            self.working_copy_section.restore_button.toolTip()
        )
        if self.working_copy_section.is_pending():
            self.save_button.setEnabled(False)
            self.restore_button.setEnabled(False)
        if self.export_section.is_unfinalize_pending():
            # Unfinalize waits for a save in progress and then takes the
            # image's drafts; a draft saved or restored meanwhile would
            # refuse it.
            for button in (self.save_button, self.restore_button):
                button.setEnabled(False)
                button.setToolTip(UNFINALIZE_RUNNING_TOOLTIP)
        mirror = getattr(self, "restore_mirror_button", None)
        if mirror is not None:
            mirror.setEnabled(self.restore_button.isEnabled())
            mirror.setToolTip(self.restore_button.toolTip())
        working_copy_status = self.working_copy_section.status_label.text()
        working_copy_tooltip = self.working_copy_section.status_label.toolTip()
        if working_copy_status.startswith("Saved: "):
            lines = working_copy_status.splitlines()
            summary = self.working_copy_section.last_capture_summary()
            status = f"Saved: {summary}" if summary else "Saved"
            newer_edits_pending = lines[-1:] == [NEWER_EDITS_PENDING]
            if newer_edits_pending:
                status = f"{status}; newer edits pending"
            path_lines = lines[1:-1] if newer_edits_pending else lines[1:]
            self.status_label.setText(f"{status}.")
            self.status_label.setToolTip("\n".join(path_lines))
        elif working_copy_status == WORKING_COPY_RESTORED:
            self.status_label.setText(WORKING_COPY_RESTORED)
            self.status_label.setToolTip("")
        else:
            # A failed save can name a file by its whole location, which is
            # one word to a label and would run past the panel's edge.
            self.status_label.setText(breakable(working_copy_status))
            self.status_label.setToolTip(working_copy_tooltip)
        # With no draft and no save result there is nothing to say; why Save
        # or Restore is unavailable is in that button's tooltip.
        self.status_label.setVisible(bool(self.status_label.text()))
