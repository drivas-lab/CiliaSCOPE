"""Footer controls for the per-sample workflow dock."""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_label,
    pixel_size_value_text,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role


class WorkflowFooterControls(QWidget):
    """The controls at the right end of the status line: Undo and the pixel size.

    The pixel size of the open image is shown here only while nothing above
    says it: with a folder open the folder header carries it, and saying it
    a second time in the footer adds nothing.
    """

    def __init__(
        self,
        *,
        on_undo_clicked: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.footer_undo_button = QPushButton("Undo", self)
        self.footer_undo_button.setObjectName("CiliaSCOPEFooterUndoButton")
        self.footer_undo_button.setToolTip(
            "No annotation edit to undo for the current sample."
        )
        set_button_role(self.footer_undo_button, "secondary")
        self.footer_undo_button.setEnabled(False)
        self.footer_undo_button.setVisible(False)
        self.footer_undo_button.clicked.connect(on_undo_clicked)
        layout.addWidget(self.footer_undo_button, 0)

        self.pixel_size_badge = QLabel("", self)
        self.pixel_size_badge.setObjectName("CiliaSCOPEFooterPixelSizeBadge")
        self.pixel_size_badge.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.pixel_size_badge.setProperty("ciliascope_status_tier", "idle")
        self.pixel_size_badge.setVisible(False)
        layout.addWidget(self.pixel_size_badge, 0)
        self._pixel_size_shown_elsewhere = False

    def set_undo_visible(self, visible: bool) -> None:
        self.footer_undo_button.setVisible(visible)

    def set_pixel_size_shown_elsewhere(self, shown: bool) -> None:
        """Hide the pixel size while another line of the dock states it."""

        self._pixel_size_shown_elsewhere = bool(shown)
        self._refresh_badge_visibility()

    def set_pixel_size_badge(
        self,
        *,
        pixel_size_um: float | None,
        pixel_size_source: str | None,
    ) -> None:
        if pixel_size_um is None:
            self.pixel_size_badge.setText("")
            self.pixel_size_badge.setToolTip("")
            self._refresh_badge_visibility()
            return
        shown = pixel_size_value_text(pixel_size_um)
        self.pixel_size_badge.setText(f"{shown} µm/px")
        self.pixel_size_badge.setToolTip(
            f"Pixel size: {shown} µm/px; source: {pixel_size_source_label(pixel_size_source)}"
            if pixel_size_source
            else f"Pixel size: {shown} µm/px"
        )
        self._refresh_badge_visibility()

    def _refresh_badge_visibility(self) -> None:
        self.pixel_size_badge.setVisible(
            bool(self.pixel_size_badge.text()) and not self._pixel_size_shown_elsewhere
        )
