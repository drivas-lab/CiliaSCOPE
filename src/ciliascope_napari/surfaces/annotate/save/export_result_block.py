"""In-panel result block shared by Save-tab export actions.

Renders the post-export outcome (success, error, or destructive
confirmation) inside the dock so neither the annotations export nor
the measurement-CSV export needs to open a modal dialog. One widget
serves all three states; the active state is exposed via ``kind``
and the relevant action button attributes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from qtpy.QtCore import QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.names_list import ShowListButton

# The longest run of characters the export section shows without a place to
# wrap at. Beside the dock's sidebar the section is about 180 px wide in a
# 360 px dock, and the widest letters of the font take 11.3 px each, so
# fourteen of them are 158 px. A location or a file name is one word, and
# without places to wrap it runs past the edge of the section and is cut
# there. The wrapped text is for display only (a location copied from it
# would carry the invisible places), so the labels that show it are not
# selectable; the block offers Open folder instead.
LONGEST_RUN_IN_EXPORT_SECTION = 14


class ExportResultBlock(QFrame):
    """Inline result surface used by both Save-tab export sections."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        self._kind: str | None = None
        self._body_text = ""
        self._reset_callback: Callable[[], None] | None = None
        self._cancel_callback: Callable[[], None] | None = None
        self._open_folder_path: Path | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, tokens.control_gap_px, 0, tokens.control_gap_px)
        layout.setSpacing(tokens.control_gap_px)

        self.title_label = QLabel("", self)
        self.title_label.setWordWrap(True)
        allow_narrow_width(self.title_label)
        layout.addWidget(self.title_label)

        self.body_label = QLabel("", self)
        self.body_label.setWordWrap(True)
        self.body_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        allow_narrow_width(self.body_label)
        layout.addWidget(self.body_label)

        action_row = QVBoxLayout()
        action_row.setSpacing(tokens.control_gap_px)

        # Every package the body counts, by name, for a result that left
        # some out.
        self.list_button = ShowListButton(self)
        self.list_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        action_row.addWidget(self.list_button)

        self.open_folder_button = set_button_role(
            QPushButton("Open folder", self), "primary"
        )
        self.open_folder_button.clicked.connect(self._on_open_folder)
        self.open_folder_button.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        action_row.addWidget(self.open_folder_button)

        self.reset_button = set_button_role(
            QPushButton("Reset and export all", self), "primary"
        )
        self.reset_button.clicked.connect(self._on_reset)
        self.reset_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        action_row.addWidget(self.reset_button)

        self.cancel_button = set_button_role(
            QPushButton("Cancel", self), "secondary"
        )
        self.cancel_button.clicked.connect(self._on_cancel)
        self.cancel_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        action_row.addWidget(self.cancel_button)

        self.dismiss_button = set_button_role(
            QPushButton("Dismiss", self), "secondary"
        )
        self.dismiss_button.clicked.connect(self.dismiss)
        self.dismiss_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        action_row.addWidget(self.dismiss_button)

        layout.addLayout(action_row)

        self._hide_all_buttons()
        self.setVisible(False)

    # State accessors -------------------------------------------------

    @property
    def kind(self) -> str | None:
        return self._kind

    def body_text(self) -> str:
        """The body as it was given, without the places to wrap the label shows it with."""

        return self._body_text

    def _show_body(self, body: str, detail_tooltip: str) -> None:
        self._body_text = body
        self.body_label.setText(breakable(body, longest_run=LONGEST_RUN_IN_EXPORT_SECTION))
        self.body_label.setToolTip(detail_tooltip)
        # A result said wholly by its title leaves no empty line under it.
        self.body_label.setVisible(bool(body))

    # State setters ---------------------------------------------------

    def show_success(
        self,
        *,
        title: str,
        body: str,
        open_folder_path: Path | None = None,
        detail_tooltip: str = "",
        listed: Sequence[str] = (),
        list_title: str = "",
    ) -> None:
        self._kind = "success"
        self._show_body(body, detail_tooltip)
        set_status_tier(self.title_label, "success")
        self.title_label.setText(title)
        self._open_folder_path = open_folder_path
        self._hide_all_buttons()
        if open_folder_path is not None:
            self.open_folder_button.setVisible(True)
        self.list_button.set_list(list_title, listed)
        self.dismiss_button.setVisible(True)
        self.setVisible(True)

    def show_error(
        self,
        *,
        title: str,
        body: str,
        open_folder_path: Path | None = None,
        detail_tooltip: str = "",
        listed: Sequence[str] = (),
        list_title: str = "",
    ) -> None:
        self._kind = "error"
        self._show_body(body, detail_tooltip)
        set_status_tier(self.title_label, "error")
        self.title_label.setText(title)
        self._open_folder_path = open_folder_path
        self._hide_all_buttons()
        if open_folder_path is not None:
            self.open_folder_button.setVisible(True)
        self.list_button.set_list(list_title, listed)
        self.dismiss_button.setVisible(True)
        self.setVisible(True)

    def show_warning(
        self,
        *,
        title: str,
        body: str,
        open_folder_path: Path | None = None,
        detail_tooltip: str = "",
        listed: Sequence[str] = (),
        list_title: str = "",
    ) -> None:
        self._kind = "warning"
        self._show_body(body, detail_tooltip)
        set_status_tier(self.title_label, "error")
        self.title_label.setText(title)
        self._open_folder_path = open_folder_path
        self._hide_all_buttons()
        if open_folder_path is not None:
            self.open_folder_button.setVisible(True)
        self.list_button.set_list(list_title, listed)
        self.dismiss_button.setVisible(True)
        self.setVisible(True)

    def show_recovery_prompt(
        self,
        *,
        title: str,
        body: str,
        reset_label: str = "Reset and export all",
        on_reset: Callable[[], None],
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        self._kind = "recovery_prompt"
        self._show_body(body, "")
        set_status_tier(self.title_label, "warning")
        self.title_label.setText(title)
        self._open_folder_path = None
        self._reset_callback = on_reset
        self._cancel_callback = on_cancel
        self.reset_button.setText(reset_label)
        self._hide_all_buttons()
        self.reset_button.setVisible(True)
        self.cancel_button.setVisible(True)
        self.setVisible(True)

    def dismiss(self) -> None:
        self._kind = None
        self._body_text = ""
        self._open_folder_path = None
        self._reset_callback = None
        self._cancel_callback = None
        self.title_label.setText("")
        self.body_label.setText("")
        self.body_label.setToolTip("")
        self._hide_all_buttons()
        self.setVisible(False)

    # Internal --------------------------------------------------------

    def _hide_all_buttons(self) -> None:
        self.list_button.set_list("", ())
        self.open_folder_button.setVisible(False)
        self.reset_button.setVisible(False)
        self.cancel_button.setVisible(False)
        self.dismiss_button.setVisible(False)

    def _on_open_folder(self) -> None:
        if self._open_folder_path is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._open_folder_path)))

    def _on_reset(self) -> None:
        callback = self._reset_callback
        # Clear state before invoking so a follow-on show_* from the
        # callback can configure the block fresh.
        self._reset_callback = None
        self._cancel_callback = None
        if callback is not None:
            callback()

    def _on_cancel(self) -> None:
        callback = self._cancel_callback
        self._reset_callback = None
        self._cancel_callback = None
        # Cancel hides the block by default; the callback can re-show
        # if it has follow-up content.
        self.dismiss()
        if callback is not None:
            callback()


__all__ = ["ExportResultBlock"]
