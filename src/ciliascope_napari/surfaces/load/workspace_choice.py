"""The workspace choice the Load images tab asks for before any image opens.

Shown until the person has chosen the workspace folder: the folder offered
(the CiliaSCOPE folder's Workspace unless another was set) and the two ways
to answer. What the folder holds is the panel's tooltip; that moving source
images breaks the link to their working copy, and how many images napari
has open that open here once the folder is chosen, are the tooltip of the
button that takes the folder. A folder set earlier that cannot be reached
now is offered as it is, said to be out of reach, with "Try this folder
again" in place of "Use this folder". The dock decides when it is shown and
carries out the answer.
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QLabel, QPushButton, QWidget

from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.workspace_words import (
    MOVING_IMAGES_BREAKS_THE_LINK,
    WHAT_THE_WORKSPACE_HOLDS,
)
from ciliascope_napari.shared.copy.wrapping import breakable


class WorkspaceChoicePanel(SectionGroup):
    """Asks for the workspace folder, offering one, before images open."""

    use_offered_requested = Signal()
    """The person took the folder offered."""
    choose_other_requested = Signal()
    """The person asked to pick another folder."""
    retry_requested = Signal()
    """The person asked to try the out-of-reach folder offered again."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            "Workspace",
            WHAT_THE_WORKSPACE_HOLDS,
            parent,
        )
        self.setObjectName("CiliaSCOPEWorkspaceChoicePanel")
        layout = self.layout()

        self.folder_label = QLabel("", self)
        self.folder_label.setWordWrap(True)
        allow_narrow_width(self.folder_label)
        layout.addWidget(self.folder_label)

        self.unreachable_label = QLabel("", self)
        self.unreachable_label.setWordWrap(True)
        allow_narrow_width(self.unreachable_label)
        self.unreachable_label.setVisible(False)
        layout.addWidget(self.unreachable_label)

        # Stacked full width, as Source stacks its two actions: side by side
        # the second label does not fit the narrow dock.
        self.use_offered_button = set_button_role(
            QPushButton("Use this folder", self), "primary"
        )
        self.retry_button = set_button_role(
            QPushButton("Try this folder again", self), "primary"
        )
        self.retry_button.setVisible(False)
        self.choose_other_button = set_button_role(
            QPushButton("Choose another folder…", self), "secondary"
        )
        self.choose_other_button.setToolTip(
            "Pick another folder for CiliaSCOPE's working files."
        )
        for button in (self.use_offered_button, self.retry_button, self.choose_other_button):
            allow_narrow_width(button)
            layout.addWidget(button)
        self._waiting_sentence = ""
        self._refresh_answer_tooltips()

        self.use_offered_button.clicked.connect(self.use_offered_requested.emit)
        self.retry_button.clicked.connect(self.retry_requested.emit)
        self.choose_other_button.clicked.connect(self.choose_other_requested.emit)

    def offer(self, folder: Path | str, *, reachable: bool = True) -> None:
        """Name the folder offered; one set earlier and out of reach now is said to be."""

        # Fourteen of the font's widest letters fit the page beside the rail
        # in a 360 px dock, so no run of the location is left longer.
        self.folder_label.setText(breakable(f"Folder: {folder}", longest_run=14))
        self.folder_label.setToolTip(str(folder))
        self.use_offered_button.setVisible(reachable)
        self.retry_button.setVisible(not reachable)
        self.unreachable_label.setVisible(not reachable)
        if not reachable:
            self.unreachable_label.setText(
                "This folder cannot be reached. Is its drive attached?"
            )

    def say_still_unreachable(self) -> None:
        """Say that trying the folder offered again found it still out of reach."""

        self.unreachable_label.setText("This folder still cannot be reached.")

    def show_waiting_images(self, count: int) -> None:
        """Count the images napari has open that open here once the folder is chosen.

        The count is told on the buttons that take a folder, beside what
        taking one means for the images.
        """

        if count == 1:
            self._waiting_sentence = "1 image already in napari opens after you choose."
        elif count > 1:
            self._waiting_sentence = (
                f"{count} images already in napari open after you choose."
            )
        else:
            self._waiting_sentence = ""
        self._refresh_answer_tooltips()

    def _refresh_answer_tooltips(self) -> None:
        sentences = [MOVING_IMAGES_BREAKS_THE_LINK]
        if self._waiting_sentence:
            sentences.append(self._waiting_sentence)
        tooltip = "\n\n".join(sentences)
        self.use_offered_button.setToolTip(tooltip)
        self.retry_button.setToolTip(tooltip)


__all__ = ["WorkspaceChoicePanel"]
