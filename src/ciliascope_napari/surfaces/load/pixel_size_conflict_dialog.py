"""Modal dialog shown when the calibration probes return ``verdict="conflict"``.

A conflict means the metadata sources disagree and nothing ranks one above
the other: several tie for the finest recorded precision, or an acquisition
sidecar matched to the image by name contradicts the image file's own value.
No value can be chosen automatically. Each source is listed with its value
and a Use button, the buttons in one column; the user uses one recorded
value, or chooses Decide later and enters a value. For an image of a folder
the source used is added to the sources chosen for the folder: every image
of it whose sources conflict with that source among them, and no source
chosen earlier, takes that source's value, and the dialog says so before
anything is used.

Return and Enter never apply a value. On macOS the native button style can
highlight a button as the default even when Qt reports none, and a user who
presses Return to dismiss the dialog would otherwise apply a calibration that
could not be verified. So no button is default or focusable, the dialog
swallows Return and Enter, and a separator line sits between the Use buttons
and Decide later so the platform does not treat the last button as the
default. An offscreen test covers the key handling and button flags; the
absence of the native highlight can only be checked by eye on macOS.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role


class ReturnKeyInertDialog(QDialog):
    """Dialog whose Return and Enter keys do nothing.

    Used for choices that change the calibration: a stray Return must not
    pick a value. Esc still rejects, because cancelling is the safe action.
    """

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)


def make_inert_button(button: QPushButton) -> QPushButton:
    """Strip default and focus behaviour so no key press can click ``button``."""
    button.setDefault(False)
    button.setAutoDefault(False)
    button.setFocusPolicy(Qt.NoFocus)
    return button


@dataclass(frozen=True)
class PixelSizeConflictRow:
    """One row of the conflict dialog: a source label and a value.

    ``source`` is the wire-format source string (``"leica_xml"``,
    ``"tiff_metadata_baseline"``, etc.). ``display_label`` is the
    UI-rendered prose (``"Leica sidecar"``, ``"TIFF resolution tags"``).
    ``pixel_size_um`` is the calibration value the user can use.
    """

    source: str
    display_label: str
    pixel_size_um: float


class PixelSizeConflictDialog(ReturnKeyInertDialog):
    """Modal choice between tied, disagreeing calibrations.

    Emits ``calibration_applied(source, pixel_size_um)`` and accepts when a
    row's Use is pressed. Decide later and Esc reject without using a value;
    the image is then left with none. With ``settles_folder`` a line under the
    question says the source used is used for the folder's other images
    where it disagrees with another source, and where that is undone.
    """

    calibration_applied = Signal(str, float)

    def __init__(
        self,
        rows: Sequence[PixelSizeConflictRow],
        *,
        settles_folder: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose the pixel size")
        self.setModal(True)

        layout = QVBoxLayout(self)

        header = QLabel("The image's files state different pixel sizes. Which is right?", self)
        header.setWordWrap(True)
        layout.addWidget(header)
        self.folder_note: QLabel | None = None
        if settles_folder:
            self.folder_note = QLabel(
                "The source you use is also used for this folder's other images "
                "wherever it disagrees with another source. Clear it under "
                "Pixel size for the folder.",
                self,
            )
            self.folder_note.setProperty("ciliascope_text_role", "helper")
            self.folder_note.setWordWrap(True)
            layout.addWidget(self.folder_note)

        # Each source carries its own Use so the source stays next to its
        # value; the labels share one column and the buttons the next, so
        # the buttons line up whatever the length of each label.
        self._rows_widget = QWidget(self)
        rows_layout = QGridLayout(self._rows_widget)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setColumnStretch(0, 1)
        self._row_labels: list[QLabel] = []
        self._apply_buttons: list[QPushButton] = []
        for index, row in enumerate(rows):
            row_label = QLabel(
                f"{row.display_label}: {pixel_size_value_text(row.pixel_size_um)} µm/px",
                self._rows_widget,
            )
            apply_btn = make_inert_button(
                set_button_role(QPushButton("Use", self._rows_widget), "primary")
            )

            def _make_apply(captured_row=row):
                def _apply():
                    self.calibration_applied.emit(
                        captured_row.source, captured_row.pixel_size_um
                    )
                    self.accept()

                return _apply

            apply_btn.clicked.connect(_make_apply())
            rows_layout.addWidget(row_label, index, 0)
            rows_layout.addWidget(apply_btn, index, 1)
            self._row_labels.append(row_label)
            self._apply_buttons.append(apply_btn)
        layout.addWidget(self._rows_widget)

        # A non-button widget between the Use buttons and Decide later, so
        # the platform style has no "last button" to promote to default.
        self._row_to_cancel_separator = QFrame(self)
        self._row_to_cancel_separator.setFrameShape(QFrame.HLine)
        self._row_to_cancel_separator.setFrameShadow(QFrame.Sunken)
        layout.addWidget(self._row_to_cancel_separator)

        self._cancel_button = make_inert_button(
            set_button_role(QPushButton("Decide later", self), "secondary")
        )
        self._cancel_button.clicked.connect(self.reject)
        layout.addWidget(self._cancel_button)

        # The dialog itself holds focus, so no button starts focused.
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()

    @property
    def apply_buttons(self) -> tuple[QPushButton, ...]:
        """The per-source Use buttons, in row order."""
        return tuple(self._apply_buttons)

    @property
    def cancel_button(self) -> QPushButton:
        return self._cancel_button
