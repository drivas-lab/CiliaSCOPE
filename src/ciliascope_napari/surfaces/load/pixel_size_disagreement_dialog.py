"""Qt rendering of the metadata-versus-entered pixel-size disagreement choice.

The decision itself lives in :mod:`ciliascope.io.calibration.pixel_size_policy`; this
module only shows the two values and records which button was pressed.

The metadata value is named by where it came from, in the words the rest
of the load form uses (``ImageJ metadata``, ``Leica sidecar``,
``TIFF resolution tags``), never by its recorded key. A value from the
baseline TIFF resolution tags is called the TIFF value; any other is
called by its source.
"""

from __future__ import annotations

from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope_napari.surfaces.load.pixel_size import _SOURCE_LABEL
from ciliascope_napari.surfaces.load.pixel_size_conflict_dialog import (
    ReturnKeyInertDialog,
    make_inert_button,
)


def metadata_value_wording(source: str) -> tuple[str, str]:
    """How the dialog names a metadata source and the value it supplied.

    Returns the source's name as the load form shows it and the name of
    its value: ``("TIFF resolution tags", "TIFF value")`` for the baseline
    resolution tags, ``"corrected OME-TIFF value"`` for an OME block whose
    converter divided each axis's length by its pixel count, ``("ImageJ metadata", "ImageJ
    metadata value")`` and the like for every other source.
    """

    label = _SOURCE_LABEL.get(source, source)
    if source == "tiff_metadata_baseline":
        return label, "TIFF value"
    if source == "tiff_metadata_ome_pitch_corrected":
        return label, "corrected OME-TIFF value"
    return label, f"{label} value"


def build_pixel_size_disagreement_dialog(dialog) -> ReturnKeyInertDialog:
    """Build the modal dialog for ``dialog``, a core disagreement adapter.

    Pressing a Use button stores the choice on ``dialog`` and accepts.
    Return and Enter do nothing, so a value is only ever chosen by a click.
    """
    qt_dialog = ReturnKeyInertDialog()
    qt_dialog.setWindowTitle("Choose the pixel size")
    qt_dialog.setModal(True)
    layout = QVBoxLayout(qt_dialog)

    drift_pct = dialog.relative_drift * 100.0
    source_label, value_name = metadata_value_wording(dialog.tiff_source)
    layout.addWidget(
        QLabel(
            f"You typed {pixel_size_value_text(dialog.annotator_value)} µm/px; the "
            f"{source_label} states {pixel_size_value_text(dialog.tiff_value)} µm/px "
            f"({drift_pct:.1f}% apart)."
        )
    )

    # Whichever value is kept, the other is recorded beside it as its
    # cross-check, with how far the two differ.
    btn_tiff = make_inert_button(
        QPushButton(f"Use {value_name} ({pixel_size_value_text(dialog.tiff_value)} µm/px)")
    )
    btn_annotator = make_inert_button(
        QPushButton(f"Use my value ({pixel_size_value_text(dialog.annotator_value)} µm/px)")
    )
    btn_cancel = make_inert_button(QPushButton("Cancel and recheck"))

    # A plain row rather than a QDialogButtonBox: the button box promotes
    # its first accept button to default when shown, which would make
    # Return choose the TIFF value.
    button_row = QHBoxLayout()
    for button in (btn_tiff, btn_annotator, btn_cancel):
        button_row.addWidget(button)

    dialog.record_choice(dialog.CANCEL)

    def _choose(choice: int) -> None:
        dialog.record_choice(choice)
        qt_dialog.accept()

    btn_tiff.clicked.connect(lambda: _choose(dialog.USE_TIFF))
    btn_annotator.clicked.connect(lambda: _choose(dialog.USE_ANNOTATOR))
    btn_cancel.clicked.connect(qt_dialog.reject)

    layout.addLayout(button_row)
    qt_dialog.setFocus()
    return qt_dialog


def exec_pixel_size_disagreement_dialog(dialog) -> int:
    """Show the disagreement dialog modally and return the recorded choice."""
    build_pixel_size_disagreement_dialog(dialog).exec()
    return dialog.choice
