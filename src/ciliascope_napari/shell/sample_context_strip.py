"""Sample-context strip: sticky header above the workflow tab strip.

One compact row: the full-width sample switcher. Its public surface is
the switcher widget and the re-emitted `sample_chosen(sample_id)`
signal. The widget owns no state of its own; callers push the
workspace ledger into the switcher.
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QFrame, QSizePolicy, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome.sample_switcher import SampleSwitcher
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width

class SampleContextStrip(QWidget):
    """Sticky header with the finalized-sample switcher.

    Per-image workflow state is shown on the surfaces that own it: the
    image list rows, Masks › Save for training, and the Measure results, not here.
    """

    sample_chosen = Signal(str)

    def __init__(self, *, theme_broker=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sampleContextStrip")
        allow_narrow_width(self)

        wrapper = QVBoxLayout(self)
        wrapper.setContentsMargins(0, 0, 0, 0)
        wrapper.setSpacing(0)

        frame = QFrame(self)
        frame.setFrameShape(QFrame.NoFrame)
        allow_narrow_width(frame)
        wrapper.addWidget(frame)

        column = QVBoxLayout(frame)
        column.setContentsMargins(8, 4, 8, 4)
        column.setSpacing(4)

        self.sample_switcher = SampleSwitcher(parent=self)
        self.sample_switcher.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Maximum
        )
        self.sample_switcher.setVisible(False)
        column.addWidget(self.sample_switcher)

        self.sample_switcher.sample_chosen.connect(self.sample_chosen)
