"""Plain-sentence notices a finished measurement run asks the person to read.

A profile can exclude linked cilia from the percent ciliated numerator.
The fraction can then be zero even when cilia are attached to nuclei.
The block explains such exclusions below the result line and wraps each
notice inside the narrow dock.

A run whose channels reached their detector's clip value in any cilium also
says, per channel, how many cilia that was and which readouts it leaves as
lower bounds; the counting is :mod:`ciliascope.analysis.clipping_summary`'s.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from qtpy.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ciliascope.analysis.clipping import ClippingEvidenceError
from ciliascope.analysis.clipping_summary import (
    clipping_notice_sentences,
    summarize_run_clipping,
)
from ciliascope.batch.records import FolderNotice
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.measurement.results_view import MeasurementResult
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_banner_tier,
    set_status_tier,
)
from ciliascope_napari.shared.copy.wrapping import breakable


def folder_notice_sentence(notice: FolderNotice) -> str:
    """A folder notice with how many of the measured images it applied to."""

    if notice.field_total <= 1:
        return notice.text
    return (
        f"{notice.text}\nThis applied to {notice.field_count} of "
        f"{notice.field_total} measured images."
    )


def clipping_notices(
    result: MeasurementResult | None,
    library: MarkerLibrary,
    *,
    replicate_of: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """The clipping notices of a shown run's per-cilium rows, in the stains' own names.

    A marker the library does not know is named by its id as written. A
    per-cilium table whose clipping shares cannot be read gives one sentence
    saying so, since the clipping of its cilia is then unknown.
    """

    if result is None:
        return ()

    def display_name(marker_id: str) -> str:
        entry = library.get(marker_id)
        return marker_id if entry is None else entry.display_name

    try:
        summary = summarize_run_clipping(result.rows, replicate_of=replicate_of)
    except ClippingEvidenceError as error:
        return (user_facing_failure("Reading how far clipping reaches the cilia", error),)
    return clipping_notice_sentences(summary, display_name)


class MeasurementNoticesBlock(QFrame):
    """A quiet bordered strip holding one wrapped label per notice.

    Hidden while there is nothing to say, so a run without notices leaves no
    empty frame behind.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        set_banner_tier(self, "neutral")
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(tokens.control_gap_px)
        self._labels: list[QLabel] = []
        self._sentences: list[str] = []
        self.setVisible(False)

    def show_notices(self, sentences: Iterable[str]) -> None:
        """Replace the shown notices; an empty sequence hides the block."""

        self.clear()
        for sentence in sentences:
            label = set_status_tier(QLabel(breakable(sentence), self), "neutral")
            label.setWordWrap(True)
            allow_narrow_width(label)
            self._layout.addWidget(label)
            self._labels.append(label)
            self._sentences.append(sentence)
        self.setVisible(bool(self._labels))

    def clear(self) -> None:
        """Remove every notice and hide the block."""

        for label in self._labels:
            self._layout.removeWidget(label)
            label.setParent(None)
            label.deleteLater()
        self._labels.clear()
        self._sentences.clear()
        self.setVisible(False)

    def notice_texts(self) -> list[str]:
        """The sentences currently shown, in order."""

        return list(self._sentences)


__all__ = ["MeasurementNoticesBlock", "clipping_notices", "folder_notice_sentence"]
