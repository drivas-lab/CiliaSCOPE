"""Three-count corpus-readiness badge shared by the training surfaces."""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtGui import QResizeEvent
from qtpy.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.status.pill import StatusPill, StatusTier


def _tier_for_fraction(count: int, total: int) -> StatusTier:
    """Map a (count, total) pair to a status tier.

    ``count == 0`` is idle; ``count == total`` (with ``total > 0``) is
    success; anything between is pending. The training header badge uses
    this for the complete and finalized counts; the registered count has
    no fraction (it is its own total) and gets a separate predicate.
    """

    if count <= 0:
        return "idle"
    if total > 0 and count >= total:
        return "success"
    return "pending"


class TrainingHeaderBadge(QWidget):
    """Three-pill count badge for the training surfaces.

    Shows registered, complete, and finalized counts left to right with
    mid-dot separators, or one count to a row when the strip is too narrow
    to hold all three whole. Two counts on one row and the third alone
    below read as a pair and a stray, so the counts are either one line or
    a list. Each count carries a status tier that drives
    a colored glyph, so corpus readiness reads at a glance. The widget is a
    thin composition over `StatusPill`.
    """

    def __init__(
        self,
        *,
        registered_provider: Callable[[], int],
        complete_provider: Callable[[], int],
        finalized_provider: Callable[[], int],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("trainingHeaderBadge")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # Never force the containing tab wider than the dock floor. Three
        # full-text count pills are naturally wider than the Corpus tab, and
        # a QLabel will not shrink below its own text, so the tab would
        # overflow horizontally. Released to a zero minimum, the badge takes
        # what the tab gives it and the pills left-pack; the "Corpus" section
        # header sits directly below, so the counts read in context without
        # their own prefix.
        allow_narrow_width(self)
        self._registered_provider = registered_provider
        self._complete_provider = complete_provider
        self._finalized_provider = finalized_provider

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(2)
        self._rows: list[QHBoxLayout] = []
        for _ in range(3):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addStretch(1)
            layout.addLayout(row)
            self._rows.append(row)

        # Each sub-pill carries its count and the state word in full;
        # abbreviating them to "reg / rev / fin" read as jargon. The
        # strip stays readable at the dock floor by wrapping, not by
        # shortening the words.
        self.registered_pill = StatusPill(tier="idle", noun="", parent=self)
        self.complete_pill = StatusPill(tier="idle", noun="", parent=self)
        self.finalized_pill = StatusPill(tier="idle", noun="", parent=self)
        self._pills = (self.registered_pill, self.complete_pill, self.finalized_pill)
        for pill in self._pills:
            pill.state_label.hide()
            # StatusPill defaults to an Ignored/min-0 width so it can shrink
            # inside a scroll area; in this fixed count strip that collapses
            # each pill to nothing once it is not stretched. Claim the pill's
            # natural width instead so the whole count reads.
            pill.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
            pill.noun_label.setSizePolicy(
                QSizePolicy.Preferred, QSizePolicy.Preferred
            )
        # A mid-dot sits between two counts that share a row; a count that
        # starts a new row has none.
        self._dots = tuple(QLabel("·", self) for _ in range(2))
        for dot in self._dots:
            dot.setObjectName("trainingHeaderBadgeSeparator")
        # The pills size to their own content and left-pack behind each
        # row's trailing stretch. A count moves to the next row when the
        # row cannot hold it whole; sharing a narrow row equally clipped
        # the nouns themselves.
        self._row_of_pill: tuple[int, ...] = ()
        self._flow(self.width())

        self.refresh()

    def refresh(self) -> None:
        """Re-read the provider counts and update tiers and nouns."""

        registered = int(self._registered_provider())
        complete = int(self._complete_provider())
        finalized = int(self._finalized_provider())

        self.registered_pill.set_tier("success" if registered > 0 else "idle")
        self.registered_pill.set_noun(f"{registered} registered")
        self.registered_pill.setToolTip(f"{registered} registered images")
        self.complete_pill.set_tier(_tier_for_fraction(complete, registered))
        self.complete_pill.set_noun(f"{complete} complete")
        self.complete_pill.setToolTip(
            f"{complete} images with every annotation layer complete"
        )
        self.finalized_pill.set_tier(_tier_for_fraction(finalized, registered))
        self.finalized_pill.set_noun(f"{finalized} finalized")
        self.finalized_pill.setToolTip(f"{finalized} finalized images")
        self._flow(self.width())

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Re-pack the counts into rows for the new width."""

        super().resizeEvent(event)
        self._flow(event.size().width())

    def _flow(self, width: int) -> None:
        margins = self.layout().contentsMargins()
        available = width - margins.left() - margins.right()
        spacing = self._rows[0].spacing()
        dot_width = self._dots[0].sizeHint().width()
        one_line = sum(pill.sizeHint().width() for pill in self._pills) + (
            len(self._pills) - 1
        ) * (spacing + dot_width + spacing)
        assignment = (
            [0] * len(self._pills)
            if one_line <= available
            else list(range(len(self._pills)))
        )
        if tuple(assignment) == self._row_of_pill:
            return
        for pill in self._pills:
            for candidate in self._rows:
                candidate.removeWidget(pill)
        for dot in self._dots:
            for candidate in self._rows:
                candidate.removeWidget(dot)
            dot.hide()
        for index, pill in enumerate(self._pills):
            target = self._rows[assignment[index]]
            if index > 0 and assignment[index] == assignment[index - 1]:
                dot = self._dots[index - 1]
                target.insertWidget(target.count() - 1, dot)
                dot.show()
            target.insertWidget(target.count() - 1, pill)
        self._row_of_pill = tuple(assignment)
        self.updateGeometry()

    def full_text(self) -> str:
        """Return the three counts as one "Corpus: ..." phrase."""

        registered = int(self._registered_provider())
        complete = int(self._complete_provider())
        finalized = int(self._finalized_provider())
        return (
            f"Corpus: {registered} registered"
            f" · {complete} complete"
            f" · {finalized} finalized"
        )
