"""Structured-row status surface: glyph + state word + noun.

`StatusPill` renders status as three columns rather than a prose
paragraph: a glyph, a state word ("Idle", "Running", "Success"), and a
noun ("nucleus mask", "cilium prediction", "cohort manifest"). All three
are mandatory, so every caller produces the same shape and there is no
short form with only a glyph and a noun.

Six tiers (idle, pending, running, success, warning, error) map to the
`StatusAggregator` priority taxonomy. A tier colors only the glyph; the
state word and the noun read at the standard text weight so the row stays
legible at the dock width floor.
"""

from __future__ import annotations

from typing import Literal

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.status.footer import elide_at_word


StatusTier = Literal["idle", "pending", "running", "success", "warning", "error"]


_TIER_GLYPHS: dict[StatusTier, str] = {
    "idle": "◌",       # dotted circle
    "pending": "○",    # white circle
    "running": "◔",    # circle with upper right quadrant black
    "success": "●",    # black circle
    "warning": "⚠",    # warning sign
    "error": "✖",      # heavy multiplication x
}

_TIER_WORDS: dict[StatusTier, str] = {
    "idle": "Idle",
    "pending": "Pending",
    "running": "Running",
    "success": "Done",
    "warning": "Warning",
    "error": "Error",
}

_TIER_GLYPH_COLORS: dict[StatusTier, str] = {
    "idle": tokens.status_glyph_idle_color,
    "pending": tokens.status_glyph_pending_color,
    "running": tokens.status_glyph_running_color,
    "success": tokens.status_glyph_success_color,
    "warning": tokens.status_glyph_warning_color,
    "error": tokens.status_glyph_error_color,
}


class _ElidingNounLabel(QLabel):
    """A single-line label that drops whole words to fit its width.

    The full noun stays on hover, so a long progress line ("epoch 12/40,
    23 min elapsed") never runs off the dock's edge mid-word.
    """

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self._laid_out = False

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self._render()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._laid_out = True
        self._render()

    def sizeHint(self) -> QSize:
        # Ask the layout for the full noun's width even while elided, so a
        # row with spare room hands it back instead of settling on the
        # shorter text.
        hint = super().sizeHint()
        margins = self.contentsMargins()
        full_width = (
            self.fontMetrics().horizontalAdvance(self._full_text)
            + margins.left()
            + margins.right()
        )
        return QSize(max(hint.width(), full_width), hint.height())

    def _render(self) -> None:
        # Before the row is laid out the label's width means nothing; the
        # first resize event renders the elision.
        width = self.contentsRect().width() if self._laid_out else 0
        shown = (
            elide_at_word(self.fontMetrics(), self._full_text, width)
            if width > 0
            else self._full_text
        )
        self.setText(shown)
        self.setToolTip(self._full_text if shown != self._full_text else "")


class StatusPill(QWidget):
    """A horizontal row of three labels: glyph, state word, noun."""

    def __init__(
        self,
        tier: StatusTier,
        noun: str,
        *,
        elide_noun: bool = False,
        wrap_noun: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        """``elide_noun`` drops whole words from a long noun to fit the row,
        with the full text on hover; a compact count strip keeps the plain
        label so its short nouns size the row instead. ``wrap_noun`` wraps a
        long noun onto further lines instead, for a line that must be read
        whole (a run's progress), with the glyph level with its first line."""

        super().__init__(parent)
        self._noun = noun
        self.setObjectName("statusPill")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.glyph_label = QLabel(self)
        self.glyph_label.setObjectName("statusPillGlyph")
        self.glyph_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.glyph_label)

        self.state_label = QLabel(self)
        self.state_label.setObjectName("statusPillState")
        layout.addWidget(self.state_label)

        self.noun_label = (
            _ElidingNounLabel(noun, self) if elide_noun else QLabel(noun, self)
        )
        self.noun_label.setObjectName("statusPillNoun")
        wraps = wrap_noun and not elide_noun
        self.noun_label.setWordWrap(wraps)
        self.noun_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        allow_narrow_width(self.noun_label)
        layout.addWidget(self.noun_label, 1)
        if wraps:
            for label in (self.glyph_label, self.state_label):
                layout.setAlignment(label, Qt.AlignTop)

        self._tier: StatusTier = "idle"
        self.set_tier(tier)

    def set_tier(self, tier: StatusTier) -> None:
        if tier not in _TIER_GLYPHS:
            raise ValueError(f"unknown status tier {tier!r}")
        self._tier = tier
        self.glyph_label.setText(_TIER_GLYPHS[tier])
        self.glyph_label.setStyleSheet(
            f"QLabel#statusPillGlyph {{ color: {_TIER_GLYPH_COLORS[tier]}; }}"
        )
        self.state_label.setText(_TIER_WORDS[tier])

    def set_noun(self, noun: str) -> None:
        self._noun = noun
        if isinstance(self.noun_label, _ElidingNounLabel):
            self.noun_label.set_full_text(noun)
        else:
            self.noun_label.setText(noun)

    def noun(self) -> str:
        """The full noun, before any elision to the row's width."""

        return self._noun

    def tier(self) -> StatusTier:
        return self._tier
