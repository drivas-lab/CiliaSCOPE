"""Bordered hint strip that wraps gating copy above a disabled CTA.

`HintCard` renders the ``QFrame[role="hint"]`` stylesheet rule. It is
the reusable primitive for any tab that needs to explain why a control
is disabled, such as Find objects saying that nuclei must be found
before cilia can be.

The card accepts arbitrary child widgets through ``add_widget`` so a
caller can compose a single-line ``QLabel``, a multi-line ``QLabel``
plus a small action, or the keyboard cheatsheet on the Masks.
The hint sits above the gated control; "cause then effect" reading
order is enforced by the caller's layout, not the card itself.
"""

from __future__ import annotations

from qtpy.QtWidgets import (
    QFrame,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import set_hint_role
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.copy.copy_guard import guard_brief


class HintCard(QFrame):
    """A `QFrame[role="hint"]` with an internal vertical layout."""

    def __init__(
        self,
        text: str | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("hintCard")
        set_hint_role(self)
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(tokens.control_gap_px)

        self.text_label: QLabel | None = None
        if text is not None:
            shown, truncated = guard_brief(text)
            self.text_label = QLabel(shown, self)
            self.text_label.setObjectName("hintCardText")
            self.text_label.setWordWrap(True)
            self.text_label.setToolTip(text if truncated else "")
            allow_narrow_width(self.text_label)
            self._layout.addWidget(self.text_label)

    def add_widget(self, widget: QWidget) -> None:
        """Append a child widget to the card's internal vertical layout."""

        widget.setParent(self)
        allow_narrow_width(widget)
        self._layout.addWidget(widget)

    def set_text(self, text: str) -> None:
        """Replace or create the leading text label, clamped to brief copy."""

        shown, truncated = guard_brief(text)
        if self.text_label is None:
            self.text_label = QLabel(shown, self)
            self.text_label.setObjectName("hintCardText")
            self.text_label.setWordWrap(True)
            allow_narrow_width(self.text_label)
            self._layout.insertWidget(0, self.text_label)
        else:
            self.text_label.setText(shown)
        self.text_label.setToolTip(text if truncated else "")
