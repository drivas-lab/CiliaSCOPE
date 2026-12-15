"""Shared empty-precondition banner for dock sections."""

from __future__ import annotations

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
from ciliascope_napari.shared.copy.copy_guard import guard_brief


class EmptyStateBanner(QFrame):
    """Title, reason, and next-step buttons for an empty dock section.

    ``ctas`` may be empty when the next step lives elsewhere (another
    tab, the header switcher). ``bordered=False`` drops the frame and
    fill: paired with a section whose own border is dropped while it is
    empty, the whole section reads as empty rather than holding an empty
    box, and the reason renders in the muted idle status tier.
    """

    def __init__(
        self,
        title: str,
        reason: str,
        ctas: tuple[QPushButton, ...] = (),
        *,
        bordered: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("emptyStateBanner")
        if bordered:
            self.setStyleSheet(
                f"QFrame#emptyStateBanner {{ background: {tokens.empty_state_banner_bg}; "
                f"border: 1px solid {tokens.empty_state_banner_border}; "
                f"padding: {tokens.control_gap_px}px; }}"
            )
        else:
            self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        vertical_margin = 0 if bordered else tokens.control_gap_px
        layout.setContentsMargins(0, vertical_margin, 0, vertical_margin)
        layout.setSpacing(tokens.control_gap_px)

        self.title_label = QLabel(title, self)
        self.title_label.setObjectName("emptyStateBannerTitle")
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet(
            f"QLabel#emptyStateBannerTitle {{"
            f" font-size: {tokens.section_header_font_size_px}px;"
            f" font-weight: {tokens.section_header_font_weight};"
            f" }}"
        )
        allow_narrow_width(self.title_label)
        layout.addWidget(self.title_label)

        self._default_reason = reason
        shown, truncated = guard_brief(reason)
        self.reason_label = QLabel(shown, self)
        self.reason_label.setObjectName("emptyStateBannerReason")
        self.reason_label.setWordWrap(True)
        self.reason_label.setToolTip(reason if truncated else "")
        if not bordered:
            self.reason_label.setProperty("ciliascope_status_tier", "idle")
        allow_narrow_width(self.reason_label)
        layout.addWidget(self.reason_label)

        # CTA buttons stack vertically so long labels (eg.
        # "Annotate from scratch") keep their full text at narrow dock
        # widths. A side-by-side row would force Qt to mid-clip the
        # secondary CTA without an ellipsis affordance.
        self._cta_row = QVBoxLayout()
        self._cta_row.setSpacing(4)
        self.cta_buttons = tuple(ctas)
        for button in self.cta_buttons:
            button.setParent(self)
            allow_narrow_width(button)
            self._cta_row.addWidget(button)
        layout.addLayout(self._cta_row)

    def set_reason(self, text: str | None) -> None:
        """Replace the reason text with ``text`` or restore the default.

        Passing ``None`` reverts to the reason text the banner was
        constructed with so callers can swap in a state-specific
        message and later swap back without remembering the original.
        """

        full = self._default_reason if text is None else text
        shown, truncated = guard_brief(full)
        self.reason_label.setText(shown)
        self.reason_label.setToolTip(full if truncated else "")
