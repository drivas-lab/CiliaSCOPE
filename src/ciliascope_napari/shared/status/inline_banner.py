"""Shared inline banner for dock warnings and blocked states."""

from __future__ import annotations

from qtpy.QtWidgets import (
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_banner_tier,
    set_status_tier,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, zero_margins
from ciliascope_napari.shared.copy.copy_guard import guard_brief

BannerDirection = str


class InlineBanner(QFrame):
    """A property-styled banner strip with optional helper/actions.

    ``tier`` selects the frame treatment: ``"warning"`` is the refusal or
    blocked strip (red border, warning-tinted fill); ``"neutral"`` is a
    quiet informational strip that borrows the section-group border with
    no alarm color. The message text follows the frame tier.
    """

    def __init__(
        self,
        text: str = "",
        *,
        parent: QWidget | None = None,
        direction: BannerDirection = "vertical",
        tier: str = "warning",
    ) -> None:
        super().__init__(parent)
        if direction not in {"vertical", "horizontal"}:
            raise ValueError(f"unknown banner direction {direction!r}")
        set_banner_tier(self, tier)
        self._tier = tier
        # Each banner frame tier shares its name with a status-text tier,
        # so the message text follows the frame.
        self._text_tier = tier
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        layout_class = QHBoxLayout if direction == "horizontal" else QVBoxLayout
        self._layout = layout_class(self)
        zero_margins(self._layout)
        self._layout.setSpacing(tokens.control_gap_px)

        shown, truncated = guard_brief(text)
        self.message_label = set_status_tier(QLabel(shown, self), self._text_tier)
        self.message_label.setToolTip(text if truncated else "")
        self.message_label.setWordWrap(True)
        allow_narrow_width(self.message_label)
        self._layout.addWidget(
            self.message_label,
            1 if direction == "horizontal" else 0,
        )

    def text(self) -> str:
        """Return the banner's primary message text."""

        return self.message_label.text()

    def setText(self, text: str) -> None:
        """Set the banner's primary message text, clamped to brief copy."""

        shown, truncated = guard_brief(text)
        self.message_label.setText(shown)
        self.message_label.setToolTip(text if truncated else "")

    def add_widget(self, widget: QWidget, *, stretch: int = 0) -> None:
        """Append a child widget to the banner layout."""

        widget.setParent(self)
        allow_narrow_width(widget)
        self._layout.addWidget(widget, stretch)

    def add_layout(self, layout: QBoxLayout, *, stretch: int = 0) -> None:
        """Append an action row or other child layout."""

        zero_margins(layout)
        self._layout.addLayout(layout, stretch)

    def add_helper_label(self, text: str = "") -> QLabel:
        """Append a smaller helper label under the primary message."""

        shown, truncated = guard_brief(text)
        label = set_status_tier(QLabel(shown, self), self._text_tier)
        label.setToolTip(text if truncated else "")
        label.setProperty("ciliascope_text_role", "helper")
        label.setWordWrap(True)
        allow_narrow_width(label)
        self._layout.addWidget(label)
        return label
