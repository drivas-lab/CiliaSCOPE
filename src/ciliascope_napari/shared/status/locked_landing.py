"""A stage container that flips between a locked page and real content.

A gated workflow stage keeps a selectable, keyboard-reachable sidebar row; the
page it opens shows either a one-line reason and a call-to-action that routes to
the enabling stage, or the stage's real content once its precondition is met.
This is the body-level companion to the sidebar's locked row state.
"""
from __future__ import annotations

from collections.abc import Callable

from qtpy.QtWidgets import QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner


class LockedLanding(QWidget):
    def __init__(
        self,
        *,
        content: QWidget,
        title: str,
        reason: str,
        cta_label: str,
        cta_target_key: str,
        on_cta: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._content = content
        self._cta_target_key = cta_target_key
        self._on_cta = on_cta

        self.cta_button = QPushButton(cta_label, self)
        set_button_role(self.cta_button, "primary")
        self.cta_button.clicked.connect(self._emit_cta)

        self.banner = EmptyStateBanner(title, reason, (self.cta_button,), parent=self)

        # The banner sits at the top of the page, where every other page's
        # content starts. Added straight into the stack it would be stretched
        # to the full tab height and its word-wrapped labels would drift
        # apart; a stretch below keeps the title, reason, and call-to-action
        # together at the banner's natural height.
        locked_page = QWidget(self)
        locked_layout = QVBoxLayout(locked_page)
        locked_layout.setContentsMargins(0, 0, 0, 0)
        locked_layout.addWidget(self.banner)
        locked_layout.addStretch(1)

        self._stack = QStackedWidget(self)
        self._stack.addWidget(locked_page)   # index 0: locked page
        self._stack.addWidget(self._content)  # index 1: real content
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._stack)
        self._stack.setCurrentIndex(0)

    def _emit_cta(self) -> None:
        self._on_cta(self._cta_target_key)

    def set_locked(self, reason: str) -> None:
        self.banner.set_reason(reason)
        self._stack.setCurrentIndex(0)

    def set_unlocked(self) -> None:
        self._stack.setCurrentIndex(1)

    def is_locked(self) -> bool:
        return self._stack.currentIndex() == 0

    def current_widget_is_content(self) -> bool:
        return self._stack.currentWidget() is self._content
