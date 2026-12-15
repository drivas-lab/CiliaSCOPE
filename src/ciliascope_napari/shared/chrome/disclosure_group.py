"""Collapsible dock section group atom."""

from __future__ import annotations

from qtpy.QtCore import QEvent
from qtpy.QtWidgets import QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.section_group_base import SectionGroupBase


class _DisclosureContent(QWidget):
    """The body of a disclosure group, enabled whenever the group is.

    A checkable group box disables its children while unchecked. Collapsing
    hides the body, which is all the collapse means; a control inside must
    keep reporting its own enabled state so a caller reading readiness
    through it is not misled by the fold. The body re-asserts itself on
    every such disable; a disable inherited from a disabled group stays.
    """

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() != QEvent.Type.EnabledChange or self.isEnabled():
            return
        parent = self.parentWidget()
        if parent is not None and parent.isEnabled():
            self.setEnabled(True)


class DisclosureGroup(SectionGroupBase):
    """Checkable section group whose title carries a disclosure marker."""

    def __init__(
        self,
        title: str,
        tooltip: str,
        *,
        checked: bool = True,
        inner: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(tooltip, parent, inner=inner)
        self._base_title = title
        self._title_note = ""
        self.setProperty("ciliascope_disclosure", True)
        self.setCheckable(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, tokens.section_body_top_gap_px, 0, 0)
        outer.setSpacing(tokens.field_gap_px)
        self._outer_layout = outer
        self.content_widget = _DisclosureContent(self)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(tokens.control_gap_px)
        outer.addWidget(self.content_widget)

        self.toggled.connect(self._sync_checked_state)
        self.setChecked(bool(checked))
        self._sync_checked_state(bool(checked))

    def _sync_checked_state(self, checked: bool) -> None:
        self.content_widget.setVisible(bool(checked))
        # A folded group hugs its title row instead of framing an empty body.
        self._outer_layout.setContentsMargins(
            0, tokens.section_body_top_gap_px if checked else 0, 0, 0
        )
        # The section padding that frames an open body would otherwise leave
        # an empty band under the title; the dock stylesheet drops it while
        # this property is set.
        self.setProperty("ciliascope_folded", not checked)
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self._update_title()

    def set_title_note(self, note: str) -> None:
        """Show ``note`` after the title ("Parent links · 2 to review"); empty removes it.

        A folded group shows nothing but its title, so a count the user needs
        before deciding to open the group goes here.
        """

        self._title_note = note
        self._update_title()

    def _update_title(self) -> None:
        marker = "▼" if self.isChecked() else "▶"
        title = self._base_title
        if self._title_note:
            title = f"{title} · {self._title_note}"
        self.setTitle(f"{marker} {title}")
