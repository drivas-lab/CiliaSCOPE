"""Top-level dock section group atom."""

from __future__ import annotations

from qtpy.QtWidgets import QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.section_group_base import SectionGroupBase


class SectionGroup(SectionGroupBase):
    """Styled dock section; ``tooltip`` may be empty when the title says it all."""

    def __init__(
        self,
        title: str,
        tooltip: str,
        parent: QWidget | None = None,
        *,
        inner: bool = False,
    ) -> None:
        super().__init__(tooltip, parent, title=title, inner=inner)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, tokens.section_body_top_gap_px, 0, 0)
        layout.setSpacing(tokens.field_gap_px)
