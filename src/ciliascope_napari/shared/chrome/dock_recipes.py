"""Semantic layout recipes for dock sections.

Where :mod:`dock_layout` and the section-group atoms declare individual
widgets, these recipes declare two recurring *compositions* a dock
section reaches for: a column of bordered sections and a stack of action
buttons. Each reads the shared token scale, so every surface spaces that
composition identically instead of re-picking pixels.

Both recipes release the narrow-dock width floor on the children they
build, so a section composed from them never forces the scroll area
wider than the viewport.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


def section_stack(
    sections: Sequence[QWidget],
    *,
    parent: QWidget | None = None,
) -> QWidget:
    """Return a content widget holding a column of top-level sections.

    The sections sit at the section-stack gap with the dock's outer
    content margins, and a trailing stretch keeps them top-aligned when
    the tab is taller than the content. Add the returned widget straight
    into the section's own layout: the dock shell already wraps every
    workflow tab in one scroll area, so a section must not nest a second
    ``QScrollArea`` of its own, because the inner one collapses to its small
    default height and shrinks the surface.
    """

    content = QWidget(parent)
    allow_narrow_width(content)
    column = QVBoxLayout(content)
    column.setContentsMargins(
        tokens.dock_content_margin_h_px,
        tokens.dock_content_margin_v_px,
        tokens.dock_content_margin_h_px,
        tokens.dock_content_margin_v_px,
    )
    column.setSpacing(tokens.section_stack_gap_px)
    for section in sections:
        column.addWidget(section)
    column.addStretch(1)
    return content


def action_stack(buttons: Iterable[QPushButton]) -> QVBoxLayout:
    """Return a vertical stack of action buttons at the control gap.

    Buttons stack rather than sit side by side so a long verb-led label
    keeps its full text at the dock width floor instead of clipping.
    """

    layout = QVBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(tokens.control_gap_px)
    for button in buttons:
        allow_narrow_width(button)
        layout.addWidget(button)
    return layout
