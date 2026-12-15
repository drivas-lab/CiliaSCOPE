"""Shared construction base for dock section-group atoms.

`SectionGroup` (a plain titled section) and `DisclosureGroup` (a
checkable section with a disclosure marker) share the same chrome: an
optional tooltip, the top-level or inner section styling,
and the narrow-dock width release. Housing that shared shape here keeps
a change to the section chrome a single edit rather than two edits that
must stay in sync.

The base owns construction only. Each subclass adds its own layout:
`SectionGroup` a single content column, `DisclosureGroup` a togglable
content widget. Those layouts differ, and reading their spacing
from the shared token scale is the subclass's responsibility.
"""

from __future__ import annotations

from qtpy.QtWidgets import QGroupBox, QWidget

from ciliascope_napari.shared.chrome.dock_stylesheet import (
    style_inner_section,
    style_section_group,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


class SectionGroupBase(QGroupBox):
    """A styled dock QGroupBox with an optional tooltip and narrow width.

    ``tooltip`` is for what the title cannot say; pass an empty string when
    the title says it, rather than a sentence that repeats the title.

    Pass ``title`` when the group carries a static title (the plain
    section case); leave it ``None`` when the subclass renders the title
    itself (the disclosure case, whose title carries a live marker and
    counter). ``inner`` selects the borderless sub-section caption
    styling instead of the top-level bordered box.
    """

    def __init__(
        self,
        tooltip: str,
        parent: QWidget | None = None,
        *,
        title: str | None = None,
        inner: bool = False,
    ) -> None:
        if title is None:
            super().__init__(parent)
        else:
            super().__init__(title, parent)
        if inner:
            style_inner_section(self)
        else:
            style_section_group(self)
        if tooltip:
            self.setToolTip(tooltip)
        allow_narrow_width(self)
