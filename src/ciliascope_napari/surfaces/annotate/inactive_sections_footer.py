"""Masks footer listing the parts of Masks this image cannot use.

The widget consumes :func:`resolve_inactive_sections` and renders one
row per hidden section: the section's name and what brings it back. When every section is available the
footer hides itself entirely so the active workflow surface is not
diluted with empty-state noise.
"""

from __future__ import annotations

from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_status_tier
from ciliascope_napari.surfaces.annotate.inactive_sections import (
    InactiveSection,
    resolve_inactive_sections,
)


class InactiveSectionsFooter(QWidget):
    """Masks footer for sections hidden on the current sample."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEInactiveSectionsFooter")
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._group = SectionGroup(
            # A group box cannot be narrower than its title, so the title is
            # kept short enough for the dock's narrowest width.
            "Not available here",
            "",
            self,
        )
        self._group.setObjectName("CiliaSCOPEInactiveSectionsGroup")
        layout.addWidget(self._group)

        self._group_layout = self._group.layout()
        self._reason_labels: list[QLabel] = []
        self.setVisible(False)

    def update_for_sample(
        self,
        *,
        channels: SampleChannels | None,
        spec_overrides: SpecOverrides | None,
        has_cilium_objects: bool | None = None,
    ) -> None:
        """Re-render the footer for the current image's channels and masks."""

        entries = resolve_inactive_sections(
            channels,
            spec_overrides,
            has_cilium_objects=has_cilium_objects,
        )
        self._render_entries(entries)

    def _render_entries(self, entries: tuple[InactiveSection, ...]) -> None:
        # Tear down prior labels.
        for label in self._reason_labels:
            # ``deleteLater`` keeps the widget paintable until Qt drains
            # deferred deletes. Hide it synchronously so a rapid image switch
            # cannot draw the previous reason through the rebuilt group title.
            label.hide()
            self._group_layout.removeWidget(label)
            label.deleteLater()
        self._reason_labels = []

        if not entries:
            self.setVisible(False)
            return

        for entry in entries:
            label = QLabel(f"{entry.title}: {entry.reason}", self._group)
            label.setObjectName(f"CiliaSCOPEInactiveSectionLabel_{entry.name}")
            label.setWordWrap(True)
            allow_narrow_width(label)
            set_status_tier(label, "neutral")
            self._group_layout.addWidget(label)
            # Children created after a visible parent are not guaranteed to
            # become visible until another event-loop turn. The footer refresh
            # is synchronous, so make the replacement row paintable now.
            label.show()
            self._reason_labels.append(label)
        self.setVisible(True)

    @property
    def reason_labels(self) -> tuple[QLabel, ...]:
        return tuple(self._reason_labels)
