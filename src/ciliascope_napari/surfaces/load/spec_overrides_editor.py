"""Per-sample spec_overrides editor for the Load images step.

A checkbox toggles ``basal_body_suggestion_disabled`` for the current
sample, turning basal-body review off on it (Masks › Basal bodies
closes). The checkbox is disabled until an image's channels are loaded.

The other override, the channel the cilium model reads, is set by the
Role choice on the Channels rows above, not here.

An edit emits :pyattr:`basal_body_skip_changed` with the new value; the
dock writes it into the open image's overrides and refreshes the
basal-body section.
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


_SKIP_BASAL_BODIES_TOOLTIP = (
    "When checked, basal bodies are not reviewed on this image and Masks › "
    "Basal bodies closes. The run's other images are unchanged."
)

class SpecOverridesEditor(QWidget):
    """Load-tab editor for the basal-body override of the current sample."""

    basal_body_skip_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPESpecOverridesEditor")
        allow_narrow_width(self)

        self._channels: SampleChannels | None = None
        self._suppress_emit = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._group = SectionGroup("Per-image overrides", "", self)
        self._group.setObjectName("CiliaSCOPESpecOverridesGroup")
        layout.addWidget(self._group)
        group_layout = self._group.layout()

        self.basal_body_checkbox = QCheckBox("Skip basal bodies on this image", self._group)
        self.basal_body_checkbox.setObjectName(
            "CiliaSCOPESpecOverridesBasalBodyCheckbox"
        )
        self.basal_body_checkbox.setToolTip(_SKIP_BASAL_BODIES_TOOLTIP)
        self.basal_body_checkbox.toggled.connect(self._on_basal_body_toggled)
        allow_narrow_width(self.basal_body_checkbox)
        group_layout.addWidget(self.basal_body_checkbox)

        self._refresh_enabled_states()

    # ------------------------------------------------------------- public API

    def update_for_sample(
        self,
        *,
        channels: SampleChannels | None,
        spec_overrides: SpecOverrides | None,
    ) -> None:
        """Re-bind the editor to a freshly loaded sample.

        ``channels`` drives the checkbox's enabled state (no image, nothing
        to skip); ``spec_overrides`` gives the value it shows, from a
        package or a default ``SpecOverrides()``.
        """

        self._channels = channels
        overrides = spec_overrides or SpecOverrides()
        self._suppress_emit = True
        try:
            self.basal_body_checkbox.setChecked(overrides.basal_body_suggestion_disabled)
        finally:
            self._suppress_emit = False
        self._refresh_enabled_states()

    # --------------------------------------------------------- internal logic

    def _refresh_enabled_states(self) -> None:
        has_channels = self._channels is not None and len(self._channels) > 0
        self.basal_body_checkbox.setEnabled(has_channels)
        self.basal_body_checkbox.setToolTip(
            _SKIP_BASAL_BODIES_TOOLTIP
            if has_channels
            else "Open an image with channels to skip basal bodies on it."
        )

    def _on_basal_body_toggled(self, checked: bool) -> None:
        if self._suppress_emit:
            return
        self.basal_body_skip_changed.emit(bool(checked))
