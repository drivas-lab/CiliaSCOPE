"""Brush size option pane: micron spinbox with a live pixel readout.

Shown beneath the tool palette while Brush or Erase is the active tile.
The annotator dials the brush width in micrometres; the pane converts
that physical width to the integer pixel diameter napari paints with,
using the core ``ciliascope.instance_edit.brush_size_px`` conversion at the
current field pixel size. A small readout shows the pixel diameter so
the annotator can see what the physical width maps to.

When no pixel size is known a micron width cannot be expressed in
pixels, so the micron field is disabled and its tooltip names the step
that gives the image a pixel size; the readout shows only the fallback
stroke the brush paints, if there is one. The pane never fabricates a
pixel value.
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ciliascope.instance_edit import brush_size_px
from ciliascope_napari.shared.chrome.dock_input_widgets import DockDoubleSpinBox
from ciliascope_napari.shared.chrome.dock_layout import (
    allow_narrow_width,
    configure_wrapping_label,
)

# Brush width band, chosen so one physical range covers both thin cilia and
# broad nucleus strokes at any pixel size. It corresponds to roughly 1 to 100
# painted pixels at the typical 0.09 µm/px Leica field; the per-pixel-size
# readout tells the annotator where the authored width lands.
_MIN_SIZE_UM = 0.05
_MAX_SIZE_UM = 10.0
# The spinbox starts at the floor of its range; the annotate
# coordinator seeds the persisted per-target width on session start
# before the pane is shown, so this floor is only the transient value
# of a never-shown, never-seeded pane.
_DEFAULT_SIZE_UM = _MIN_SIZE_UM
_STEP_UM = 0.05
_MIN_SPINBOX_WIDTH_PX = 64

# The step that gives the image a pixel size, until the owner of the pane
# names it in its own words.
_DEFAULT_PIXEL_SIZE_REQUIREMENT = "Set the pixel size"


class BrushOptionPane(QWidget):
    """Micron brush-size spinbox with a pixel-diameter readout."""

    size_um_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        allow_narrow_width(self)
        self._pixel_size_um: float | None = None
        self._pixel_size_requirement = _DEFAULT_PIXEL_SIZE_REQUIREMENT
        self._fallback_px: int | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        layout.addWidget(QLabel("Size µm", self))

        self.spinbox = DockDoubleSpinBox(self)
        self.spinbox.setDecimals(2)
        self.spinbox.setSingleStep(_STEP_UM)
        self.spinbox.setMinimum(_MIN_SIZE_UM)
        self.spinbox.setMaximum(_MAX_SIZE_UM)
        self.spinbox.setValue(_DEFAULT_SIZE_UM)
        # The dock-wide narrow-width policy would let the layout collapse
        # the field to nothing under the stretched readout, drawing the two
        # on top of each other; the field keeps its preferred width and a
        # floor that still shows two decimals.
        spinbox_policy = self.spinbox.sizePolicy()
        spinbox_policy.setHorizontalPolicy(QSizePolicy.Preferred)
        self.spinbox.setSizePolicy(spinbox_policy)
        self.spinbox.setMinimumWidth(_MIN_SPINBOX_WIDTH_PX)
        layout.addWidget(self.spinbox, 0)

        self.px_readout = configure_wrapping_label(QLabel(self))
        layout.addWidget(self.px_readout, 1)

        # Build every widget before connecting any signal.
        self.spinbox.valueChanged.connect(self._on_spinbox_changed)
        self._refresh_px_readout()

    # -- Public micron API ------------------------------------------

    @property
    def size_um(self) -> float:
        return float(self.spinbox.value())

    def set_size_um(self, value_um: float) -> None:
        """Set the brush width in micrometres, clamped to the range.

        Emits ``size_um_changed`` when the resulting clamped value
        differs from the spinbox's current value; a no-op set (same
        value) only refreshes the readout so a pixel-size change is
        reflected without a spurious emit.
        """
        clamped = round(max(_MIN_SIZE_UM, min(_MAX_SIZE_UM, float(value_um))), 2)
        if clamped == round(float(self.spinbox.value()), 2):
            # Still refresh the readout in case the pixel size changed
            # without the micron value moving.
            self._refresh_px_readout()
            return
        self.spinbox.setValue(clamped)

    def set_fallback_px(self, fallback_px: int | None) -> None:
        """Adopt the uncalibrated fallback stroke for the active target.

        When no pixel size is known the brush paints this fixed pixel
        default instead of refusing, so the readout reports it rather than
        a blank em dash. The coordinator sets it per target.
        """
        self._fallback_px = None if fallback_px is None else int(fallback_px)
        self._refresh_px_readout()

    def set_pixel_size_um(
        self,
        pixel_size_um: float | None,
        *,
        requirement: str = _DEFAULT_PIXEL_SIZE_REQUIREMENT,
    ) -> None:
        """Adopt the active field pixel size and re-convert the readout.

        The authored micron width does not change; only the pixel
        diameter it maps to does, so a pixel-size change re-renders the
        readout without emitting ``size_um_changed``.

        ``requirement`` is the step that would give the image a pixel
        size, as an imperative (``Set the pixel size``); the disabled field and the
        readout name it while there is none.
        """
        self._pixel_size_requirement = requirement
        if pixel_size_um is None:
            self._pixel_size_um = None
        else:
            value = float(pixel_size_um)
            self._pixel_size_um = value if value > 0 else None
        self._refresh_px_readout()

    def brush_size_px(self) -> int | None:
        """Return the pixel diameter for the current width, or ``None``.

        Returns ``None`` when the pixel size is unknown; the core
        conversion cannot express a micron width in pixels without one,
        and the pane must not fabricate a value.
        """
        if self._pixel_size_um is None:
            return None
        try:
            return brush_size_px(self.size_um, self._pixel_size_um)
        except ValueError:
            return None

    def px_readout_text(self) -> str:
        return self.px_readout.text()

    # -- Internals --------------------------------------------------

    def _on_spinbox_changed(self, _value: float) -> None:
        self._refresh_px_readout()
        self.size_um_changed.emit(self.size_um)

    def _refresh_px_readout(self) -> None:
        px = self.brush_size_px()
        if px is not None:
            self.spinbox.setEnabled(True)
            self.spinbox.setToolTip("")
            self.px_readout.setText(f"= {px} px")
            return
        # Uncalibrated: the micron field cannot be converted to pixels, so
        # it is disabled until a pixel size is set, rather than authoring a
        # width that has no effect on the painted stroke. Its tooltip names
        # the step that enables it; the readout shows the fallback stroke
        # the brush actually paints, and nothing when there is none.
        self.spinbox.setEnabled(False)
        requirement = self._pixel_size_requirement
        self.spinbox.setToolTip(
            f"{requirement} on Load images to size the brush in µm."
        )
        if self._fallback_px is not None:
            self.px_readout.setText(f"{self._fallback_px} px")
            return
        self.px_readout.setText("")
