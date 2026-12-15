"""Compact non-modal warning label for the "warning" verdict tier.

The dispatcher returns ``verdict="warning"`` when at least one pair of
on-disk pixel-size sources disagrees by more than their parsed
precision but exactly one source has the tightest parsed precision
among the disagreeing subset. The dispatcher picks that source as
``resolved`` and records the largest observed gap in
``drift_warning_absolute_um_per_px``. This widget surfaces the state
without blocking the load: a short warning label appears below the
pixel-size field, and the tooltip carries the resolved source, largest
gap, and per-source values for users who want to inspect the provenance.

The widget is rendered inside the loader section's
``pixel_size_drift_warning_container``; the loader's
``_summon_pixel_size_drift_warning_row`` builds it from the
dispatcher's :class:`PixelSizeProbeResult`. Construction is one-shot;
state changes (a re-probe, a user edit) tear the row down and re-
summon a fresh one against the new probe result.
"""

from __future__ import annotations

from dataclasses import dataclass

from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_states,
    pixel_size_value_text,
)
from ciliascope_napari.shared.chrome.dock_stylesheet import set_status_tier

# Non-printing typographic glue used to keep the value glued to its
# unit and to prevent Qt's word-wrap from splitting ``µm/px`` at the
# slash. `` `` is the no-break space (visible width like a
# regular space); ``⁠`` is the WORD JOINER (zero-width). Using
# escape sequences keeps the source-text intent visible even when
# editors render the codepoints inline.
_NBSP = " "
_WJ = "⁠"
_UNIT_UM_PER_PX = f"{_NBSP}µm{_WJ}/{_WJ}px"


@dataclass(frozen=True)
class CrossSourceDriftProbe:
    """One probe's display record for the warning tooltip.

    ``source`` is the wire-format source string (e.g.
    ``"tiff_metadata_baseline"``, ``"leica_xml"``).
    ``display_label`` is the UI-rendered prose the loader surface shows for
    that source. ``pixel_size_um`` is the probe's decoded value;
    ``encoding_precision_um_per_px`` is
    the parsed-precision half-unit the dispatcher used as that
    probe's per-pair tolerance contribution.
    """

    source: str
    display_label: str
    pixel_size_um: float
    encoding_precision_um_per_px: float


class CrossSourceDriftWarningRow(QWidget):
    """Inline non-modal warning row."""

    def __init__(
        self,
        *,
        resolved_source_label: str,
        resolved_pixel_size_um: float,
        drift_um_per_px: float,
        probes: tuple[CrossSourceDriftProbe, ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        # The constructor inputs are also exposed as instance
        # attributes so a behavioral test can read the values the row
        # was built with without reaching into the rendered label.
        self.resolved_source_label = resolved_source_label
        self.resolved_pixel_size_um = float(resolved_pixel_size_um)
        self.drift_um_per_px = float(drift_um_per_px)
        self.probes = tuple(probes)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.summary_label = QLabel(self._summary_text(), self)
        self.summary_label.setProperty("ciliascope_text_role", "helper")
        self.summary_label.setToolTip(
            f"Resolved: {resolved_source_label} = "
            f"{pixel_size_value_text(resolved_pixel_size_um)}{_UNIT_UM_PER_PX}; "
            f"largest gap {drift_um_per_px:.4g}{_UNIT_UM_PER_PX}. "
            f"Sources: {self._probe_tooltip_text()}."
        )
        set_status_tier(self.summary_label, "warning")
        self.summary_label.setWordWrap(True)
        outer.addWidget(self.summary_label)

    def _summary_text(self) -> str:
        """The source furthest from the value in use, its value, and the value in use."""

        resolved = (
            f"{pixel_size_value_text(self.resolved_pixel_size_um)}{_UNIT_UM_PER_PX}"
        )
        if not self.probes:
            return f"Using {resolved} from {self.resolved_source_label}."
        furthest = max(
            self.probes,
            key=lambda probe: abs(probe.pixel_size_um - self.resolved_pixel_size_um),
        )
        states = pixel_size_source_states(furthest.source)
        return (
            f"{states[:1].upper()}{states[1:]} "
            f"{pixel_size_value_text(furthest.pixel_size_um)}{_UNIT_UM_PER_PX}; "
            f"using {resolved} from {self.resolved_source_label}."
        )

    def _probe_tooltip_text(self) -> str:
        return "; ".join(
            (
                f"{probe.display_label} ({probe.source}) "
                f"{pixel_size_value_text(probe.pixel_size_um)}{_UNIT_UM_PER_PX}, "
                f"precision ±{probe.encoding_precision_um_per_px:.2e}"
            )
            for probe in self.probes
        )
