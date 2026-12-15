"""Settings group for per-role channel display colour and contrast.

Each bound channel display role gets a colour swatch, a reset button,
and a low/high contrast-percentile pair, iterated from
``channel_display_role_markers()`` rather than a fixed role count. Each
control writes the ``UserPreferences`` keys the loader reads
(``channel_marker_colors`` / ``channel_marker_contrast_percentiles``)
through the shared preference-signal path, so a change re-applies to the
live image layers the loader owns. Display tuning belongs to settings
rather than to a per-load annotation step, so it lives here instead of on
the loader channel rows.
"""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QColorDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import PercentilePair, SectionGroup
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.channel_display import bindings as display
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope.preferences.preferences_model import UserPreferences

_LOW_TOOLTIP = (
    "Lower contrast percentile. Pixels at or below this percentile of the "
    "channel's intensity render as black."
)
_HIGH_TOOLTIP = (
    "Upper contrast percentile. Pixels at or above this percentile render "
    "at full brightness."
)


class ChannelDisplayGroup(SectionGroup):
    """Per-role colour + contrast editor that writes user preferences."""

    def __init__(
        self,
        *,
        signals=None,
        load_preferences: Callable[[], UserPreferences],
        update_preferences: Callable[..., UserPreferences],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Channel display",
            "Per-role display colour and contrast applied to image layers at load.",
            parent=parent,
        )
        self._signals = signals
        self._load_preferences = load_preferences
        self._update_preferences = update_preferences
        self._swatch_buttons: dict[str, QPushButton] = {}
        self._reset_buttons: dict[str, QPushButton] = {}
        self._percentile_pairs: dict[str, PercentilePair] = {}
        self._role_labels: dict[str, str] = {}

        layout = self.layout()
        for row_index, (_role_id, label, marker_id) in enumerate(
            display.channel_display_role_markers()
        ):
            self._role_labels[marker_id] = label
            layout.addWidget(self._build_role_row(label, marker_id, row_index))

        if self._signals is not None:
            self._signals.channel_marker_defaults_changed.connect(
                self._on_preference_changed
            )

        self._refresh_all()

    def _build_role_row(
        self, label: str, marker_id: str, row_index: int
    ) -> QWidget:
        row = QWidget(self)
        row_layout = QVBoxLayout(row)
        row_layout.setContentsMargins(0, 6 if row_index else 0, 0, 0)
        row_layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        caption = QLabel(f"{label}:", row)
        caption.setWordWrap(True)
        allow_narrow_width(caption)
        header.addWidget(caption, 1)

        swatch = set_button_role(QPushButton(row), "secondary")
        swatch.setFixedSize(24, 18)
        swatch.setToolTip(f"Pick a colour for the {label.lower()} channel.")
        swatch.clicked.connect(
            lambda _checked=False, m=marker_id: self._open_color_dialog(m)
        )
        self._swatch_buttons[marker_id] = swatch
        header.addWidget(swatch, 0)

        reset = set_button_role(QPushButton("Reset", row), "secondary")
        reset.setMinimumWidth(80)
        reset.setToolTip(f"Reset the {label.lower()} channel colour to its default.")
        reset.clicked.connect(
            lambda _checked=False, m=marker_id: self._reset_color(m)
        )
        self._reset_buttons[marker_id] = reset
        header.addWidget(reset, 0)
        row_layout.addLayout(header)

        pair = PercentilePair(
            low_tooltip=_LOW_TOOLTIP,
            high_tooltip=_HIGH_TOOLTIP,
            parent=row,
        )
        pair.values_changed.connect(
            lambda low, high, m=marker_id: self._on_percentiles_changed(m, low, high)
        )
        self._percentile_pairs[marker_id] = pair
        row_layout.addWidget(pair)

        allow_narrow_width(row)
        return row

    # -- handlers ------------------------------------------------------

    def _open_color_dialog(self, marker_id: str) -> None:
        rgb = display.resolved_marker_color(
            marker_id,
            load_preferences=self._load_preferences,
        )
        if rgb is None:
            return
        initial = QColor(
            int(round(rgb[0] * 255)),
            int(round(rgb[1] * 255)),
            int(round(rgb[2] * 255)),
        )
        label = self._role_labels.get(marker_id, marker_id)
        chosen = QColorDialog.getColor(initial, self, f"Pick {label} channel colour")
        if not chosen.isValid():
            return
        display.set_marker_color(
            marker_id,
            (chosen.redF(), chosen.greenF(), chosen.blueF()),
            load_preferences=self._load_preferences,
            update_preferences=self._update_preferences,
        )
        self._refresh_color(marker_id)

    def _reset_color(self, marker_id: str) -> None:
        display.revert_marker_color(
            marker_id,
            load_preferences=self._load_preferences,
            update_preferences=self._update_preferences,
        )
        self._refresh_color(marker_id)

    def _on_percentiles_changed(self, marker_id: str, low: float, high: float) -> None:
        low = float(low)
        high = float(high)
        if high <= low:
            # Inverted pair: snap the focused spin one step off the other
            # so the persisted pair is never degenerate. The user can
            # then correct the snapped value.
            pair = self._percentile_pairs.get(marker_id)
            if pair is not None and pair.low_spin.hasFocus():
                low = max(0.0, high - 0.1)
            else:
                high = min(100.0, low + 0.1)
            if pair is not None:
                pair.set_values(low, high)
        display.set_marker_contrast_percentiles(
            marker_id,
            low,
            high,
            load_preferences=self._load_preferences,
            update_preferences=self._update_preferences,
        )

    def _on_preference_changed(
        self,
        marker_id: str,
        field_name: str,
        _old: object,
        _new: object,
    ) -> None:
        # Keep this editor in sync when a colour or contrast preference
        # is changed elsewhere (e.g. a reset triggered by another path).
        if field_name == "color":
            self._refresh_color(marker_id)
        elif field_name == "contrast_percentiles":
            self._refresh_percentiles(marker_id)

    # -- refresh -------------------------------------------------------

    def _refresh_all(self) -> None:
        for marker_id in self._swatch_buttons:
            self._refresh_color(marker_id)
            self._refresh_percentiles(marker_id)

    def _refresh_color(self, marker_id: str) -> None:
        swatch = self._swatch_buttons.get(marker_id)
        if swatch is not None:
            rgb = display.resolved_marker_color(
                marker_id,
                load_preferences=self._load_preferences,
            )
            if rgb is not None:
                swatch.setStyleSheet(display.channel_swatch_qss(rgb))
        reset = self._reset_buttons.get(marker_id)
        if reset is not None:
            reset.setEnabled(
                display.has_color_override(
                    marker_id,
                    load_preferences=self._load_preferences,
                )
            )

    def _refresh_percentiles(self, marker_id: str) -> None:
        pair = self._percentile_pairs.get(marker_id)
        if pair is None:
            return
        low, high = display.resolved_marker_contrast_percentiles(
            marker_id,
            load_preferences=self._load_preferences,
        )
        pair.set_values(low, high)
