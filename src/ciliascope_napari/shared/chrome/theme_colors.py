"""Theme-aware text colors for plugin stylesheets.

napari's ``palette(...)`` Qt-CSS function reads Qt's QPalette, and
napari does not synchronise QPalette's ``Mid`` role with its theme
system; ``palette(mid)`` resolves to Qt's default ``#242424`` regardless
of the active napari theme, which is invisible on dark and dim on light. Plugin
widgets that need a muted text color must instead read the active
theme's color roles directly through this helper and re-apply on theme
change.

The helper does not touch the saturated ``palette(highlight)`` role
that napari's own stylesheet template wires up correctly; widgets that
rely on that role for their selected/active state continue to do so.
"""

from __future__ import annotations

from dataclasses import dataclass

from napari.utils.theme import get_theme
from qtpy.QtCore import QObject, Signal
from qtpy.QtGui import QColor

from ciliascope_napari.shared.chrome import visual_tokens as tokens


@dataclass(frozen=True)
class TextColors:
    """Per-state text colors resolved against a napari theme.

    Each field is a Qt-stylesheet-ready color string. ``foreground`` is
    a full-opacity hex matching the theme's text role; ``muted`` is the
    same color in rgba with reduced alpha so supplemental labels read
    as "less prominent" without dropping below the contrast floor.
    ``background`` matches the dock surface so group-box title labels
    can interrupt the border line without painting a stale light patch
    in dark mode. ``subdued`` is the theme text at a lower alpha still,
    for the value of a disabled field and the label of a disabled button:
    a step dimmer than ``muted`` so the control reads as not editable, and
    still readable. ``placeholder`` is dimmer again, for the hint text of an
    empty field, so a hint never reads like a value someone entered.
    ``body_font_size`` is the theme's body text size as a stylesheet length.
    """

    foreground: str
    muted: str
    background: str
    subdued: str
    placeholder: str
    body_font_size: str


@dataclass(frozen=True)
class BannerColors:
    """Per-theme banner and status-tier colors.

    The warning banner background, the warning/error status text, and the
    success status text are tuned per theme: the light variants read
    against the light dock background, the dark variants against napari's
    dark dock surface. Each field is a Qt-stylesheet-ready color string.
    The saturated banner *border* is theme-independent and lives in
    :mod:`visual_tokens` as ``warning_banner_border``; it is not part of
    this dataclass.
    """

    warning_bg: str
    warning_text: str
    error_text: str
    success_text: str


@dataclass(frozen=True)
class ReviewRowColors:
    """Per-theme fills for review-queue rows and the active selection bar.

    The dark values are the tokens the rows were designed on. The light
    values are translucent tints of the same neutral, so a row still reads
    as a raised card over the light dock without pasting a dark panel
    into it. Each field is a Qt-stylesheet-ready color string.
    """

    background: str
    hover_background: str
    border: str
    text: str
    pill_background: str
    pill_border: str


_KNOWN_THEMES = ("dark", "light")
# Alpha multiplier for the muted text color. 0.85 puts the blended light-theme
# foreground at ~5:1 contrast over the panel inset and ~6.3:1 over the page
# background, clearing the WCAG AA floor of 4.5:1 for body text while keeping a
# perceptible "muted" cue against full-opacity foreground siblings. Lower alphas
# fail that floor on light (0.65 gives ~3.3:1); the dark theme stays far above
# it at every alpha in [0.65, 1.0].
_MUTED_ALPHA = 0.85
# Alpha for disabled field values and disabled button labels. napari paints
# disabled text at about 35% of the text color, which on the dark theme is grey
# on near-black and hard to read. At 0.7 the text blends to about #A9AAAC over
# the dark field (about 7:1) and about #6E6A69 over the light one (about 4:1):
# plainly dimmer than an editable value, and still legible.
_SUBDUED_ALPHA = 0.7
# Alpha for the placeholder of an empty field, per theme. It sits clearly
# below an entered value (full text color) and below a disabled value, so a
# hint such as "Optional" does not read as something typed. Dark: 0.5 blends
# to about #848689 over the dark field, about 4.6:1. Light: the field is
# lighter grey, so 0.62 keeps the hint near 3:1 rather than fading out.
_PLACEHOLDER_ALPHA = {"dark": 0.5, "light": 0.62}


def text_colors_for_theme(theme_name: str) -> TextColors:
    """Resolve text colors for the given theme name.

    Unknown themes fall back to dark, matching napari's default.
    """

    if theme_name not in _KNOWN_THEMES:
        theme_name = "dark"
    theme = get_theme(theme_name)
    foreground_hex = theme.text.as_hex()
    rgb = theme.text.as_rgb_tuple()
    muted_rgba = (
        f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {_MUTED_ALPHA})"
    )
    return TextColors(
        foreground=foreground_hex,
        muted=muted_rgba,
        background=theme.background.as_hex(),
        subdued=f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {_SUBDUED_ALPHA})",
        placeholder=(
            f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {_PLACEHOLDER_ALPHA[theme_name]})"
        ),
        body_font_size=str(theme.font_size),
    )


def foreground_qcolor_for_theme(theme_name: str) -> QColor:
    """Resolve the full-opacity theme text color as a :class:`QColor`.

    Painter widgets that need the theme's plain text tone (not the
    reduced-alpha muted tone) read it here. The workflow sidebar's band
    captions paint with this brighter tone so a band heading anchors the
    eye a clear step above the muted, indented sub-band caption beneath
    it; :func:`muted_qcolor_for_theme` stays the subordinate tone.
    """

    if theme_name not in _KNOWN_THEMES:
        theme_name = "dark"
    rgb = get_theme(theme_name).text.as_rgb_tuple()
    return QColor(rgb[0], rgb[1], rgb[2])


def muted_qcolor_for_theme(theme_name: str) -> QColor:
    """Resolve the muted text color as a :class:`QColor` for painter widgets.

    :func:`text_colors_for_theme` returns Qt-stylesheet strings for widgets
    styled through QSS. Custom-painted widgets paint with a ``QColor`` and
    cannot read a napari theme through the palette, because napari themes via a
    Qt stylesheet and leaves ``QPalette``'s text roles at Qt's theme-blind
    defaults. This returns the same muted color those widgets need: the active
    theme's text role at :data:`_MUTED_ALPHA` opacity.
    """

    if theme_name not in _KNOWN_THEMES:
        theme_name = "dark"
    rgb = get_theme(theme_name).text.as_rgb_tuple()
    color = QColor(rgb[0], rgb[1], rgb[2])
    color.setAlphaF(_MUTED_ALPHA)
    return color


def banner_colors_for_theme(theme_name: str) -> BannerColors:
    """Resolve banner and status-tier colors for the given theme name.

    Unknown themes fall back to dark, matching napari's default and the
    plugin's authoritative theme.
    """

    if theme_name == "light":
        return BannerColors(
            warning_bg=tokens.warning_banner_bg,
            warning_text=tokens.warning_banner_text,
            error_text=tokens.error_text,
            success_text=tokens.success_text,
        )
    return BannerColors(
        warning_bg=tokens.warning_banner_bg_dark,
        warning_text=tokens.warning_banner_text_dark,
        error_text=tokens.error_text_dark,
        success_text=tokens.success_text_dark,
    )


def review_row_colors_for_theme(theme_name: str) -> ReviewRowColors:
    """Resolve review-row fills for the given theme name.

    Unknown themes fall back to dark, matching napari's default.
    """

    if theme_name == "light":
        return ReviewRowColors(
            background="rgba(106, 115, 128, 0.12)",
            hover_background="rgba(106, 115, 128, 0.20)",
            border="rgba(106, 115, 128, 0.45)",
            text=text_colors_for_theme("light").foreground,
            pill_background="rgba(106, 115, 128, 0.16)",
            pill_border="rgba(106, 115, 128, 0.55)",
        )
    return ReviewRowColors(
        background=tokens.review_queue_row_background,
        hover_background=tokens.review_queue_row_hover_background,
        border=tokens.review_queue_row_border,
        text=tokens.review_queue_text,
        pill_background=tokens.review_queue_state_pill_background,
        pill_border=tokens.review_queue_state_pill_border,
    )


class ThemeColorBroker(QObject):
    """Watch a napari viewer's theme and emit on change.

    Widgets connect their stylesheet-reapply slot to ``theme_changed``.
    ``colors`` is a convenience accessor for the current theme's
    :class:`TextColors`.
    """

    theme_changed = Signal(str)

    def __init__(self, viewer, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._viewer = viewer
        self._current = viewer.theme
        viewer.events.theme.connect(self._on_theme_event)

    @property
    def current_theme(self) -> str:
        return self._current

    @property
    def colors(self) -> TextColors:
        return text_colors_for_theme(self._current)

    @property
    def review_rows(self) -> ReviewRowColors:
        return review_row_colors_for_theme(self._current)

    def _on_theme_event(self, event) -> None:
        # napari's stable contract is to set ``event.value`` to the new
        # theme name. When the event arrives without that field (older
        # napari builds, or a synthetic emit during install), fall
        # back to re-reading the viewer's ``theme`` attribute so the
        # broker still resolves the active theme rather than no-op-ing
        # on a stale cached value.
        candidate = getattr(event, "value", None)
        new_theme = candidate if candidate else getattr(
            self._viewer, "theme", self._current
        )
        if new_theme == self._current:
            return
        self._current = new_theme
        self.theme_changed.emit(new_theme)
