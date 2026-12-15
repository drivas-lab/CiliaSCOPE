"""Single-source-of-truth visual tokens for the annotator UI.

Every section that draws on the napari canvas or shared dock chrome reads
colors and recurring geometry from this module by name. No hardcoded
color literals belong in section modules; the test suite scans
`surfaces/` to keep that promise from silently rotting as new color
choices accumulate.

Canvas tokens are float RGBA in the unit interval, the form napari point
and shape layers consume directly. Qt chrome tokens are stylesheet-ready
strings or integer pixel values.
"""

from __future__ import annotations

from typing import Any

from ciliascope.knowledge.marker_display import _normalise_rgb, lut_id_for_marker
from ciliascope.knowledge.markers import MarkerLibrary, bundled_marker_library

CanvasColor = str | tuple[float, float, float, float]

badge_in_progress_color = "#2F80ED"
badge_blocked_color = "#E63946"
warning_red_orange = badge_blocked_color
# Banner and status-tier colors come in light and dark variants. The
# light variants are tuned for the light dock background (#efebe9); the
# dark variants for napari's dark dock surface (~#262930), which is the
# plugin's authoritative theme. ``banner_colors_for_theme`` in
# ``theme_colors`` selects between them; the saturated border
# ``warning_red_orange`` (#E63946) is a refusal red that reads on both
# themes and is shared, not per-theme.
warning_banner_bg = "#FDECEE"
warning_banner_text = "#A61B2A"
warning_banner_border = warning_red_orange
error_text = "#A61B2A"
success_text = "#2E7D32"
# On the dark dock and the maroon banner, both error and success text
# should meet the WCAG AA contrast ratio of at least 4.5:1.
# Banner text is paler than the error text (about 9.8:1 on the maroon fill
# against 6.7:1 for the error red), because a saturated pink on maroon reads
# as low contrast over a paragraph even where the ratio passes.
warning_banner_bg_dark = "#45252A"
warning_banner_text_dark = "#F8D3D7"
error_text_dark = "#F2A0A8"
success_text_dark = "#7FC8A0"
empty_state_banner_bg = "transparent"
primary_button_bg = "#2A9D8F"
primary_button_fg = "#FFFFFF"
# Press / hover variants, so mouse-down on a dock button gives visible
# feedback that the click registered. The primary fill darkens by ~25% on
# press and lightens by ~7% on hover; the outlined roles take a transparent
# tint and a fully filled active state. Each value is anchored to the resting
# tone above; do not introduce new hex without updating the resting tone too.
primary_button_hover_bg = "#33B3A3"
primary_button_pressed_bg = "#1F786E"
secondary_button_hover_bg = "rgba(106, 115, 128, 0.18)"
secondary_button_pressed_bg = "#6A7380"
secondary_button_pressed_fg = "#FFFFFF"
destructive_button_hover_bg = "rgba(230, 57, 70, 0.18)"
destructive_button_pressed_bg = "#E63946"
destructive_button_pressed_fg = "#FFFFFF"
secondary_button_outline = "#6A7380"
destructive_button_outline = warning_red_orange
disabled_button_ghost = "#7A8491"
button_focus_outline = "#9FE7DD"
section_header_text = "#F2F5F8"
section_header_font_size_px = 14
section_header_font_weight = 700
# The run's name in the header above the rail: a step above the 12 px body
# text and the section headers, since it names what everything below acts on.
run_name_font_size_px = 16
run_name_font_weight = 600

# Muted caption/hint labels below a control (tool descriptions, edit-bar
# status, inline guidance). One size governs them so the smallest text in
# the dock stays consistent and adjustable in one place. 11 px is one step
# below the 12 px body text: at 9 to 10 px, muted text on napari's dark dock
# was too small to read at a glance.
hint_font_size_px = 11

# Shared Qt spacing scale. Component-specific geometry (painted sidebar
# row heights, swatch dimensions, table widths) stays with the component;
# these values are for recurring layout relationships across dock
# sections.
dense_row_gap_px = 2
micro_gap_px = 3
control_gap_px = 4
field_gap_px = 6
related_group_gap_px = 8
workflow_sidebar_content_gap_px = 10
section_stack_gap_px = 14

# Gap between a section's integrated title and its first control, applied
# as the top margin of a section body's layout (the horizontal and bottom
# insets come from the QGroupBox stylesheet padding, so the body layout
# leaves them at zero). One value keeps every section's title-to-content
# gap identical whether the section is built from the atom or a recipe.
section_body_top_gap_px = control_gap_px

# Outer margins of the scrollable section column inside a dock tab. The
# horizontal inset keeps the leftmost section border off the scroll edge;
# the vertical inset gives the first and last sections breathing room from
# the tab strip and the footer.
dock_content_margin_h_px = workflow_sidebar_content_gap_px
dock_content_margin_v_px = related_group_gap_px

# Shared Qt chrome geometry for the dock stylesheet.
button_radius_px = 4
button_padding_vertical_px = control_gap_px
button_padding_horizontal_px = related_group_gap_px
checkbox_indicator_size_px = 13
checkbox_indicator_radius_px = 2
compact_action_button_font_size_px = 11
section_title_left_px = related_group_gap_px
section_title_top_px = micro_gap_px
section_title_padding_vertical_px = 0
section_title_padding_horizontal_px = field_gap_px
section_group_margin_top_px = 13
section_group_padding_top_px = 15
section_group_padding_horizontal_px = related_group_gap_px
section_group_padding_bottom_px = workflow_sidebar_content_gap_px
hint_card_padding_vertical_px = field_gap_px
hint_card_padding_horizontal_px = related_group_gap_px
input_invalid_radius_px = 3
input_invalid_padding_vertical_px = dense_row_gap_px
input_invalid_padding_horizontal_px = control_gap_px

# Section group chrome. Every populated top-level section in the
# Workbench dock renders inside a QGroupBox with a 1 px
# border at this radius. Empty/unpopulated sections render borderless.
# The border color reuses the secondary-button outline so the dock's
# muted-mid-tone vocabulary stays a single value. It also avoids
# Qt Fusion's near-black ``palette(mid)`` fallback, which disappears
# against napari's dark theme.
section_group_border = secondary_button_outline
section_group_radius_px = 4
section_group_title_background = "#262930"
empty_state_banner_border = section_group_border

# Sub-section captions label a sub-grouping inside a single bordered
# QGroupBox without drawing their own border. They sit one rank below
# the top-level section header: a smaller pixel size, a medium weight
# rather than the header's bold, and a muted text color. The dock
# stylesheet's QLabel[subsection_caption="true"] rule and the inner-
# section title override both resolve to these tokens.
subsection_caption_color = "#B0B6BD"
subsection_caption_font_size_px = 11
subsection_caption_font_weight = 500

# Uppercase band captions in the workflow sidebar (CURRENT IMAGE /
# BATCH RUNS / MODEL TRAINING / WORKSPACE). These are the sidebar's
# top-level organizing anchors, so they read in the theme's full-opacity text
# tone (not the muted tone), bold, and letter-spaced. Drawn brighter than
# QPalette.Mid, which napari does not sync on dark.
band_caption_font_size_px = 9
band_caption_font_weight = 700
band_caption_letter_spacing_px = 0.8
band_caption_top_gap_px = 12
band_caption_bottom_gap_px = 3

# Intra-band sub-captions are available for rare local groupings, but the live
# workflow rail favors task-oriented band captions over nested labels. A
# sub-caption reads a clear rank below the band caption above it: muted theme
# text tone rather than the band's full brightness, lighter weight, and no
# tracking.
sub_band_caption_font_size_px = 9
sub_band_caption_font_weight = 500
sub_band_caption_letter_spacing_px = 0.0
sub_band_caption_indent_px = 0

# Provenance suffixes ((entered) / (saved) / (from file)) sit beside their
# field label as muted right-aligned text. A value read from the filename
# is the unmarked default; only departures from it are suffixed. Smaller
# and dimmer than the field label so the field's value remains the visual
# lead, but the provenance is legible at a glance. The alpha is calibrated
# against dark theme; light theme inherits via the muted-text palette role.
provenance_suffix_color = "#8E97A4"
provenance_suffix_font_size_px = 9

# Hint cards (QFrame[role="hint"]) carry one-line gating copy above a
# disabled CTA, such as why Click-add waits for nuclei. The background
# is a slightly elevated dark surface so the hint reads as a distinct
# strip without forcing a second border weight. Because the surface stays
# dark in both napari themes, the text must not inherit ambient muted text.
hint_card_bg = "#2D333E"
hint_card_text = section_header_text
hint_card_accent = "#7A8FAA"

warning_banner_radius_px = section_group_radius_px
warning_banner_padding_vertical_px = control_gap_px
warning_banner_padding_horizontal_px = related_group_gap_px
# Helper lines (a banner's second line, the profile description under a
# picker, a folder's counts) share the hint size, one step below body text.
warning_banner_helper_font_size_px = hint_font_size_px

# Status-glyph color tiers (idle / pending / running / success / warning /
# error) for `_status_pill.py`'s glyph column. The taxonomy matches
# `StatusAggregator` priorities so a tier-colored pill in any dock
# section reads against any other tier-colored pill consistently. Warning
# and error both reuse the warning-banner red-orange; the distinction
# between them is the noun in the status row, not the color.
status_glyph_idle_color = disabled_button_ghost
status_glyph_pending_color = secondary_button_outline
status_glyph_running_color = badge_in_progress_color
status_glyph_success_color = primary_button_bg
status_glyph_warning_color = warning_red_orange
status_glyph_error_color = warning_red_orange

review_queue_row_background = "#343A42"
review_queue_row_hover_background = "#3F4650"
review_queue_row_border = "#59616D"
review_queue_row_selected_border = "palette(highlight)"
review_queue_state_pill_background = "#242932"
review_queue_state_pill_border = "#6A7380"
review_queue_text = "#F2F5F8"


def make_marker_colormap(
    marker_id: str, rgb: tuple[float, float, float]
) -> Any:
    """Build a black-to-``rgb`` napari Colormap for one marker.

    Napari's image layer accepts either a registered colormap name or
    a ``napari.utils.Colormap`` instance. The default per-marker
    appearance follows the LUT name the marker library declares; once
    the annotator overrides a marker's colour, the named map no
    longer suffices because napari does not know about the chosen
    RGB. Returning a Colormap built from two stops (transparent black
    at zero, the chosen colour at one) preserves additive blending
    and lets each marker carry an arbitrary user-picked colour.
    """

    from napari.utils.colormaps import Colormap

    r, g, b = _normalise_rgb(rgb)
    stops = ((0.0, 0.0, 0.0, 1.0), (r, g, b, 1.0))
    return Colormap(colors=stops, name=f"ciliascope_marker_{marker_id}")


def resolve_channel_marker_colormaps(
    marker_ids: tuple[str, ...],
    overrides: dict[str, tuple[float, float, float]] | None = None,
    *,
    library: MarkerLibrary | None = None,
) -> dict[str, Any]:
    """Return the per-marker colormap dict the loader hands to napari.

    Each marker in ``marker_ids`` resolves to its library entry's
    ``default_lut_id`` (the named napari LUT) unless ``overrides``
    supplies a per-marker RGB endpoint, in which case the entry
    becomes a freshly-built black-to-``rgb`` Colormap. Marker_ids
    absent from the merged library yield the documented gray LUT so
    the channel still renders visibly; ``unknown-stain`` is treated
    the same way.
    """

    resolved_library = library if library is not None else bundled_marker_library()
    resolved: dict[str, Any] = {}
    for marker_id in marker_ids:
        override = (overrides or {}).get(marker_id)
        if override is not None:
            resolved[marker_id] = make_marker_colormap(marker_id, override)
        else:
            resolved[marker_id] = lut_id_for_marker(marker_id, resolved_library)
    return resolved


selected_cilium: tuple[float, float, float, float] = (1.0, 0.84, 0.0, 1.0)
selected_nucleus: tuple[float, float, float, float] = (0.0, 0.78, 0.92, 1.0)

# Chip marking the active Masks selection. A soft wash of the
# active identity colour (cyan for nucleus, yellow for cilium, each the
# saturated identity above at low alpha) over the dark bar carries the
# at-a-glance identity without the full-width saturated fill that
# out-shouted the primary action; the text takes the theme foreground,
# resolved at render time, because a fixed white vanishes over the tint
# on the light theme. The chip is sized a step above the body
# controls so the current selection reads as the bar's headline.
selection_chip_tint_nucleus = "rgba(0, 199, 235, 0.22)"
selection_chip_tint_cilium = "rgba(255, 214, 0, 0.22)"
selection_chip_font_size_px = 15
selection_chip_padding_vertical_px = 8
selection_chip_padding_horizontal_px = related_group_gap_px
selection_chip_radius_px = section_group_radius_px
channel_swatch_border_qss = "#888888"
reviewed_link: tuple[float, float, float, float] = (0.0, 0.78, 0.92, 1.0)
unreviewed_amber: tuple[float, float, float, float] = (1.0, 0.65, 0.0, 1.0)
predicted_magenta: tuple[float, float, float, float] = (1.0, 0.0, 0.78, 1.0)
not_visible_grey: tuple[float, float, float, float] = (0.55, 0.55, 0.55, 1.0)
ambiguous_grey: tuple[float, float, float, float] = (0.55, 0.55, 0.55, 1.0)
basal_predicted: tuple[float, float, float, float] = (1.0, 0.0, 0.78, 1.0)
marker_edge_dark: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
selector_white: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
# A basal-body point a person placed or accepted, drawn on the canvas over the
# cilium it belongs to. The cilium mask takes its hues from a palette swept
# around the complement of the cilium channel's colour, which includes the
# reviewed cyan above, so a cyan point vanished on a cyan cilium. The point is
# the selector white instead: outside the identity (amber, cyan), warning
# (red-orange) and predicted (magenta) families of the colour semantics, so it
# reads against every mask hue and against a model's magenta point beside it.
basal_person_point = selector_white
# The review halo around a cilium whose basal body a person placed or accepted.
# It traces the cilium's own outline, so the reviewed cyan vanished on a cyan
# cilium exactly as the point did; it takes the person's-point white for the
# same reason, and so the halo and the point inside it read as one decision.
basal_person_halo = basal_person_point
fitting_preview_lime: tuple[float, float, float, float] = (0.5, 1.0, 0.0, 1.0)
draft_magenta: tuple[float, float, float, float] = (1.0, 0.0, 0.78, 1.0)
nucleus_overlap_shared_fill_min_alpha: float = 0.42
nucleus_overlap_shared_fill: tuple[float, float, float, float] = (
    draft_magenta[0],
    draft_magenta[1],
    draft_magenta[2],
    nucleus_overlap_shared_fill_min_alpha,
)
# Generic shared-pixel fill for any target's overlap-region overlay. The shaded
# magenta region reads as "pixels claimed by two or more instances" uniformly
# for nucleus and cilium overlap; the per-target layer name and location
# disambiguate which target the region belongs to.
object_overlap_shared_fill: tuple[float, float, float, float] = (
    nucleus_overlap_shared_fill
)
bootstrap_yellow: tuple[float, float, float, float] = (1.0, 0.84, 0.0, 1.0)
bootstrap_outline_black: tuple[float, float, float, float] = (
    0.0,
    0.0,
    0.0,
    1.0,
)
transparent: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
translucent_white: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.6)
translucent_green: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.5)
livewire_close_halo_face: tuple[float, float, float, float] = (
    1.0,
    1.0,
    1.0,
    0.15,
)
direct_cilium_handle: tuple[float, float, float, float] = (1.0, 0.84, 0.0, 1.0)
direct_nucleus_handle: tuple[float, float, float, float] = (1.0, 0.0, 0.78, 1.0)
# Selection-outline rendering. The overlay is one alternating dark/light
# stroke, with no halo underneath: the dark/light alternation already reads
# against any background, and a wide halo would engulf a cilium only 2-3 data
# pixels across. ``stroke_screen_px = 2.0`` keeps the stroke comparable to the
# cilium's screen width at fit-view (~1.5 screen-px); the dash motion is the
# primary attention cue, not stroke thickness.
selection_stroke_screen_px: float = 2.0

# Length of one dash segment along the contour, in canvas pixels.
# Chosen at the upper end of the 6-12 screen-px perceptual range
# for thin moving strokes (Wertheimer apparent-motion threshold:
# segments shorter than ~8 px read as a continuous shimmer rather
# than as discrete moving elements).
selection_segment_screen_px: float = 10.0

# A dash count below this floor reads as a broken outline rather
# than as moving dashes. Floor=8 chosen so a small-cilium contour
# (perimeter ~26 data-px) gets at least 8 segments; under 8 the
# alternation looks like a single-color stroke that flickers.
# The segmentation rule is:
#   max(floor, perimeter_data_px // segment_screen_px)
selection_segments_floor: int = 8

# Outline width for unselected cilium masks. Thinner than the
# selection stroke because the unselected boundary marks presence,
# not focus; the eye picks the marching ants out via dash motion
# even when the unselected outline is similar width. 1.0 lands at
# GL-mode Line's hardware-supported width, which is what the
# all-instances render path uses.
mask_contour_stroke_screen_px: float = 1.0

# How far outside the labelled pixels the contour is computed, in
# data pixels. With the dash-only design at ~2 screen-px width and
# this 1-pixel dilation, the stroke straddles a line one data-pixel
# outside the cilium boundary; the inward half of the stroke lands
# at the cilium's outermost data-pixel column, not on the centerline.
# The centerline pixels stay fluorescence-coloured.
selection_dilation_data_px: int = 1

# 600 ms is an annotator A/B starting guess, not a derived biological
# or perceptual constant. With four phases, it gives a ~1.67 Hz cycle
# and a ~3.3 Hz dash-parity blink, enough motion to draw the eye to
# the active selection on a busy intensity image without crossing into
# the seasick range.
selection_animation_period_ms: int = 600
selection_animation_phase_count: int = 4
selection_max_animated_instances: int = 5
selection_stroke_dark: tuple[float, float, float, float] = (
    0.05,
    0.05,
    0.05,
    1.0,
)
selection_stroke_light: tuple[float, float, float, float] = (
    0.97,
    0.97,
    0.97,
    1.0,
)
TOKEN_NAMES: tuple[str, ...] = (
    "selected_cilium",
    "selected_nucleus",
    "reviewed_link",
    "unreviewed_amber",
    "predicted_magenta",
    "not_visible_grey",
    "ambiguous_grey",
    "basal_predicted",
    "basal_person_point",
    "basal_person_halo",
    "marker_edge_dark",
    "selector_white",
    "fitting_preview_lime",
    "draft_magenta",
    "nucleus_overlap_shared_fill",
    "object_overlap_shared_fill",
    "bootstrap_yellow",
    "bootstrap_outline_black",
    "transparent",
    "translucent_white",
    "translucent_green",
    "livewire_close_halo_face",
    "direct_cilium_handle",
    "direct_nucleus_handle",
    "selection_stroke_dark",
    "selection_stroke_light",
)


def as_napari_color(color: CanvasColor) -> CanvasColor | list[float]:
    """Return a token shape accepted by napari layer color setters."""
    if isinstance(color, tuple):
        return list(color)
    return color
