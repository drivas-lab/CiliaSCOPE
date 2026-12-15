"""Styling for napari Labels layers that carry annotation masks.

Shared by the mask-schema section (Masks) and the Find objects
run section: both create or restyle Labels layers and need the same
review-vs-coverage opacity/contour rules and the same channel-derived
cilium colormap. The functions add no feature-specific branching, so
they live here as primitives rather than inside either surface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ciliascope.knowledge.channels.input_bindings import CILIUM_MODEL_BINDING
from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE, get_mask_schema

if TYPE_CHECKING:
    from ciliascope.preferences.preferences_model import UserPreferences
    from ciliascope.state.annotation_state import AnnotationState

_REVIEW_LABEL_OPACITY = 0.95
_REVIEW_LABEL_CONTOUR = 6
# Cilium masks are drawn as outlines so the dim cilium intensity
# underneath stays visible for coverage verification, and at full
# opacity so the outline reads against any underlying signal. A
# one-pixel contour is invisible on the thin structures the user is
# typically zoomed out from; four pixels keeps the outline visible
# without switching to filled-mask coverage review.
_CILIUM_REVIEW_LABEL_OPACITY = 1.0
_CILIUM_REVIEW_LABEL_CONTOUR = 4
# Fill-mode opacity for the boundary-vs-coverage toggle. At 0.35 the
# cilium signal underneath is still readable through the filled mask;
# above ~0.5 the lumen disappears.
_CILIUM_FILL_MODE_OPACITY = 0.35

# One hue per bin along the arc opposite the stain colour.
_CILIUM_MASK_PALETTE_SIZE = 16


def apply_review_label_layer_style(layer) -> None:
    """Apply review opacity, translucent blending and the supported contour width."""

    layer.opacity = _REVIEW_LABEL_OPACITY
    layer.blending = "translucent"
    if hasattr(layer, "contour"):
        layer.contour = _REVIEW_LABEL_CONTOUR


def build_cilium_mask_colormap(channel_rgb: tuple[float, float, float]):
    """Build a CyclicLabelColormap whose hues contrast ``channel_rgb``.

    Sample the centres of equal bins on a 240° arc centred on the
    channel's complementary hue in OKLab. Label 0 is transparent.
    """

    from napari.utils.colormaps import CyclicLabelColormap

    from ciliascope_napari.shared.overlays.overlay_contrast import (
        derive_mask_palette_for_channel_color,
    )
    from ciliascope_napari.shared.chrome.visual_tokens import transparent

    palette = derive_mask_palette_for_channel_color(channel_rgb, n_colors=_CILIUM_MASK_PALETTE_SIZE)
    # napari's CyclicLabelColormap takes the palette as an Nx4 RGBA
    # array; label id 0 is reserved as background-transparent and the
    # cycle starts at id 1.
    colors = [transparent]
    colors.extend([tuple(c) for c in palette])
    return CyclicLabelColormap(colors=colors)


def cilium_display_marker(state: AnnotationState | None):
    """The stain whose display colour the cilium overlays contrast, and its library.

    The cilium mask palette and the review badges drawn on cilia are chosen
    against the colour of the cilium channel: the channel the cilium model
    reads on the open image, or the model's own stain when no image is open
    or no channel is settled. The library is the open image's (``None`` with
    no image), so a lab's own stain resolves its own colour.
    """

    if state is None:
        return CILIUM_MODEL_BINDING.required_marker_id, None
    library = state.marker_library()
    assignment = state.cilium_model_channel().assignment
    if assignment is None:
        return CILIUM_MODEL_BINDING.required_marker_id, library
    return assignment.marker_id, library


def apply_cilium_label_layer_style(
    layer, preferences: UserPreferences, *, state: AnnotationState | None = None
) -> None:
    """Show cilium boundaries as outlines or coverage as translucent fill.

    The outline leaves dim signal visible inside the mask. Both modes use
    a cyclic palette derived from the displayed stain's OKLab complement
    so the mask remains distinct from the fluorescence beneath it.
    """

    marker_id, library = cilium_display_marker(state)
    cilium_channel_rgb = preferences.resolved_channel_marker_colors(
        (marker_id,), library=library
    )[marker_id]
    layer.blending = "translucent"
    if preferences.cilium_mask_fill_mode:
        layer.opacity = _CILIUM_FILL_MODE_OPACITY
        if hasattr(layer, "contour"):
            layer.contour = 0
    else:
        layer.opacity = _CILIUM_REVIEW_LABEL_OPACITY
        if hasattr(layer, "contour"):
            layer.contour = _CILIUM_REVIEW_LABEL_CONTOUR

    layer.colormap = build_cilium_mask_colormap(cilium_channel_rgb)


def create_nucleus_companion_layer(viewer, *, height: int, width: int):
    """Add a blank nucleus-instance Labels layer to the viewer.

    Shared by the mask-schema and run sections so brush size,
    selected label, dtype, and layer name stay in one place. Each
    caller handles its own post-creation concerns (state attributes,
    signal emission, viewer-layer selection).
    """
    schema = get_mask_schema(NUCLEUS_INSTANCE.schema_id)
    mask_data = np.zeros((height, width), dtype=np.uint16)
    layer = viewer.add_labels(mask_data, name=f"{schema.schema_id} mask")
    layer.brush_size = schema.default_brush_size_px
    layer.selected_label = 1
    apply_review_label_layer_style(layer)
    return layer
