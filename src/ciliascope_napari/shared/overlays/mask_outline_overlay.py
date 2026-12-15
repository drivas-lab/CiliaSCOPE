"""Per-layer mask-outline overlay model.

A ``SceneOverlay`` attached to a Labels layer's ``_overlays`` dict.
The vispy adapter in ``vispy_mask_outline_overlay`` owns the
rendering; this file is the data model and the event surface the
adapter listens on.
"""

from __future__ import annotations

from typing import Literal

from napari.components.overlays.base import SceneOverlay
from napari.utils.color import ColorValue
from pydantic import Field

from ciliascope_napari.shared.chrome import visual_tokens as tokens


class MaskOutlineOverlay(SceneOverlay):
    """Outline rendered for selected, in-edit, or all instances of a
    Labels layer.

    Three rendering modes:

    - ``selection_animated``: per-vertex dark/light alternation along
      arclength. ``dash_phase`` is flipped on a QTimer tick to give
      the marching-ants motion. ``light_color`` and ``dark_color``
      drive the alternation.
    - ``edit_static``: solid dark colour, no animation. The in-edit
      halo uses this mode for the single instance being edited.
    - ``all_instances``: a single GL-mode Line with a per-segment
      connect index over every non-zero label. Used for the
      unselected cilium boundary across the whole mask.
    """

    instance_ids: tuple[int, ...] = ()
    mode: Literal["selection_animated", "edit_static", "all_instances"] = (
        "selection_animated"
    )
    stroke_width_screen_px: float = tokens.selection_stroke_screen_px
    dilation_data_px: int = tokens.selection_dilation_data_px
    dash_phase: int = 0
    dark_color: ColorValue = Field(
        default_factory=lambda: ColorValue(tokens.selection_stroke_dark)
    )
    light_color: ColorValue = Field(
        default_factory=lambda: ColorValue(tokens.selection_stroke_light)
    )
