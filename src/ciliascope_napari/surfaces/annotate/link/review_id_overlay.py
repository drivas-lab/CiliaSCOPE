"""Parent-review ID overlay layer routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.points import (
    REVIEW_ID_TEXT_SIZE_PX,
)
from ciliascope_napari.shared.overlays.review_id_badge_overlay import (
    ReviewIdBadgeLayerSpec,
    ReviewIdBadgeOverlay,
    ReviewIdBadgePayload,
    hatch_paths_and_colors,
)
from ciliascope_napari.surfaces.annotate.link.review_id_state import (
    _role_offset_badge_text_points,
)

_ID_OVERLAY_LAYER_NAME = "parent-review IDs"
_ID_TEXT_OUTLINE_LAYER_NAME = "parent-review ID text outline"
_ID_TEXT_LAYER_NAME = "parent-review ID text"
_LINK_ID_TEXT_SIZE_PX = REVIEW_ID_TEXT_SIZE_PX
_ID_HATCH_LAYER_NAME = "parent-review ID hatch marks"
_BADGE_SYMBOL = "square"

# The transient parent-review ID overlay layers this controller owns, by
# their stable viewer names; consumed by the sample-transition overlay
# sweep so a stale cached reference cannot leak one into the next sample.
REVIEW_ID_OVERLAY_LAYER_NAMES = (
    _ID_OVERLAY_LAYER_NAME,
    _ID_TEXT_OUTLINE_LAYER_NAME,
    _ID_TEXT_LAYER_NAME,
    _ID_HATCH_LAYER_NAME,
)

_LINK_BADGE_LAYERS = ReviewIdBadgeLayerSpec(
    noun="parent-review",
    points_name=_ID_OVERLAY_LAYER_NAME,
    text_name=_ID_TEXT_LAYER_NAME,
    outline_name=_ID_TEXT_OUTLINE_LAYER_NAME,
    hatch_name=_ID_HATCH_LAYER_NAME,
    hatch_metadata_role="derived-parent-review-id-hatch",
    text_metadata_role="derived-parent-review-id-text",
    outline_metadata_role="derived-parent-review-id-text-outline",
    points_text_size=_LINK_ID_TEXT_SIZE_PX,
    label_text_size=_LINK_ID_TEXT_SIZE_PX,
)


class LinkReviewIdOverlayController(ReviewIdBadgeOverlay):
    """Link-tab review-ID badges: one square per cilium and per nucleus.

    Cilium and nucleus badges share a pair number; their text is offset by
    role so paired badges stay legible, and each hatch takes its role's
    contrast colour.
    """

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any,
        viewer_layer_controller_getter: Callable[[], Any],
        active_getter: Callable[[], bool],
        viewer_has_layer: Callable[[Any], bool],
        id_overlay_cache_signature_getter: Callable[[], tuple[object, ...] | None],
        id_overlay_cache_signature_setter: Callable[[tuple[object, ...] | None], None],
        source_layers_setter: Callable[[tuple[Any, Any]], None],
        removal_layer_getter: Callable[[], Any],
        removal_layer_setter: Callable[[Any], None],
        id_overlay_layer_getter: Callable[[], Any],
        id_overlay_layer_setter: Callable[[Any], None],
        outline_layer_getter: Callable[[], Any],
        outline_layer_setter: Callable[[Any], None],
        text_layer_getter: Callable[[], Any],
        text_layer_setter: Callable[[Any], None],
        hatch_layer_getter: Callable[[], Any],
        hatch_layer_setter: Callable[[Any], None],
        add_overlay_shapes_layer: Callable[..., Any],
        remove_overlay_layer: Callable[[Any, str], None],
        remove_outline_layer: Callable[[], None],
        remove_text_layer: Callable[[], None],
        remove_hatch_layer: Callable[[], None],
    ) -> None:
        super().__init__(
            spec=_LINK_BADGE_LAYERS,
            viewer=viewer,
            state=state,
            viewer_layer_controller_getter=viewer_layer_controller_getter,
            active_getter=active_getter,
            id_overlay_cache_signature_getter=id_overlay_cache_signature_getter,
            id_overlay_cache_signature_setter=id_overlay_cache_signature_setter,
            id_overlay_layer_getter=id_overlay_layer_getter,
            id_overlay_layer_setter=id_overlay_layer_setter,
            outline_layer_getter=outline_layer_getter,
            outline_layer_setter=outline_layer_setter,
            text_layer_getter=text_layer_getter,
            text_layer_setter=text_layer_setter,
            hatch_layer_getter=hatch_layer_getter,
            hatch_layer_setter=hatch_layer_setter,
            add_hatch_shapes_layer=add_overlay_shapes_layer,
            remove_overlay_layer=remove_overlay_layer,
            remove_outline_layer=remove_outline_layer,
            remove_text_layer=remove_text_layer,
            remove_hatch_layer=remove_hatch_layer,
        )
        self._viewer_has_layer = viewer_has_layer
        self._source_layers_setter = source_layers_setter
        self._removal_layer_getter = removal_layer_getter
        self._removal_layer_setter = removal_layer_setter

    def refresh_id_overlay(
        self,
        *,
        id_overlay_signature: Callable[[], tuple[object, ...]],
        id_overlay_points_labels_and_states: Callable[
            [],
            tuple[list[np.ndarray], list[str], list[str], list[str], list[str]],
        ],
        refresh_id_text_outline_layer: Callable[..., None],
        refresh_id_text_layer: Callable[..., None],
        remove_id_overlay_layer: Callable[[], None],
        remove_id_hatch_layer: Callable[[], None],
    ) -> None:
        def payload() -> ReviewIdBadgePayload:
            points, labels, review_states, badge_treatments, roles = (
                id_overlay_points_labels_and_states()
            )
            data = np.asarray(points, dtype=np.float64)
            return ReviewIdBadgePayload(
                data=data,
                labels=labels,
                feature_extras={
                    "review_state": review_states,
                    "badge_treatment": badge_treatments,
                    "overlay_role": roles,
                },
                face_colors=[tokens.transparent for _ in review_states],
                symbols=[_BADGE_SYMBOL for _ in review_states],
                text_data=(
                    _role_offset_badge_text_points(data, roles) if labels else data
                ),
            )

        drawn = self._refresh_badges(
            mask_present=self._viewer_has_layer(self._state.layers.mask_layer),
            signature=id_overlay_signature,
            payload=payload,
            refresh_outline=refresh_id_text_outline_layer,
            refresh_text=lambda data, labels, _badges: refresh_id_text_layer(data, labels),
            remove_all=remove_id_overlay_layer,
            remove_hatch=remove_id_hatch_layer,
        )
        if drawn is not None:
            self._source_layers_setter(
                (
                    self._state.layers.mask_layer,
                    self._state.layers.nucleus_mask_layer,
                )
            )

    def refresh_id_text_outline_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        *,
        rebuild: bool = False,
    ) -> None:
        self._refresh_text_layer(data, labels, outline=True, rebuild=rebuild)

    def refresh_id_text_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        *,
        rebuild: bool = False,
    ) -> None:
        self._refresh_text_layer(data, labels, outline=False, rebuild=rebuild)

    def refresh_id_hatch_layer(
        self,
        data: np.ndarray,
        badge_treatments: list[str],
        roles: list[str],
        contrast_by_role: dict[str, tuple[float, float, float, float]],
    ) -> None:
        if not self._active_getter():
            self._remove_hatch_layer()
            return
        paths, path_colors = hatch_paths_and_colors(
            data=data,
            badge_treatments=badge_treatments,
            badge_colors=[
                contrast_by_role[role] if treatment == "hatched" else None
                for treatment, role in zip(badge_treatments, roles, strict=True)
            ],
        )
        self._refresh_hatch_layer(paths, path_colors)

    def remove_id_overlay_layer(self) -> None:
        points_layer = self._remove_badge_layers()
        self._source_layers_setter((None, None))
        if points_layer is None:
            return
        self._removal_layer_setter(points_layer)
        try:
            self._remove_overlay_layer(points_layer, "remove parent-review IDs")
        finally:
            if self._removal_layer_getter() is points_layer:
                self._removal_layer_setter(None)

    def remove_id_text_layer(self) -> None:
        self._remove_id_text_fill_layer()
