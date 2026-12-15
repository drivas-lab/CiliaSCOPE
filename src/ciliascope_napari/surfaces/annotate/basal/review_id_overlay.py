"""Basal-body review-ID overlay layer routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope_napari.shared.overlays.mask_layer_styling import cilium_display_marker
from ciliascope_napari.shared.overlays.review_id_badge_overlay import (
    ReviewIdBadgeLayerSpec,
    ReviewIdBadgeOverlay,
    ReviewIdBadgePayload,
    hatch_paths_and_colors,
)
from ciliascope_napari.surfaces.annotate.basal.presentation_state import (
    BasalReviewIdOverlayProvider,
)

_ID_OVERLAY_LAYER_NAME = "basal-body IDs"
_ID_TEXT_LAYER_NAME = "basal-body ID text"
_ID_TEXT_OUTLINE_LAYER_NAME = "basal-body ID text outline"
_ID_HATCH_LAYER_NAME = "basal-body ID hatch marks"

# The review-ID overlay spans several viewer layers carrying these stable
# names. Sample-transition teardown sweeps the viewer for them so a stale
# cached reference cannot leak one into the next sample.
BASAL_REVIEW_ID_OVERLAY_LAYER_NAMES = (
    _ID_OVERLAY_LAYER_NAME,
    _ID_TEXT_LAYER_NAME,
    _ID_TEXT_OUTLINE_LAYER_NAME,
    _ID_HATCH_LAYER_NAME,
)
_BASAL_BADGE_LAYERS = ReviewIdBadgeLayerSpec(
    noun="basal-body",
    points_name=_ID_OVERLAY_LAYER_NAME,
    text_name=_ID_TEXT_LAYER_NAME,
    outline_name=_ID_TEXT_OUTLINE_LAYER_NAME,
    hatch_name=_ID_HATCH_LAYER_NAME,
    hatch_metadata_role="derived-basal-body-id-hatch",
    # The badge point sits just above each cilium (id_label_anchors) and the
    # text rises from it, so neither the cilium nor its base point is under
    # the label at any zoom.
    label_text_anchor="upper_left",
)
_ID_OVERLAY_FACE_COLORS = {
    "annotated": tokens.transparent,
    "predicted": tokens.transparent,
    "not_visible": tokens.transparent,
    "unannotated": tokens.transparent,
}


class BasalReviewIdOverlayController(ReviewIdBadgeOverlay):
    """Basal-tab review-ID badges: one disc per cilium, hatched when predicted."""

    def __init__(
        self,
        *,
        viewer: Any,
        state: Any,
        viewer_layer_controller_getter: Callable[[], Any],
        basal_tab_active_getter: Callable[[], bool],
        id_overlay_cache_signature_getter: Callable[[], tuple[object, ...] | None],
        id_overlay_cache_signature_setter: Callable[[tuple[object, ...] | None], None],
        cilium_centroid_cache_getter: Callable[[], tuple[int, dict[int, np.ndarray]]],
        cilium_centroid_cache_setter: Callable[
            [tuple[int, dict[int, np.ndarray]]],
            None,
        ],
        id_overlay_layer_getter: Callable[[], Any],
        id_overlay_layer_setter: Callable[[Any], None],
        outline_layer_getter: Callable[[], Any],
        outline_layer_setter: Callable[[Any], None],
        light_text_layer_getter: Callable[[], Any],
        light_text_layer_setter: Callable[[Any], None],
        hatch_layer_getter: Callable[[], Any],
        hatch_layer_setter: Callable[[Any], None],
        remove_overlay_layer: Callable[[Any, str], None],
        remove_outline_layer: Callable[[], None],
        remove_light_text_layer: Callable[[], None],
        remove_hatch_layer: Callable[[], None],
        review_id_overlay_provider: Callable[
            [dict[int, np.ndarray] | None],
            BasalReviewIdOverlayProvider,
        ],
        cached_cilium_centroids: Callable[[], dict[int, np.ndarray]],
        label_centroids_func: Callable[[np.ndarray], dict[int, np.ndarray]],
        overlay_contrast_for_marker: Callable[
            [str],
            tuple[float, float, float, float],
        ],
        marker_color_signature: Callable[[str], tuple[object, ...]],
    ) -> None:
        super().__init__(
            spec=_BASAL_BADGE_LAYERS,
            viewer=viewer,
            state=state,
            viewer_layer_controller_getter=viewer_layer_controller_getter,
            active_getter=basal_tab_active_getter,
            id_overlay_cache_signature_getter=id_overlay_cache_signature_getter,
            id_overlay_cache_signature_setter=id_overlay_cache_signature_setter,
            id_overlay_layer_getter=id_overlay_layer_getter,
            id_overlay_layer_setter=id_overlay_layer_setter,
            outline_layer_getter=outline_layer_getter,
            outline_layer_setter=outline_layer_setter,
            text_layer_getter=light_text_layer_getter,
            text_layer_setter=light_text_layer_setter,
            hatch_layer_getter=hatch_layer_getter,
            hatch_layer_setter=hatch_layer_setter,
            add_hatch_shapes_layer=lambda data, **kwargs: (
                review_id_badges.add_transient_shapes_layer(
                    viewer=viewer,
                    viewer_layer_controller=viewer_layer_controller_getter(),
                    data=data,
                    **kwargs,
                )
            ),
            remove_overlay_layer=remove_overlay_layer,
            remove_outline_layer=remove_outline_layer,
            remove_text_layer=remove_light_text_layer,
            remove_hatch_layer=remove_hatch_layer,
        )
        self._cilium_centroid_cache_getter = cilium_centroid_cache_getter
        self._cilium_centroid_cache_setter = cilium_centroid_cache_setter
        self._review_id_overlay_provider = review_id_overlay_provider
        self._cached_cilium_centroids = cached_cilium_centroids
        self._label_centroids = label_centroids_func
        self._overlay_contrast_for_marker = overlay_contrast_for_marker
        self._marker_color_signature = marker_color_signature

    def refresh_id_overlay(
        self,
        *,
        id_overlay_signature: Callable[[], tuple[object, ...]],
        id_overlay_points_labels_states: Callable[
            [],
            tuple[list[np.ndarray], list[str], list[str], list[str]],
        ],
        refresh_id_text_outline_layer: Callable[[np.ndarray, list[str]], None],
        refresh_id_light_text_layer: Callable[
            [np.ndarray, list[str], list[str]],
            None,
        ],
        remove_id_overlay_layer: Callable[[], None],
        remove_id_hatch_layer: Callable[[], None],
    ) -> None:
        def payload() -> ReviewIdBadgePayload:
            points, labels, states, treatments = id_overlay_points_labels_states()
            data = np.asarray(points, dtype=np.float64)
            return ReviewIdBadgePayload(
                data=data,
                labels=labels,
                feature_extras={"basal_state": states, "badge_treatment": treatments},
                face_colors=[_ID_OVERLAY_FACE_COLORS[state] for state in states],
                symbols=[_badge_symbol_for_state(state) for state in states],
                text_data=data,
                extras={"states": states},
            )

        self._refresh_badges(
            mask_present=self._state.layers.mask_layer is not None,
            signature=id_overlay_signature,
            payload=payload,
            refresh_outline=refresh_id_text_outline_layer,
            refresh_text=lambda data, labels, badges: refresh_id_light_text_layer(
                data, labels, badges.extras["states"]
            ),
            remove_all=remove_id_overlay_layer,
            remove_hatch=remove_id_hatch_layer,
        )

    def id_overlay_signature(self) -> tuple[object, ...]:
        return self._review_id_overlay_provider(None).id_overlay_signature()

    def review_id_overlay_provider(
        self,
        *,
        cilium_centroids: dict[int, np.ndarray] | None = None,
    ) -> BasalReviewIdOverlayProvider:
        cilium_marker_id = cilium_display_marker(self._state)[0]
        return BasalReviewIdOverlayProvider(
            mask_layer=self._state.layers.mask_layer,
            cilium_ids=tuple(cilium_ids_for_state(self._state)),
            annotations=self._state.basal_body.annotations,
            cilium_marker_id=cilium_marker_id,
            cilium_centroids=cilium_centroids,
            marker_color_signature=self._marker_color_signature(cilium_marker_id),
        )

    def refresh_id_light_text_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        states: list[str],
    ) -> None:
        _ = states
        self._refresh_text_layer(data, labels, outline=False)

    def refresh_id_text_outline_layer(
        self,
        data: np.ndarray,
        labels: list[str],
    ) -> None:
        self._refresh_text_layer(data, labels, outline=True)

    def id_overlay_points_labels_states(
        self,
    ) -> tuple[list[np.ndarray], list[str], list[str], list[str]]:
        return self._review_id_overlay_provider(
            self._cached_cilium_centroids(),
        ).overlay_points_labels_states()

    def cached_cilium_centroids(self) -> dict[int, np.ndarray]:
        layer = self._state.layers.mask_layer
        if layer is None:
            return {}
        data = np.asarray(layer.data)
        data_id = id(data)
        cache_data_id, cached_centroids = self._cilium_centroid_cache_getter()
        if cache_data_id == data_id:
            return cached_centroids
        centroids = self._label_centroids(data)
        self._cilium_centroid_cache_setter((data_id, centroids))
        return centroids

    def badge_label(self, cilium_id: int, state: str) -> str:
        return self._review_id_overlay_provider(None).badge_label(cilium_id, state)

    def badge_treatment_for_state(self, state: str) -> str:
        return self._review_id_overlay_provider(None).badge_treatment_for_state(state)

    def refresh_id_hatch_layer(
        self,
        data: np.ndarray,
        badge_treatments: list[str],
    ) -> None:
        if not self._active_getter():
            self._remove_hatch_layer()
            return
        cilium_contrast = tuple(
            self._overlay_contrast_for_marker(cilium_display_marker(self._state)[0])
        )
        paths, per_path_colors = hatch_paths_and_colors(
            data=data,
            badge_treatments=badge_treatments,
            badge_colors=[cilium_contrast] * len(badge_treatments),
        )
        self._refresh_hatch_layer(paths, per_path_colors)

    def remove_id_overlay_layer(self) -> None:
        points_layer = self._remove_badge_layers()
        if points_layer is not None:
            self._remove_overlay_layer(points_layer, "remove basal-body IDs")

    def remove_id_light_text_layer(self) -> None:
        self._remove_id_text_fill_layer()


def _badge_symbol_for_state(state: str) -> str:
    _ = state
    return "disc"
