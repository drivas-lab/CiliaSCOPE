"""Basal review-halo overlay routing."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays import review_overlay_primitives as review_overlay
from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope_napari.shared.overlays.mask_outline_geometry import (
    split_contour_into_dash_segments,
)
from ciliascope_napari.shared.overlays.seeded_contours import seeded_instance_contours
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.annotate.basal import presentation_state as basal_body_state

_REVIEW_HALO_LAYER_NAME = "basal-body review halos"
_REVIEW_HALO_EDGE_WIDTH = 2.0

# Sample-transition teardown sweeps the viewer for this stable name so a
# stale cached reference cannot leak the halo overlay into the next sample.
BASAL_REVIEW_HALO_LAYER_NAMES = (_REVIEW_HALO_LAYER_NAME,)


class BasalReviewHaloOverlayController:
    """Own Basal review-halo cache and Shapes-layer mechanics."""

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        viewer_layer_controller_getter: Callable[[], object | None],
        basal_tab_active_getter: Callable[[], bool],
        review_halo_layer_getter: Callable[[], object | None],
        review_halo_layer_setter: Callable[[object | None], None],
        cache_signature_getter: Callable[[], tuple[object, ...] | None],
        cache_signature_setter: Callable[[tuple[object, ...] | None], None],
        cache_getter: Callable[
            [],
            tuple[list[np.ndarray], list[tokens.CanvasColor], list[float]] | None,
        ],
        cache_setter: Callable[
            [
                tuple[list[np.ndarray], list[tokens.CanvasColor], list[float]]
                | None
            ],
            None,
        ],
        cilium_label_seed_cache_getter: Callable[
            [],
            tuple[int, dict[int, tuple[int, int]]],
        ],
        cilium_label_seed_cache_setter: Callable[
            [tuple[int, dict[int, tuple[int, int]]]],
            None,
        ],
        basal_review_state: Callable[[int], str],
        remove_overlay_layer: Callable[[object, str], None],
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._viewer_layer_controller_getter = viewer_layer_controller_getter
        self._basal_tab_active_getter = basal_tab_active_getter
        self._review_halo_layer_getter = review_halo_layer_getter
        self._review_halo_layer_setter = review_halo_layer_setter
        self._cache_signature_getter = cache_signature_getter
        self._cache_signature_setter = cache_signature_setter
        self._cache_getter = cache_getter
        self._cache_setter = cache_setter
        self._cilium_label_seed_cache_getter = cilium_label_seed_cache_getter
        self._cilium_label_seed_cache_setter = cilium_label_seed_cache_setter
        self._basal_review_state = basal_review_state
        self._remove_overlay_layer = remove_overlay_layer

    def refresh_review_halos(
        self,
        *,
        review_halo_signature: Callable[[], tuple[object, ...]],
        append_review_halo_for_label: Callable[..., None],
        remove_review_halo_layer: Callable[[], None],
    ) -> None:
        if self._state.layers.mask_layer is None:
            remove_review_halo_layer()
            return
        layer = self._review_halo_layer_getter()
        if not self._basal_tab_active_getter():
            if layer is not None:
                layer.visible = False
                review_overlay.move_active_layer_off_hidden(
                    self._viewer,
                    (layer,),
                    self._state.layers.mask_layer,
                )
            return
        signature = review_halo_signature()
        if (
            signature == self._cache_signature_getter()
            and self._cache_getter() is not None
            and layer is not None
        ):
            layer.visible = True
            return
        paths: list[np.ndarray] = []
        edge_colors: list[tokens.CanvasColor] = []
        edge_widths: list[float] = []
        for cilium_id in cilium_ids_for_state(self._state):
            state = self._basal_review_state(int(cilium_id))
            append_review_halo_for_label(
                paths=paths,
                edge_colors=edge_colors,
                edge_widths=edge_widths,
                label_id=int(cilium_id),
                state=state,
            )
        self._cache_signature_setter(signature)
        self._cache_setter((paths, edge_colors, edge_widths))
        if not paths:
            remove_review_halo_layer()
            return
        layer = self._review_halo_layer_getter()
        if layer is None:
            layer = review_id_badges.add_transient_shapes_layer(
                viewer=self._viewer,
                viewer_layer_controller=self._viewer_layer_controller_getter(),
                data=paths,
                shape_type="path",
                edge_width=edge_widths,
                edge_color=edge_colors,
                face_color=tokens.as_napari_color(tokens.transparent),
                name=_REVIEW_HALO_LAYER_NAME,
                reason="refresh basal-body review halos",
            )
            self._review_halo_layer_setter(layer)
            review_id_badges.set_metadata_role(
                layer,
                "derived-basal-body-review-halo",
            )
        else:
            layer.data = paths
            layer.edge_width = edge_widths
            layer.edge_color = edge_colors
            layer.name = _REVIEW_HALO_LAYER_NAME
            layer.visible = True

    def review_halo_signature(self) -> tuple[object, ...]:
        return (
            review_overlay.layer_data_identity(self._state.layers.mask_layer),
            tuple(cilium_ids_for_state(self._state)),
            basal_body_state.basal_annotation_signature(
                self._state.basal_body.annotations
            ),
        )

    def append_review_halo_for_label(
        self,
        *,
        paths: list[np.ndarray],
        edge_colors: list[tokens.CanvasColor],
        edge_widths: list[float],
        label_id: int,
        state: str,
        label_contours: Callable[..., tuple[np.ndarray, ...]],
        halo_color_for_state: Callable[[str], tokens.CanvasColor],
    ) -> None:
        if self._state.layers.mask_layer is None:
            return
        contours = label_contours(label_id=label_id)
        if not contours:
            return
        color = halo_color_for_state(state)
        dashed = state in {"predicted", "unannotated"}
        for contour in contours:
            segments = split_contour_into_dash_segments(contour) if dashed else (contour,)
            for segment in segments:
                paths.append(segment)
                edge_colors.append(color)
                edge_widths.append(_REVIEW_HALO_EDGE_WIDTH)

    def label_contours(
        self,
        *,
        label_id: int,
        cached_cilium_label_seeds: Callable[[], dict[int, tuple[int, int]]],
    ) -> tuple[np.ndarray, ...]:
        layer = self._state.layers.mask_layer
        if layer is None:
            return ()
        data = np.asarray(getattr(layer, "data", None))
        if data.ndim != 2:
            return ()
        seed = cached_cilium_label_seeds().get(int(label_id))
        if seed is None:
            return ()
        contours = seeded_instance_contours(
            label_mask=data,
            selected_ids=(int(label_id),),
            seeds_by_id={int(label_id): seed},
            dilation_data_px=tokens.selection_dilation_data_px,
        )
        return contours or ()

    def cached_cilium_label_seeds(self) -> dict[int, tuple[int, int]]:
        layer = self._state.layers.mask_layer
        if layer is None:
            self._cilium_label_seed_cache_setter((0, {}))
            return {}
        data = np.asarray(getattr(layer, "data", None))
        data_id = id(data)
        cache_data_id, cached_seeds = self._cilium_label_seed_cache_getter()
        if cache_data_id == data_id:
            return cached_seeds
        seeds: dict[int, tuple[int, int]] = {}
        if data.ndim == 2 and data.size:
            flat = data.ravel()
            positive_positions = np.flatnonzero(flat > 0)
            if positive_positions.size:
                labels, first_indices = np.unique(
                    flat[positive_positions],
                    return_index=True,
                )
                width = int(data.shape[1])
                for raw_label, position_index in zip(
                    labels,
                    first_indices,
                    strict=True,
                ):
                    label_id = int(raw_label)
                    if label_id <= 0:
                        continue
                    flat_position = int(positive_positions[int(position_index)])
                    seeds[label_id] = (
                        int(flat_position // width),
                        int(flat_position % width),
                    )
        self._cilium_label_seed_cache_setter((data_id, seeds))
        return seeds

    def halo_color_for_state(self, state: str) -> tokens.CanvasColor:
        if state == "annotated":
            return tokens.basal_person_halo
        if state == "not_visible":
            return tokens.not_visible_grey
        return tokens.unreviewed_amber

    def remove_review_halo_layer(self) -> None:
        layer = self._review_halo_layer_getter()
        if layer is None:
            return
        self._review_halo_layer_setter(None)
        self._remove_overlay_layer(layer, "remove basal-body review halos")
