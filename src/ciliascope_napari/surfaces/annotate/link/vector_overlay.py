"""Parent-link vector overlay routing for Masks › Parent links."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from ciliascope.contracts.sample_package import ParentLink
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.points import set_sliced_layer_data
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays import review_overlay_primitives as review_overlay
from ciliascope_napari.shared.overlays.mask_outline_geometry import (
    split_contour_into_dash_segments,
)
from ciliascope.state.annotation_state import AnnotationState

_REVIEWED_LINK_EDGE_COLOR = tokens.reviewed_link
_SUGGESTION_LINK_EDGE_COLOR = tokens.predicted_magenta
_REVIEWED_LINK_EDGE_WIDTH = 2.8
_SUGGESTION_LINK_EDGE_WIDTH = 2.4
_VECTORS_LAYER_NAME = "parent-nucleus links"
_SUGGESTION_DASH_LAYER_NAME = "parent-nucleus suggestion dashes"

# The transient parent-link overlay layers this controller owns, by their
# stable viewer names. Sample-transition teardown sweeps the viewer for
# these so an overlay never outlives its sample, even when the section's
# cached layer reference has gone stale.
VECTOR_OVERLAY_LAYER_NAMES = (_VECTORS_LAYER_NAME, _SUGGESTION_DASH_LAYER_NAME)


def _point_within_bounds(point: np.ndarray, bounds_yx: tuple[int, int] | None) -> bool:
    """True when (row, col) falls inside a (height, width) canvas."""

    if bounds_yx is None:
        return True
    height, width = bounds_yx
    row = float(point[0])
    col = float(point[1])
    return 0.0 <= row < float(height) and 0.0 <= col < float(width)


class LinkVectorOverlayController:
    """Own parent-link vector and suggestion-dash overlay mechanics."""

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        viewer_layer_controller_getter: Callable[[], ViewerLayerController | None],
        link_tab_active_getter: Callable[[], bool],
        enabled_getter: Callable[[], bool],
        vectors_layer_getter: Callable[[], object | None],
        vectors_layer_setter: Callable[[object | None], None],
        suggestion_vectors_layer_getter: Callable[[], object | None],
        suggestion_vectors_layer_setter: Callable[[object | None], None],
        suggestion_dash_layer_getter: Callable[[], object | None],
        suggestion_dash_layer_setter: Callable[[object | None], None],
        cached_centroids: Callable[[str], Mapping[int, np.ndarray]],
        active_estimator: Callable[[], object],
        is_accepted_parent_link: Callable[[ParentLink], bool],
        add_overlay_shapes_layer: Callable[..., object],
        remove_overlay_layer: Callable[..., None],
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._viewer_layer_controller_getter = viewer_layer_controller_getter
        self._link_tab_active_getter = link_tab_active_getter
        self._enabled_getter = enabled_getter
        self._vectors_layer_getter = vectors_layer_getter
        self._vectors_layer_setter = vectors_layer_setter
        self._suggestion_vectors_layer_getter = suggestion_vectors_layer_getter
        self._suggestion_vectors_layer_setter = suggestion_vectors_layer_setter
        self._suggestion_dash_layer_getter = suggestion_dash_layer_getter
        self._suggestion_dash_layer_setter = suggestion_dash_layer_setter
        self._cached_centroids = cached_centroids
        self._active_estimator = active_estimator
        self._is_accepted_parent_link = is_accepted_parent_link
        self._add_overlay_shapes_layer = add_overlay_shapes_layer
        self._remove_overlay_layer = remove_overlay_layer

    def refresh_vectors(
        self,
        *,
        refresh_vector_layer: Callable[..., None],
        remove_vectors_layer: Callable[[], None],
        remove_suggestion_vectors_layer: Callable[[], None],
        remove_suggestion_vector_dash_layer: Callable[[], None],
        refresh_suggestion_dash_layer: Callable[[dict[int, ParentLink]], None],
        apply_vector_layer_tab_visibility: Callable[[], None],
    ) -> None:
        if not self._state.link.links:
            remove_vectors_layer()
            remove_suggestion_vectors_layer()
            remove_suggestion_vector_dash_layer()
            return
        reviewed_links = {
            cilium_id: link
            for cilium_id, link in self._state.link.links.items()
            if link.parent_nucleus_id is not None
            and self._is_accepted_parent_link(link)
        }
        suggestion_links = {
            cilium_id: link
            for cilium_id, link in self._state.link.links.items()
            if link.parent_nucleus_id is not None
            and not self._is_accepted_parent_link(link)
        }
        if self._state.layers.nucleus_mask_layer is None:
            remove_vectors_layer()
            remove_suggestion_vectors_layer()
            remove_suggestion_vector_dash_layer()
            return
        refresh_vector_layer(
            layer_attr="vectors_layer",
            links=reviewed_links,
            edge_color=_REVIEWED_LINK_EDGE_COLOR,
            edge_width=_REVIEWED_LINK_EDGE_WIDTH,
            name=_VECTORS_LAYER_NAME,
        )
        remove_suggestion_vectors_layer()
        refresh_suggestion_dash_layer(suggestion_links)
        apply_vector_layer_tab_visibility()

    def apply_vector_layer_tab_visibility(self) -> None:
        active = bool(self._link_tab_active_getter() or self._enabled_getter())
        hidden_layers = (
            self._vectors_layer_getter(),
            self._suggestion_vectors_layer_getter(),
            self._suggestion_dash_layer_getter(),
        )
        for layer in (self._vectors_layer_getter(), self._suggestion_dash_layer_getter()):
            if layer is None:
                continue
            layer.visible = active
        if not active:
            review_overlay.move_active_layer_off_hidden(
                self._viewer,
                hidden_layers,
                self._state.layers.mask_layer,
            )

    def refresh_vector_layer(
        self,
        *,
        layer_attr: str,
        links: dict[int, ParentLink],
        edge_color: tokens.CanvasColor,
        edge_width: float,
        name: str,
        vector_rows_for_links: Callable[[dict[int, ParentLink]], list[np.ndarray]],
        remove_vector_layer: Callable[[str], None],
    ) -> None:
        if not links:
            remove_vector_layer(layer_attr)
            return
        rows = vector_rows_for_links(links)
        if not rows:
            remove_vector_layer(layer_attr)
            return
        vectors = np.stack(rows, axis=0)
        layer = self._layer_for_attr(layer_attr)
        if layer is None:
            # A napari ``removed`` event during a sample reopen or working-copy
            # restore can null the section's cached reference while the overlay
            # layer is still in the viewer. Re-adopt that live layer by name and
            # update it in place rather than adding a duplicate on top of the
            # orphan, which would render the previous sample's links until the
            # program restarts. Removing the orphan instead would re-enter
            # through the layer-removed handler and re-render mid-refresh, so the
            # adoption deliberately mutates the existing layer without removal.
            adopted = self._adopt_overlay_layer_by_name(name)
            if adopted is not None:
                self._set_layer_for_attr(layer_attr, adopted)
                set_sliced_layer_data(adopted, vectors)
                adopted.edge_width = edge_width
                adopted.edge_color = tokens.as_napari_color(edge_color)
                return
        if layer is not None and len(getattr(layer, "data", ())) != len(vectors):
            remove_vector_layer(layer_attr)
            layer = None
        if layer is None:
            controller = self._viewer_layer_controller_getter()
            if controller is not None:
                layer = controller.add_vectors_layer(
                    vectors,
                    edge_width=edge_width,
                    edge_color=tokens.as_napari_color(edge_color),
                    name=name,
                    transaction=LayerTransaction.TRANSIENT_OVERLAY,
                    reason="refresh parent-link vectors",
                )
            else:
                layer = self._viewer.add_vectors(
                    vectors,
                    edge_width=edge_width,
                    edge_color=tokens.as_napari_color(edge_color),
                    name=name,
                )
            self._set_layer_for_attr(layer_attr, layer)
        else:
            set_sliced_layer_data(layer, vectors)
            layer.edge_width = edge_width
            layer.edge_color = tokens.as_napari_color(edge_color)

    def refresh_suggestion_dash_layer(
        self,
        links: dict[int, ParentLink],
        *,
        vector_rows_for_links: Callable[[dict[int, ParentLink]], list[np.ndarray]],
        remove_suggestion_vector_dash_layer: Callable[[], None],
    ) -> None:
        if not self._link_tab_active_getter():
            remove_suggestion_vector_dash_layer()
            return
        if not links:
            remove_suggestion_vector_dash_layer()
            return
        paths: list[np.ndarray] = []
        for vector in vector_rows_for_links(links):
            start = np.asarray(vector[0], dtype=np.float64)
            end = start + np.asarray(vector[1], dtype=np.float64)
            for segment in split_contour_into_dash_segments(np.stack([start, end], axis=0)):
                paths.append(segment)
        if not paths:
            remove_suggestion_vector_dash_layer()
            return
        edge_color = tokens.as_napari_color(_SUGGESTION_LINK_EDGE_COLOR)
        edge_colors = [edge_color for _ in paths]
        edge_widths = [_SUGGESTION_LINK_EDGE_WIDTH for _ in paths]
        layer = self._suggestion_dash_layer_getter()
        if layer is None:
            layer = self._add_overlay_shapes_layer(
                paths,
                shape_type="path",
                edge_width=edge_widths,
                edge_color=edge_colors,
                face_color=tokens.as_napari_color(tokens.transparent),
                name=_SUGGESTION_DASH_LAYER_NAME,
                reason="refresh parent-link suggestion dashes",
            )
            self._suggestion_dash_layer_setter(layer)
            review_id_badges.set_metadata_role(
                layer,
                "derived-parent-review-vector-dashes",
            )
        else:
            layer.data = paths
            layer.edge_width = edge_widths
            layer.edge_color = edge_colors
            layer.name = _SUGGESTION_DASH_LAYER_NAME

    def vector_rows_for_links(
        self,
        links: dict[int, ParentLink],
        *,
        canvas_bounds_yx: Callable[[], tuple[int, int] | None],
    ) -> list[np.ndarray]:
        nucleus_centroids = self._cached_centroids("nucleus")
        estimator = self._active_estimator()
        ordered = sorted(links.items())
        # A vector is drawn only when its parent nucleus has a centroid, so the
        # start anchor is computed for exactly those cilia and no wider.
        drawable_ids = [
            int(cilium_id)
            for cilium_id, link in ordered
            if link.parent_nucleus_id is not None
            and link.parent_nucleus_id in nucleus_centroids
        ]
        starts = estimator.compute_batch(self._state, drawable_ids)
        rows: list[np.ndarray] = []
        canvas_bounds = canvas_bounds_yx()
        for cilium_id, link in ordered:
            nuc_id = link.parent_nucleus_id
            end = nucleus_centroids.get(nuc_id) if nuc_id is not None else None
            start = starts.get(int(cilium_id))
            if start is None or end is None:
                continue
            start = np.asarray(start, dtype=np.float64).reshape(2)
            end = np.asarray(end, dtype=np.float64).reshape(2)
            if not (
                _point_within_bounds(start, canvas_bounds)
                and _point_within_bounds(end, canvas_bounds)
            ):
                continue
            vector = np.stack([start, end - start], axis=0)
            rows.append(vector)
        return rows

    def canvas_bounds_yx(self) -> tuple[int, int] | None:
        for layer in (
            self._state.layers.nucleus_mask_layer,
            self._state.layers.mask_layer,
        ):
            if layer is None:
                continue
            array = np.asarray(layer.data)
            if array.ndim < 2:
                continue
            height, width = int(array.shape[-2]), int(array.shape[-1])
            if height > 0 and width > 0:
                return height, width
        return None

    def remove_vectors_layer(self, remove_vector_layer: Callable[[str], None]) -> None:
        remove_vector_layer("vectors_layer")

    def remove_suggestion_vectors_layer(
        self,
        remove_vector_layer: Callable[[str], None],
    ) -> None:
        remove_vector_layer("suggestion_vectors_layer")

    def remove_suggestion_vector_dash_layer(self) -> None:
        layer = self._suggestion_dash_layer_getter()
        if layer is None:
            return
        self._remove_overlay_layer(
            layer,
            reason="remove parent-link suggestion dashes",
            fallback_name=getattr(layer, "name", None),
        )
        self._suggestion_dash_layer_setter(None)

    def remove_vector_layer(self, layer_attr: str) -> None:
        layer = self._layer_for_attr(layer_attr)
        if layer is None:
            return
        controller = self._viewer_layer_controller_getter()
        if controller is not None:
            controller.remove_layer(
                layer,
                transaction=LayerTransaction.TRANSIENT_OVERLAY,
                reason="remove parent-link vectors",
                missing_ok=True,
            )
        else:
            try:
                self._viewer.layers.remove(layer)
            except (ValueError, KeyError):
                pass
        self._set_layer_for_attr(layer_attr, None)

    def _adopt_overlay_layer_by_name(self, name: str) -> object | None:
        """Return the live overlay layer with ``name`` and re-register ownership.

        The section's cached layer reference is the primary handle, but it can
        be nulled out from under a refresh by napari's ``removed`` event during
        a sample transition. Re-adopting the layer by its stable name lets the
        refresh reuse the existing layer instead of stacking a duplicate.
        """

        layers = getattr(self._viewer, "layers", None)
        if layers is None:
            return None
        match = next(
            (
                layer
                for layer in list(layers)
                if getattr(layer, "name", None) == name
            ),
            None,
        )
        if match is None:
            return None
        controller = self._viewer_layer_controller_getter()
        if controller is not None:
            controller.adopt_existing_layer(
                match,
                transaction=LayerTransaction.TRANSIENT_OVERLAY,
                reason="re-adopt parent-link vectors",
            )
        return match

    def _layer_for_attr(self, layer_attr: str) -> object | None:
        if layer_attr == "vectors_layer":
            return self._vectors_layer_getter()
        if layer_attr == "suggestion_vectors_layer":
            return self._suggestion_vectors_layer_getter()
        raise ValueError(f"unknown parent-link vector layer attribute {layer_attr!r}")

    def _set_layer_for_attr(self, layer_attr: str, layer: object | None) -> None:
        if layer_attr == "vectors_layer":
            self._vectors_layer_setter(layer)
            return
        if layer_attr == "suggestion_vectors_layer":
            self._suggestion_vectors_layer_setter(layer)
            return
        raise ValueError(f"unknown parent-link vector layer attribute {layer_attr!r}")
