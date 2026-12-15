"""Review-ID badge overlay shared by the Link and Basal review tabs.

Both tabs draw one badge per reviewed object with four transient napari
layers: a points layer carrying the badge shape and per-badge features, a
dark text outline, a light text fill on top of it, and a shapes layer of
diagonal hatch marks on badges whose treatment is ``"hatched"``. The layers
are shown only while their tab is active, rebuilt when the tab's badge
signature changes, and removed together.

This module owns that layer lifecycle. Each tab supplies its layer names,
the badge payload (positions, labels, feature columns, face colours,
symbols) and the hatch colour of each badge; everything else is shared.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.points import (
    BADGE_TEXT_OUTLINE_OFFSETS,
    BADGE_TEXT_SIZE_PX,
    REVIEW_ID_TEXT_FILL_OFFSETS,
    REVIEW_ID_TEXT_SIZE_PX,
    set_sliced_layer_data,
)
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays.review_overlay_primitives import (
    badge_hatch_segments,
)

RgbaColor = tuple[float, float, float, float]


@dataclass(frozen=True)
class ReviewIdBadgeLayerSpec:
    """Layer names and provenance strings for one tab's badge overlay.

    ``noun`` names the tab's records in the layer-transaction reasons
    ("refresh <noun> IDs", "remove <noun> ID text", ...), which the
    viewer-layer controller records for every transient-layer change.
    """

    noun: str
    points_name: str
    text_name: str
    outline_name: str
    hatch_name: str
    hatch_metadata_role: str
    text_metadata_role: str | None = None
    outline_metadata_role: str | None = None
    points_text_size: int = BADGE_TEXT_SIZE_PX
    label_text_size: int = REVIEW_ID_TEXT_SIZE_PX
    # Where the ID text sits relative to its badge point: centred on it, or
    # (``"upper_left"``, which on napari's row-down canvas rises from the point)
    # above and to the right of it, for a tab that
    # puts the point just above its object so the text never covers it.
    label_text_anchor: str = "center"

    @property
    def layer_names(self) -> tuple[str, str, str, str]:
        return (self.points_name, self.text_name, self.outline_name, self.hatch_name)


@dataclass(frozen=True)
class ReviewIdBadgePayload:
    """One refresh worth of badges.

    ``data`` holds badge centres, ``text_data`` the positions the ID text is
    drawn at (the badge centres unless a tab offsets its text).
    """

    data: np.ndarray
    labels: list[str]
    feature_extras: dict[str, Sequence[object]]
    face_colors: list[tokens.CanvasColor]
    symbols: list[str]
    text_data: np.ndarray
    extras: dict[str, object] = field(default_factory=dict)


def hatch_paths_and_colors(
    *,
    data: np.ndarray,
    badge_treatments: Iterable[str],
    badge_colors: Iterable[RgbaColor | None],
) -> tuple[list[np.ndarray], list[list[float]]]:
    """Return hatch segments for every ``"hatched"`` badge and one colour per segment.

    ``badge_colors`` gives the hatch colour of each badge, in badge order;
    entries for badges that are not hatched are never read and may be None.
    """

    paths: list[np.ndarray] = []
    path_colors: list[list[float]] = []
    for point, treatment, color in zip(data, badge_treatments, badge_colors, strict=True):
        if treatment != "hatched":
            continue
        segments = badge_hatch_segments(point)
        paths.extend(segments)
        path_colors.extend(list(color) for _ in segments)
    return paths, path_colors


class ReviewIdBadgeOverlay:
    """Lifecycle of the four badge layers for one review tab.

    The layer references live on the owning section and are read and
    written through the getter/setter pairs, so the section's own
    attributes stay the single record of which layers exist. Removal of an
    individual layer is routed back through the section callables so the
    section keeps one removal path per layer.
    """

    def __init__(
        self,
        *,
        spec: ReviewIdBadgeLayerSpec,
        viewer: Any,
        state: Any,
        viewer_layer_controller_getter: Callable[[], Any],
        active_getter: Callable[[], bool],
        id_overlay_cache_signature_getter: Callable[[], tuple[object, ...] | None],
        id_overlay_cache_signature_setter: Callable[[tuple[object, ...] | None], None],
        id_overlay_layer_getter: Callable[[], Any],
        id_overlay_layer_setter: Callable[[Any], None],
        outline_layer_getter: Callable[[], Any],
        outline_layer_setter: Callable[[Any], None],
        text_layer_getter: Callable[[], Any],
        text_layer_setter: Callable[[Any], None],
        hatch_layer_getter: Callable[[], Any],
        hatch_layer_setter: Callable[[Any], None],
        add_hatch_shapes_layer: Callable[..., Any],
        remove_overlay_layer: Callable[[Any, str], None],
        remove_outline_layer: Callable[[], None],
        remove_text_layer: Callable[[], None],
        remove_hatch_layer: Callable[[], None],
    ) -> None:
        self._spec = spec
        self._viewer = viewer
        self._state = state
        self._viewer_layer_controller_getter = viewer_layer_controller_getter
        self._active_getter = active_getter
        self._id_overlay_cache_signature_getter = id_overlay_cache_signature_getter
        self._id_overlay_cache_signature_setter = id_overlay_cache_signature_setter
        self._id_overlay_layer_getter = id_overlay_layer_getter
        self._id_overlay_layer_setter = id_overlay_layer_setter
        self._outline_layer_getter = outline_layer_getter
        self._outline_layer_setter = outline_layer_setter
        self._text_layer_getter = text_layer_getter
        self._text_layer_setter = text_layer_setter
        self._hatch_layer_getter = hatch_layer_getter
        self._hatch_layer_setter = hatch_layer_setter
        self._add_hatch_shapes_layer = add_hatch_shapes_layer
        self._remove_overlay_layer = remove_overlay_layer
        self._remove_outline_layer = remove_outline_layer
        self._remove_text_layer = remove_text_layer
        self._remove_hatch_layer = remove_hatch_layer
        # The anchors and labels last drawn, so a change of zoom can move the
        # outline and fill copies to keep their screen-pixel spacing.
        self._drawn_text: tuple[np.ndarray, list[str]] | None = None
        camera_events = getattr(getattr(viewer, "camera", None), "events", None)
        zoom_event = getattr(camera_events, "zoom", None)
        if zoom_event is not None:
            zoom_event.connect(self._on_zoom)

    def _data_units_per_screen_pixel(self) -> float:
        zoom = getattr(getattr(self._viewer, "camera", None), "zoom", None)
        try:
            zoom = float(zoom)
        except (TypeError, ValueError):
            return 1.0
        return 1.0 / zoom if zoom > 0 else 1.0

    def _on_zoom(self, _event=None) -> None:
        if self._drawn_text is None:
            return
        data, labels = self._drawn_text
        for outline in (True, False):
            layer = (self._outline_layer_getter if outline else self._text_layer_getter)()
            if layer is None:
                continue
            offsets = (
                BADGE_TEXT_OUTLINE_OFFSETS
                if outline
                else REVIEW_ID_TEXT_FILL_OFFSETS
            )
            positions, _labels = review_id_badges.repeated_badge_text_payload(
                data, labels, offsets, self._data_units_per_screen_pixel()
            )
            if len(positions) == len(getattr(layer, "data", ())):
                set_sliced_layer_data(layer, positions)

    def _refresh_badges(
        self,
        *,
        mask_present: bool,
        signature: Callable[[], tuple[object, ...]],
        payload: Callable[[], ReviewIdBadgePayload],
        refresh_outline: Callable[[np.ndarray, list[str]], None],
        refresh_text: Callable[[np.ndarray, list[str], ReviewIdBadgePayload], None],
        remove_all: Callable[[], None],
        remove_hatch: Callable[[], None],
    ) -> ReviewIdBadgePayload | None:
        """Show, hide, or rebuild the badge layers; return the payload drawn.

        Returns ``None`` when nothing was (re)drawn: no mask, tab inactive,
        unchanged signature, or no badges.
        """

        if not mask_present:
            remove_all()
            return None
        points_layer = self._id_overlay_layer_getter()
        if not self._active_getter():
            review_id_badges.hide_layers_and_move_active(
                viewer=self._viewer,
                layers=(
                    points_layer,
                    self._outline_layer_getter(),
                    self._text_layer_getter(),
                    self._hatch_layer_getter(),
                ),
                fallback_layer=self._state.layers.mask_layer,
            )
            return None
        current_signature = signature()
        if (
            current_signature == self._id_overlay_cache_signature_getter()
            and points_layer is not None
        ):
            review_id_badges.show_existing_layers(
                (
                    points_layer,
                    self._outline_layer_getter(),
                    self._text_layer_getter(),
                    self._hatch_layer_getter(),
                )
            )
            return None
        badges = payload()
        if not badges.labels:
            self._id_overlay_cache_signature_setter(current_signature)
            remove_all()
            return None
        points_layer = self._id_overlay_layer_getter()
        if points_layer is not None and len(getattr(points_layer, "data", ())) != len(
            badges.data
        ):
            remove_all()
            points_layer = None
        points_layer = review_id_badges.apply_id_points_layer(
            viewer=self._viewer,
            viewer_layer_controller=self._viewer_layer_controller_getter(),
            current_layer=points_layer,
            data=badges.data,
            name=self._spec.points_name,
            labels=badges.labels,
            feature_extras=badges.feature_extras,
            face_colors=badges.face_colors,
            symbols=badges.symbols,
            active=bool(self._active_getter()),
            text_size=self._spec.points_text_size,
            reason=f"refresh {self._spec.noun} IDs",
        )
        self._id_overlay_layer_setter(points_layer)
        remove_hatch()
        refresh_outline(badges.text_data, badges.labels)
        refresh_text(badges.text_data, badges.labels, badges)
        self._id_overlay_cache_signature_setter(current_signature)
        return badges

    def _refresh_text_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        *,
        outline: bool,
        rebuild: bool = False,
    ) -> None:
        spec = self._spec
        if outline:
            getter, setter, remove = (
                self._outline_layer_getter,
                self._outline_layer_setter,
                self._remove_outline_layer,
            )
            name, metadata_role = spec.outline_name, spec.outline_metadata_role
            kind, color, what = "outline", tokens.marker_edge_dark, "ID outline"
        else:
            getter, setter, remove = (
                self._text_layer_getter,
                self._text_layer_setter,
                self._remove_text_layer,
            )
            name, metadata_role = spec.text_name, spec.text_metadata_role
            kind, color, what = "fill", tokens.selector_white, "ID text"

        def remove_current(_layer, _reason: str) -> None:
            remove()

        self._drawn_text = (np.asarray(data, dtype=np.float64), list(labels))
        setter(
            review_id_badges.refresh_badge_text_layer(
                viewer=self._viewer,
                viewer_layer_controller=self._viewer_layer_controller_getter(),
                current_layer=getter(),
                data=data,
                labels=labels,
                payload_kind=kind,
                active=bool(self._active_getter()),
                name=name,
                reason=f"refresh {spec.noun} {what}",
                remove_reason=f"remove {spec.noun} {what}",
                text_color=color,
                text_size=spec.label_text_size,
                text_anchor=spec.label_text_anchor,
                metadata_role=metadata_role,
                rebuild=rebuild,
                remove_layer=remove_current,
                offset_scale=self._data_units_per_screen_pixel(),
            )
        )

    def _refresh_hatch_layer(
        self,
        paths: list[np.ndarray],
        path_colors: list[list[float]],
    ) -> None:
        if not self._active_getter() or not paths:
            self._remove_hatch_layer()
            return
        hatch_layer = self._hatch_layer_getter()
        if hatch_layer is None:
            hatch_layer = self._add_hatch_shapes_layer(
                paths,
                shape_type="path",
                edge_width=1.0,
                edge_color=path_colors,
                face_color=tokens.as_napari_color(tokens.transparent),
                name=self._spec.hatch_name,
                reason=f"refresh {self._spec.noun} ID hatches",
            )
            self._hatch_layer_setter(hatch_layer)
            review_id_badges.set_metadata_role(hatch_layer, self._spec.hatch_metadata_role)
        else:
            hatch_layer.data = paths
            hatch_layer.edge_width = 1.0
            hatch_layer.edge_color = path_colors
            hatch_layer.name = self._spec.hatch_name
        review_id_badges.set_layer_visible(hatch_layer, bool(self._active_getter()))

    def _remove_badge_layers(self) -> Any | None:
        """Remove the text and hatch layers and detach the points layer.

        Returns the detached points layer (``None`` when there was none)
        so the caller removes it with whatever bookkeeping its tab needs.
        """

        self._remove_text_layer()
        self._remove_outline_layer()
        self._remove_hatch_layer()
        points_layer = self._id_overlay_layer_getter()
        if points_layer is None:
            return None
        self._id_overlay_layer_setter(None)
        return points_layer

    def _remove_single_layer(
        self,
        getter: Callable[[], Any],
        setter: Callable[[Any], None],
        what: str,
    ) -> None:
        layer = getter()
        if layer is None:
            return
        setter(None)
        self._remove_overlay_layer(layer, f"remove {self._spec.noun} {what}")

    def remove_id_text_outline_layer(self) -> None:
        self._remove_single_layer(
            self._outline_layer_getter, self._outline_layer_setter, "ID outline"
        )

    def remove_id_hatch_layer(self) -> None:
        self._remove_single_layer(
            self._hatch_layer_getter, self._hatch_layer_setter, "ID hatches"
        )

    def _remove_id_text_fill_layer(self) -> None:
        self._remove_single_layer(self._text_layer_getter, self._text_layer_setter, "ID text")


__all__ = [
    "ReviewIdBadgeLayerSpec",
    "ReviewIdBadgeOverlay",
    "ReviewIdBadgePayload",
    "hatch_paths_and_colors",
]
