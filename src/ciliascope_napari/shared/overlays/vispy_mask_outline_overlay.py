"""Vispy adapter for ``MaskOutlineOverlay``.

The adapter mirrors ``napari._vispy.overlays.bounding_box``'s
per-field handler shape: one handler per overlay event, no
``event.type`` switching, ``reset()`` calls each handler once at
construction so the initial state lands on the canvas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from napari._vispy.overlays.base import LayerOverlayMixin, VispySceneOverlay
from vispy.scene.visuals import Compound, Line

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.overlays.mask_outline_geometry import (
    assign_dash_colors,
    compute_dash_segment_count,
    enumerate_all_instance_contours,
    find_dilated_contours,
)


class _MaskOutlineNode(Compound):
    """Compound parent that owns one ``Line`` per selected/edit contour
    in the ``selection_animated`` and ``edit_static`` modes, or one
    GL-mode ``Line`` with a connect index in the ``all_instances`` mode.
    """

    def __init__(self) -> None:
        super().__init__([])

    def clear(self) -> None:
        for child in list(self._subvisuals):
            self.remove_subvisual(child)


class VispyMaskOutlineOverlay(LayerOverlayMixin, VispySceneOverlay):
    def __init__(
        self,
        *,
        layer: Any,
        viewer: Any,
        overlay: Any,
        parent: Any = None,
        **kwargs: Any,
    ) -> None:
        node = _MaskOutlineNode()
        super().__init__(
            node=node,
            layer=layer,
            viewer=viewer,
            overlay=overlay,
            parent=parent,
            **kwargs,
        )
        # napari Labels fires ``data`` on full array reassignment,
        # ``set_data`` on displayed-data refresh, and ``paint`` during
        # brush strokes; all three invalidate the contour geometry.
        for event_name in ("data", "set_data", "paint"):
            emitter = getattr(layer.events, event_name, None)
            if emitter is not None:
                emitter.connect(self._on_layer_data_change)

        overlay.events.instance_ids.connect(self._on_geometry_change)
        overlay.events.mode.connect(self._on_geometry_change)
        overlay.events.stroke_width_screen_px.connect(self._on_width_change)
        overlay.events.dilation_data_px.connect(self._on_geometry_change)
        overlay.events.dash_phase.connect(self._on_phase_change)
        overlay.events.dark_color.connect(self._on_phase_change)
        overlay.events.light_color.connect(self._on_phase_change)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._on_width_change()
        self._on_geometry_change()

    def close(self) -> None:
        # vispy's Compound parent-reassignment walks every subvisual and
        # detaches the scene clipper filter from each one. Subvisuals
        # added after the Compound first got its scene parent never had
        # the filter attached, so the detach raises ``ValueError`` from
        # the per-view filter-list ``remove`` call. Drop subvisuals here
        # so napari's overlay close sees an empty Compound and only the
        # root's filters get detached.
        self.node.clear()
        self._disconnect_custom_overlay_events()
        self._disconnect_layer_events()
        super().close()

    def _disconnect_layer_events(self) -> None:
        # The Labels-side emitters (``data``, ``set_data``, ``paint``) hold
        # strong references to the bound ``_on_layer_data_change`` method.
        # Without an explicit disconnect at close, a layer that survives in
        # a workspace-undo snapshot or a deferred-deletion registry pins
        # this adapter, its Compound node, and the layer reference on it.
        events = self.layer.events
        for event_name in ("data", "set_data", "paint"):
            emitter = getattr(events, event_name, None)
            if emitter is None:
                continue
            try:
                emitter.disconnect(self._on_layer_data_change)
            except (TypeError, ValueError):
                pass

    def _disconnect_custom_overlay_events(self) -> None:
        events = self.overlay.events
        for event_name, callback in (
            ("instance_ids", self._on_geometry_change),
            ("mode", self._on_geometry_change),
            ("stroke_width_screen_px", self._on_width_change),
            ("dilation_data_px", self._on_geometry_change),
            ("dash_phase", self._on_phase_change),
            ("dark_color", self._on_phase_change),
            ("light_color", self._on_phase_change),
        ):
            emitter = getattr(events, event_name, None)
            if emitter is None:
                continue
            try:
                emitter.disconnect(callback)
            except (TypeError, ValueError):
                pass

    def _on_layer_data_change(self, _event: Any = None) -> None:
        self._on_geometry_change()

    def _on_geometry_change(self, _event: Any = None) -> None:
        self.node.clear()
        mode = self.overlay.mode
        if mode == "all_instances":
            self._build_all_instances()
        else:
            self._build_per_contour(mode)

    def _on_width_change(self, _event: Any = None) -> None:
        width = float(self.overlay.stroke_width_screen_px)
        for child in self.node._subvisuals:
            if isinstance(child, Line):
                child._width = width
                child._changed["width"] = True
                child.update()

    def _on_phase_change(self, _event: Any = None) -> None:
        if self.overlay.mode != "selection_animated":
            return
        phase = int(self.overlay.dash_phase)
        dark = tuple(self.overlay.dark_color)
        light = tuple(self.overlay.light_color)
        for child in self.node._subvisuals:
            if not isinstance(child, Line):
                continue
            pos = getattr(child, "_pos", None)
            n_vertices = int(pos.shape[0]) if pos is not None else 0
            if n_vertices == 0:
                continue
            segment_count = int(getattr(child, "_ciliascope_segment_count", 0))
            colors = assign_dash_colors(
                vertex_count=n_vertices,
                segment_count=segment_count,
                phase=phase,
                dark_color=dark,
                light_color=light,
            )
            child.set_data(color=colors)

    def _build_per_contour(self, mode: str) -> None:
        label_data = np.asarray(self.layer.data)
        instance_ids = tuple(self.overlay.instance_ids)
        dilation = int(self.overlay.dilation_data_px)
        width = float(self.overlay.stroke_width_screen_px)
        phase = int(self.overlay.dash_phase)
        dark = tuple(self.overlay.dark_color)
        light = tuple(self.overlay.light_color)
        floor = int(tokens.selection_segments_floor)
        segment_screen_px = float(tokens.selection_segment_screen_px)
        for instance_id in instance_ids:
            contours = find_dilated_contours(
                label_mask=label_data,
                instance_id=int(instance_id),
                dilation_data_px=dilation,
            )
            for contour in contours:
                if len(contour) < 2:
                    continue
                n = len(contour)
                if mode == "selection_animated":
                    segment_count = compute_dash_segment_count(
                        perimeter_data_px=float(n),
                        segment_screen_px=segment_screen_px,
                        floor=floor,
                    )
                    color = assign_dash_colors(
                        vertex_count=n,
                        segment_count=segment_count,
                        phase=phase,
                        dark_color=dark,
                        light_color=light,
                    )
                else:  # edit_static
                    segment_count = 0
                    color = np.tile(
                        np.array(dark, dtype=np.float32), (n, 1)
                    )
                line = Line(
                    pos=_vispy_xy(contour),
                    color=color,
                    width=width,
                    method="agg",
                    antialias=True,
                    connect="strip",
                )
                line.unfreeze()
                line._ciliascope_segment_count = segment_count
                line.freeze()
                self.node.add_subvisual(line)

    def _build_all_instances(self) -> None:
        label_data = np.asarray(self.layer.data)
        dilation = int(self.overlay.dilation_data_px)
        pos, connect = enumerate_all_instance_contours(
            label_mask=label_data,
            dilation_data_px=dilation,
        )
        if pos.shape[0] == 0:
            return
        color = tuple(self.overlay.light_color)
        line = Line(
            pos=_vispy_xy(pos),
            connect=connect,
            color=color,
            width=float(tokens.mask_contour_stroke_screen_px),
            method="gl",
            antialias=True,
        )
        self.node.add_subvisual(line)


def _vispy_xy(points_yx: np.ndarray) -> np.ndarray:
    """Convert napari data ``(row, col)`` points to VisPy ``(x, y)``."""

    return np.asarray(points_yx, dtype=np.float32)[:, ::-1]
