"""Napari canvas callback bindings for the Link surface."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only
from ciliascope.state.annotation_state import AnnotationState


class LinkCanvasBindingController:
    """Own cilium/nucleus mouse callback binding for parent-link review."""

    def __init__(
        self,
        *,
        state: AnnotationState,
        handle_cilium_click: Callable[[int, int], None],
        handle_nucleus_click: Callable[[int, int], None],
    ) -> None:
        self._state = state
        self._handle_cilium_click = handle_cilium_click
        self._handle_nucleus_click = handle_nucleus_click
        self.cilium_callback: tuple[object, Callable] | None = None
        self.nucleus_callback: tuple[object, Callable] | None = None

    def bind(self) -> None:
        self.unbind()
        if self._state.layers.mask_layer is not None:
            cbs = getattr(self._state.layers.mask_layer, "mouse_drag_callbacks", None)
            if cbs is not None:
                cb = left_click_only(self.make_click_adapter(self._handle_cilium_click))
                cbs.append(cb)
                self.cilium_callback = (self._state.layers.mask_layer, cb)
        if self._state.layers.nucleus_mask_layer is not None:
            cbs = getattr(
                self._state.layers.nucleus_mask_layer,
                "mouse_drag_callbacks",
                None,
            )
            if cbs is not None:
                cb = left_click_only(self.make_click_adapter(self._handle_nucleus_click))
                cbs.append(cb)
                self.nucleus_callback = (self._state.layers.nucleus_mask_layer, cb)

    def unbind(self) -> None:
        for binding_name in ("cilium_callback", "nucleus_callback"):
            binding = getattr(self, binding_name)
            if binding is None:
                continue
            layer, cb = binding
            cbs = getattr(layer, "mouse_drag_callbacks", None)
            if cbs is not None:
                try:
                    cbs.remove(cb)
                except ValueError:
                    pass
            setattr(self, binding_name, None)

    def make_click_adapter(self, inner: Callable[[int, int], None]) -> Callable:
        def adapter(layer, event):
            coord = layer.world_to_data(event.position)
            row = int(np.floor(coord[-2]))
            col = int(np.floor(coord[-1]))
            inner(row, col)

        return adapter

    def cilium_callback_targets(self, layer) -> bool:
        """Return whether the cilium click callback is installed on ``layer``."""
        binding = self.cilium_callback
        return binding is not None and same_layer(binding[0], layer)

    def nucleus_callback_targets(self, layer) -> bool:
        """Return whether the nucleus click callback is installed on ``layer``."""
        binding = self.nucleus_callback
        return binding is not None and same_layer(binding[0], layer)

    def callbacks_need_rebind(self) -> bool:
        return (
            self._state.layers.mask_layer is not None
            and self._state.layers.nucleus_mask_layer is not None
            and (
                self.cilium_callback is None
                or not same_layer(
                    self.cilium_callback[0],
                    self._state.layers.mask_layer,
                )
                or self.nucleus_callback is None
                or not same_layer(
                    self.nucleus_callback[0],
                    self._state.layers.nucleus_mask_layer,
                )
            )
        )
