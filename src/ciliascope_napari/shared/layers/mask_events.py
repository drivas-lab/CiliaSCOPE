"""Subscribe slots to a napari Labels layer's events and release them later.

A napari Labels layer fires ``events.paint`` when the annotator paints
through the brush tool and ``events.data`` when the layer's underlying
array is reassigned. Sections whose state depends on mask content
subscribe to one or both, routing them to one slot or to separate slots.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping


class MaskLayerEventSubscription:
    """Track slot connections on the events of one Labels layer.

    ``slots`` maps an event name (``"paint"``, ``"data"``,
    ``"selected_label"``, ...) to the callable that event drives; several
    names may share one callable. The subscription holds the emitters it
    connected, so ``disconnect()`` releases them even after
    ``state.layers.mask_layer`` has been reassigned or cleared.
    """

    def __init__(self, slots: Mapping[str, Callable[..., None]]) -> None:
        self._slots = dict(slots)
        self._handles: list[tuple[object, Callable[..., None]]] = []

    def connect(self, layer: object | None) -> None:
        """Subscribe every slot to its event on ``layer``.

        Releases any previous subscription first, so repeated calls during
        a section's lifecycle (schema selected, layer replaced) stay
        well-behaved. A ``None`` layer, or one without an event of a given
        name, leaves that slot unsubscribed.
        """
        self.disconnect()
        if layer is None:
            return
        events = getattr(layer, "events", None)
        if events is None:
            return
        for event_name, slot in self._slots.items():
            emitter = getattr(events, event_name, None)
            if emitter is None:
                continue
            emitter.connect(slot)
            self._handles.append((emitter, slot))

    def disconnect(self) -> None:
        """Release every connection; idempotent.

        An emitter already torn down (a viewer closing during shutdown)
        raises ``RuntimeError``; one that no longer holds the slot raises
        ``ValueError``. Both mean the connection is gone already.
        """
        for emitter, slot in self._handles:
            try:
                emitter.disconnect(slot)
            except (RuntimeError, ValueError):
                pass
        self._handles = []
