"""Guards for layer mouse callbacks.

The annotator's right-click is reserved for napari's built-in pan-
zoom: the camera follows the right-button drag. Tool actions are
always the left-button drag. Without this guard, every tool's drag
adapter fires for either button, and a user who right-click-drags
while a tool is active gets both pan AND a stray tool action.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def left_click_only(callback: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    """Wrap a layer mouse callback so it only fires on left-click.

    Works for both plain callbacks (return None) and generator
    callbacks (yield-based). For a non-left button the wrapper
    returns None without invoking the inner callback at all, so no
    generator is created and napari's callback dispatch leaves the
    gen-list untouched. ``event.button`` of None or 1 is treated as
    left-click (napari sometimes emits None during synthetic move
    events between press and release).
    """

    def wrapped(layer: Any, event: Any) -> Any:
        button = getattr(event, "button", 1)
        if button is not None and int(button) != 1:
            return None
        return callback(layer, event)

    return wrapped
