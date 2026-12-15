"""Save-and-restore handle for one ``(Layer, key)`` keybinding.

``KeybindingHandle`` reserves a single key on a napari ``Layer`` during an
edit session and restores whatever binding was present before the
reservation when ``release`` is called. The reservation is narrow: one key
(``Escape``), one layer (the active mask), one edit session.

The save step reads ``Layer.keymap``, the storage dict mapping
``napari.utils.key_bindings.KeyBinding`` instances to bound callables.
``Layer.bind_key`` writes into that dict, but napari ships no public read
method for inspecting an existing binding, so reading the storage dict is
the only way to restore identically; overwriting without restoring would
silently destroy whatever the user or another plugin had bound to the key.

The lookup builds its search key with ``KeyBinding.from_str``, so a napari
release that moves ``KeyBinding`` or changes its signature fails the import
at module load.
"""

from __future__ import annotations

from typing import Any

from napari.utils.key_bindings import KeyBinding


def _previous_binding(layer: Any, key: str) -> Any:
    """Return the callable currently bound to *key* on *layer*, or ``None``.

    Looks up the binding by constructing a ``KeyBinding`` for the
    string key and probing ``Layer.keymap`` directly. Returns
    ``None`` when ``Layer.keymap`` is missing (a layer subclass that
    does not carry keybindings) or when no binding exists for *key*.
    """
    keymap = getattr(layer, "keymap", None)
    if not isinstance(keymap, dict):
        return None
    target = KeyBinding.from_str(key)
    previous = keymap.get(target)
    if previous is not None:
        return previous
    for bound_key, handler in keymap.items():
        try:
            if str(bound_key) == key:
                return handler
        except Exception:
            continue
    return None


class KeybindingHandle:
    """Bind a key on a napari layer; release restores the previous binding."""

    def __init__(self, layer: Any, key: str, handler: Any) -> None:
        self._layer = layer
        self._key = key
        self._previous = _previous_binding(layer, key)
        self._released = False
        try:
            layer.bind_key(key, handler, overwrite=True)
        except Exception:
            self._released = True

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            if self._previous is not None:
                self._layer.bind_key(self._key, self._previous, overwrite=True)
            else:
                self._layer.bind_key(self._key, None, overwrite=True)
        except Exception:
            pass
