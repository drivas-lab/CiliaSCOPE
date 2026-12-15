"""Proxy-safe napari layer identity comparisons."""

from __future__ import annotations

from typing import Any


def same_layer(first: Any, second: Any) -> bool:
    """Return whether two references name the same live napari layer.

    Identity (``is``) is the authoritative comparison and is tried first;
    the protected-layer delete guard, for example, holds a live reference to
    the mask layer and relies on identity so that renaming the layer cannot
    defeat it. The name fallback exists only to survive proxy wrappers that
    break ``is`` while preserving ``name``; it is not an identity in its own
    right. Keep identity-first: a future refactor that lets the held
    reference go stale must not lean on the name fallback as the primary
    match, or two distinct layers sharing a name could be conflated.
    """

    if first is None or second is None:
        return False
    if first is second:
        return True
    first_name = getattr(first, "name", None)
    second_name = getattr(second, "name", None)
    return first_name is not None and first_name == second_name


def layer_still_present(viewer: Any, layer: Any) -> bool:
    """Return whether ``layer`` is still in ``viewer``'s layer list.

    Survives proxy wrappers that break identity comparisons: falls back to
    name lookup and a name scan when ``is`` and indexing both fail.
    """

    return layer_in_layerlist(layer, getattr(viewer, "layers", None))


def layer_in_layerlist(layer: Any, layers: Any) -> bool:
    """Proxy-safe membership check for a napari layer list.

    napari 0.7 wraps every layer access in a ``CallablePublicOnlyProxy``
    whose identity is unstable across calls, so a naive ``layer in
    layers`` returns ``False`` for a layer that came from a different
    proxy event slot. Compare by Python identity first, then look the
    name up through the layer list's mapping protocol (a missing name
    raises ``KeyError`` or ``ValueError``), then scan names.
    """

    if layers is None or layer is None:
        return False
    try:
        for existing in layers:
            if existing is layer:
                return True
    except TypeError:
        return False
    name = getattr(layer, "name", None)
    if name is None:
        return False
    try:
        layers[name]
        return True
    except (KeyError, TypeError, ValueError):
        pass
    return any(getattr(existing, "name", None) == name for existing in layers)
