"""Shared overlay primitives for Link and Basal review surfaces."""

from __future__ import annotations

import numpy as np

from ciliascope_napari.shared.layers.layer_writes import set_active_layer


def layer_data_identity(layer: object | None) -> int:
    """Return a stable identity for a layer's current data object."""
    return 0 if layer is None else id(getattr(layer, "data", None))


def move_active_layer_off_hidden(viewer, hidden_layers, fallback_layer) -> None:
    """Clear active-layer focus when the active layer has been hidden."""
    selection = getattr(getattr(viewer, "layers", None), "selection", None)
    if selection is None or getattr(selection, "active", None) not in hidden_layers:
        return
    if fallback_layer is not None and fallback_layer in viewer.layers:
        if set_active_layer(viewer, fallback_layer):
            return
    set_active_layer(viewer, None)


def badge_hatch_segments(point: np.ndarray) -> list[np.ndarray]:
    """Return the standard three diagonal hatch marks for a badge center."""
    row = float(point[0])
    col = float(point[1])
    half_height = 0.45
    half_width = 0.65
    segments: list[np.ndarray] = []
    for offset in (-0.35, 0.0, 0.35):
        segments.append(
            np.asarray(
                [
                    [row - half_height, col + offset - half_width],
                    [row + half_height, col + offset + half_width],
                ],
                dtype=np.float64,
            )
        )
    return segments
