"""Follow-up writes to napari's active layer, Labels mode and selected label.

After a surface finishes its real work (saving an edit, switching target,
centring a review row) it nudges napari so the canvas matches: activate the
edited layer, drop a Labels layer back to pan/zoom, point the selected label
at the instance under review. The layer can be removed or replaced between
the event and the write, which napari reports as ``ValueError`` ("not in
list"); that case skips the write quietly. A label outside the layer's
dtype range and any other exception are defects in the caller, so they are
logged with a traceback instead of being discarded, and the write is skipped
so the canvas stays usable.
"""

from __future__ import annotations

import logging
from typing import Any

_LOG = logging.getLogger("ciliascope_napari")


def _selected_label_out_of_range(exc: ValueError) -> bool:
    # napari raises WrongSelectedLabelError, a ValueError subclass, when the
    # label does not fit the layer dtype.
    return type(exc).__name__ == "WrongSelectedLabelError"


def set_active_layer(viewer: Any, layer: Any) -> bool:
    """Make ``layer`` the viewer's active layer; ``False`` when skipped."""

    try:
        viewer.layers.selection.active = layer
    except ValueError:
        _LOG.debug("active-layer write skipped: layer is not in the viewer")
        return False
    except Exception:
        _LOG.exception("active-layer write failed")
        return False
    return True


def set_layer_mode(layer: Any, mode: str) -> bool:
    """Set a layer's interaction mode; ``False`` when skipped."""

    try:
        layer.mode = mode
    except Exception:
        _LOG.exception("layer mode write failed for mode %r", mode)
        return False
    return True


def set_selected_label(layer: Any, label: int) -> bool:
    """Set a Labels layer's selected label; ``False`` when skipped."""

    try:
        layer.selected_label = int(label)
    except ValueError as exc:
        if _selected_label_out_of_range(exc):
            _LOG.exception("selected-label write out of range for label %r", label)
        else:
            _LOG.debug("selected-label write skipped: %s", exc)
        return False
    except Exception:
        _LOG.exception("selected-label write failed for label %r", label)
        return False
    return True


__all__ = ["set_active_layer", "set_layer_mode", "set_selected_label"]
