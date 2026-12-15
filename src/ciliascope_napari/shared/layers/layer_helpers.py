"""Shared napari layer helpers used by multiple section controllers."""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.util import find_spec

import numpy as np

from ciliascope_napari.shared.viewer.viewer_registry import get_per_sample_dock_port


def module_available(module_name: str) -> bool:
    """Check whether *module_name* can be imported without importing it."""
    try:
        return find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def default_clock() -> str:
    """Injectable UTC timestamp factory for testable time-dependent sections."""
    return datetime.now(UTC).isoformat()


def is_labels_layer(layer) -> bool:
    """True if *layer* carries 2-D integer label data (napari Labels semantics)."""
    data = getattr(layer, "data", None)
    if data is None:
        return False
    try:
        array = np.asarray(data)
    except (TypeError, ValueError):
        return False
    return array.ndim == 2 and np.issubdtype(array.dtype, np.integer)


def connect_viewer_layer_removed(viewer, callback) -> None:
    """Connect *callback* to the viewer's layers.events.removed signal.

    Safe if viewer/layers/events is None or missing the signal.
    """
    events = getattr(getattr(viewer, "layers", None), "events", None)
    if events is not None and hasattr(events, "removed"):
        events.removed.connect(callback)


def layer_removal_cancelled_by_widget(viewer, layer) -> bool:
    """Return True when the owning widget vetoed a layer-panel removal."""
    port = get_per_sample_dock_port(viewer)
    if port is None:
        return False
    return bool(port.layer_removal_cancelled(layer))


def sample_layer_retirement_active_for_viewer(viewer) -> bool:
    """Return True while the owning widget is retiring the current sample layers."""

    port = get_per_sample_dock_port(viewer)
    if port is None:
        return False
    return bool(port.sample_layer_retirement_active())
