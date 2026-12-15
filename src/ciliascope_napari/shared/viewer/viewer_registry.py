"""Per-viewer state registry and canvas-widget resolver.

Keeps CiliaSCOPE state off private slots on ``napari.Viewer``. The registry
keys by viewer (weak reference) so a closing viewer drops its entry
automatically; the per-sample widget and narrow dock port are held through
weak references because the registry is a lookup table, not the widget
lifetime owner. The debug-instrumentation flag lives in a parallel
``WeakSet``.

``qt_canvas_widget_for`` is the one place that walks
``viewer.window._qt_viewer.canvas.native``. napari 0.7 warns on the public
``Window.qt_viewer`` property because it is scheduled for removal in 0.8, so
until napari exposes a public canvas-widget accessor the helper unwraps the
plugin ``PublicOnlyProxy`` and reads the still-silent internal slot first,
falling back to ``qt_viewer`` only when the slot is absent.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qtpy.QtWidgets import QWidget

    from ciliascope_napari.shell.dock import CiliaScopeWidget


_PER_SAMPLE_WIDGETS: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[CiliaScopeWidget]] = (
    weakref.WeakKeyDictionary()
)
_PER_SAMPLE_DOCK_PORTS: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[PerSampleDockPort]] = (
    weakref.WeakKeyDictionary()
)
_DEBUG_INSTRUMENTED: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True)
class PerSampleCiliumRunPort:
    """Narrow cilium-run surface used by corpus batch inference."""

    is_cilium_running: Callable[[], bool]
    is_nucleus_running: Callable[[], bool]
    refresh_cilium_button: Callable[[], None]
    can_run_cilium: Callable[[], bool]
    cilium_run_blocker_text: Callable[[], str]
    run_cilium: Callable[[], None]
    current_cilium_thread: Callable[[], Any | None]


@dataclass(frozen=True)
class PerSampleDockPort:
    """Narrow registry surface for code outside the per-sample dock."""

    viewer_layers: Any
    active_state: Callable[[], Any]
    active_sample_id: Callable[[], str | None]
    open_package: Callable[..., bool]
    prepare_sample_transition: Callable[..., object]
    layer_removal_cancelled: Callable[[Any], bool]
    sample_layer_retirement_active: Callable[[], bool]
    cilium_run: PerSampleCiliumRunPort | None = None
    session: Any | None = None
    preference_store: Any | None = None


def register_per_sample_widget(viewer: Any, widget: CiliaScopeWidget) -> None:
    """Record *widget* as the per-sample dock attached to *viewer*."""
    _PER_SAMPLE_WIDGETS[viewer] = weakref.ref(widget)


def register_per_sample_dock_port(viewer: Any, port: PerSampleDockPort) -> None:
    """Record the narrow per-sample dock port attached to *viewer*."""
    _PER_SAMPLE_DOCK_PORTS[viewer] = weakref.ref(port)


def unregister_per_sample_widget(viewer: Any) -> None:
    """Drop the per-sample dock entry for *viewer* if one is registered."""
    _PER_SAMPLE_WIDGETS.pop(viewer, None)
    _PER_SAMPLE_DOCK_PORTS.pop(viewer, None)


def get_per_sample_widget(viewer: Any) -> CiliaScopeWidget | None:
    """Return the per-sample dock attached to *viewer*, or ``None``."""
    widget_ref = _PER_SAMPLE_WIDGETS.get(viewer)
    if widget_ref is None:
        return None
    widget = widget_ref()
    if widget is None:
        unregister_per_sample_widget(viewer)
    return widget


def get_per_sample_dock_port(viewer: Any) -> PerSampleDockPort | None:
    """Return the narrow per-sample dock port for *viewer*, or ``None``."""
    port_ref = _PER_SAMPLE_DOCK_PORTS.get(viewer)
    if port_ref is None:
        return None
    port = port_ref()
    if port is None:
        _PER_SAMPLE_DOCK_PORTS.pop(viewer, None)
    return port


def mark_debug_instrumented(viewer: Any) -> None:
    """Record that runtime-event instrumentation has been installed on *viewer*."""
    _DEBUG_INSTRUMENTED.add(viewer)


def unmark_debug_instrumented(viewer: Any) -> None:
    """Drop the instrumentation marker for *viewer*."""
    _DEBUG_INSTRUMENTED.discard(viewer)


def is_debug_instrumented(viewer: Any) -> bool:
    """True when ``mark_debug_instrumented`` has been called for *viewer*."""
    return viewer in _DEBUG_INSTRUMENTED


def _unwrap_public_only_proxy(value: Any) -> Any:
    """Return the object inside napari's plugin proxy when present."""

    if type(value).__name__ != "PublicOnlyProxy":
        return value
    return getattr(value, "__wrapped__", value)


def qt_canvas_widget_for(viewer: Any) -> QWidget | None:
    """Return the Qt ``QWidget`` backing *viewer*'s canvas, or ``None``.

    Reads ``viewer.window._qt_viewer.canvas.native`` when the slot is
    present. ``Window.qt_viewer`` is deprecated in napari 0.7 and emits
    a ``FutureWarning`` from the caller's file, so the public property is
    only a fallback for builds where the internal slot is absent. Inside
    a plugin dock widget the viewer can be wrapped in a
    ``PublicOnlyProxy`` whose ``__getattr__`` warns on leading-underscore
    lookup; unwrap that proxy before the private read so the central
    helper remains the only place that reaches this napari implementation
    detail.
    Returns ``None`` when any step yields no attribute, such as offscreen
    test rigs without a Qt window, or napari builds that have not
    constructed the canvas yet.
    """
    viewer = _unwrap_public_only_proxy(viewer)
    window = _unwrap_public_only_proxy(getattr(viewer, "window", None))
    qt_viewer = getattr(window, "_qt_viewer", None)
    if qt_viewer is None:
        qt_viewer = getattr(window, "qt_viewer", None)
    canvas = getattr(qt_viewer, "canvas", None)
    return getattr(canvas, "native", None)
