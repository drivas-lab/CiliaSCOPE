"""Qt event filter for right-click pan on the napari canvas.

napari's event callbacks do not expose which mouse button triggered a
drag: the button identity is consumed by vispy before reaching
napari's callback layer. This filter sits above vispy's event dispatch
on the canvas widget, intercepting right-click press/move/release at
the Qt level where button identity IS available.

Activation is controlled by ``activate`` / ``deactivate``. When
inactive, all events pass through unmodified.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtGui import QMouseEvent


class EditSessionPanFilter(QObject):
    """Intercepts right-click drag on the napari canvas for pan behavior.

    Install on the canvas widget via ``widget.installEventFilter(self)``.
    Call ``activate()`` to enable right-drag pan and ``deactivate()`` to
    disable it.
    """

    def __init__(self, viewer: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._viewer = viewer
        self._active = False
        self._dragging = False
        self._last_pos = None

    def activate(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False
        self._dragging = False
        self._last_pos = None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if not self._active:
            return False

        event_type = event.type()

        if event_type == QEvent.MouseButtonPress:
            mouse_event: QMouseEvent = event
            if mouse_event.button() == Qt.RightButton:
                self._dragging = True
                self._last_pos = mouse_event.pos()
                return True

        elif event_type == QEvent.MouseMove and self._dragging:
            mouse_event = event
            pos = mouse_event.pos()
            if self._last_pos is not None:
                delta_x = pos.x() - self._last_pos.x()
                delta_y = pos.y() - self._last_pos.y()
                self._apply_pan(delta_x, delta_y)
            self._last_pos = pos
            return True

        elif event_type == QEvent.MouseButtonRelease:
            mouse_event = event
            if mouse_event.button() == Qt.RightButton and self._dragging:
                self._dragging = False
                self._last_pos = None
                return True

        return False

    def _apply_pan(self, delta_x: int, delta_y: int) -> None:
        camera = self._viewer.camera
        zoom = getattr(camera, "zoom", 1.0)
        if zoom <= 0:
            zoom = 1.0
        center = camera.center
        if len(center) == 2:
            camera.center = (
                center[0] - delta_y / zoom,
                center[1] - delta_x / zoom,
            )
        elif len(center) == 3:
            camera.center = (
                center[0],
                center[1] - delta_y / zoom,
                center[2] - delta_x / zoom,
            )
