"""Small Qt parent-chain helpers shared across napari dock widgets."""

from __future__ import annotations

from qtpy.QtWidgets import QDockWidget, QMainWindow, QWidget


def dock_widget_for(widget: QWidget) -> QDockWidget | None:
    """Return the nearest parent ``QDockWidget`` for ``widget``."""

    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QDockWidget):
            return parent
        parent = parent.parentWidget()
    return None


def main_window_for(dock: QDockWidget) -> QMainWindow | None:
    """Return the nearest parent ``QMainWindow`` for ``dock``."""

    parent = dock.parentWidget()
    while parent is not None:
        if isinstance(parent, QMainWindow):
            return parent
        parent = parent.parentWidget()
    return None
