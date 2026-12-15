"""Refuse to open a workspace folder written by CiliaML.

CiliaSCOPE was named CiliaML through version 0.2.15, and the records CiliaML
wrote carry identities the current readers refuse. A workspace folder full of
such records is not opened: nothing in it could be read, and writing into it
would mix two forms in one folder.

When the dock starts, and whenever the workspace folder is changed, the core
is asked whether the folder is such a workspace
(``ciliascope.io.workspace.ciliaml_workspace``); the question is answered from
a few small files at fixed places, on the thread that draws the window. While
the answer is yes, a warning banner at the top of the dock says so and says
what to do, the places that open samples from the workspace and every
workflow page except Load images and Settings are disabled, and nothing is written
into the folder. The block ends when another folder is chosen in Settings.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from pathlib import Path

from qtpy.QtCore import QObject
from qtpy.QtWidgets import QPushButton, QWidget

from ciliascope.io.workspace.ciliaml_workspace import (
    CILIAML_WORKSPACE_REFUSAL,
    is_unconverted_ciliaml_workspace,
)
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.shared.status.inline_banner import InlineBanner

_WHAT_TO_DO = "Choose another workspace folder in Settings (Choose workspace...)."
_BLOCKED_TOOLTIP = (
    "This workspace folder was written by CiliaML and is not opened. "
    "Choose another workspace folder in Settings."
)
_SAVING_PAUSED = (
    "Saving is paused: this workspace folder was written by CiliaML. "
    "Choose another workspace folder in Settings."
)
# The same for the dock's footer, which shows about forty characters at the
# dock's narrowest; the footer's tooltip carries the sentence above.
_SAVING_PAUSED_STATUS = "Saving paused: choose another workspace."


class CiliamlWorkspaceRefusal(QObject):
    """Block the dock while its workspace folder is one CiliaML wrote.

    ``gated_widgets`` returns the widgets that open samples from the workspace
    and ``gated_pages`` the workflow pages that write into it; both are
    disabled while the folder is refused. ``block_lifted`` is called when a
    refused folder is replaced by one that is not, so work held back
    meanwhile can resume. ``status`` shows a transient footer message.
    """

    def __init__(
        self,
        *,
        gated_widgets: Callable[[], Sequence[QWidget]],
        gated_pages: Callable[[], Sequence[QWidget]] = lambda: (),
        block_lifted: Callable[[], None] = lambda: None,
        status: Callable[[str], None] = lambda _message: None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._gated_widgets = gated_widgets
        self._gated_pages = gated_pages
        self._block_lifted = block_lifted
        self._status = status
        self._root: Path | None = None
        self._refused = False
        # Tooltips replaced while blocked; weak so a deleted widget is not held.
        self._saved_tooltips: weakref.WeakKeyDictionary[QWidget, str] = (
            weakref.WeakKeyDictionary()
        )
        self.banner = InlineBanner("", parent=None, tier="warning")
        self.banner.setObjectName("CiliaSCOPECiliamlWorkspaceRefusalBanner")
        # Set on the label itself: the message is longer than a banner's
        # brief text.
        self.banner.message_label.setText(f"{CILIAML_WORKSPACE_REFUSAL} {_WHAT_TO_DO}")
        # Which folder is meant, small beneath the message.
        self.folder_label = self.banner.add_helper_label()
        self.banner.setVisible(False)

    @property
    def is_blocking(self) -> bool:
        """Whether nothing may be opened from, or written into, the current workspace."""
        return self._refused

    def write_block_reason(self) -> str | None:
        """Why nothing may be written into the workspace now, or ``None``."""
        return _SAVING_PAUSED if self._refused else None

    def refresh(self, root: str | Path) -> bool:
        """Ask whether ``root`` is refused, and show or clear the block accordingly."""
        was_refused = self._refused
        self._root = Path(root)
        self._refused = is_unconverted_ciliaml_workspace(self._root)
        self._set_gated_enabled(not self._refused)
        # A folder location is one word to a label, which wraps only between
        # words; break points after its separators keep it inside the banner.
        self.folder_label.setText(breakable(f"Folder: {self._root}") if self._refused else "")
        self.banner.setVisible(self._refused)
        if was_refused and not self._refused:
            self._block_lifted()
        return self._refused

    def on_workspace_root_changed(self, _old: object, new: object) -> None:
        """Look at a workspace folder the user switched to; an empty value is ignored."""
        if not new:
            return
        if self.refresh(Path(str(new))):
            self._status(_SAVING_PAUSED_STATUS)

    def _set_gated_enabled(self, enabled: bool) -> None:
        for widget in self._gated_widgets():
            self._set_enabled(widget, enabled)
            for button in widget.findChildren(QPushButton):
                self._set_tooltip(button, enabled)
        for page in self._gated_pages():
            self._set_enabled(page, enabled)

    @staticmethod
    def _set_enabled(widget: QWidget, enabled: bool) -> None:
        try:
            widget.setEnabled(enabled)
        except RuntimeError:  # the widget was deleted
            return

    def _set_tooltip(self, widget: QWidget, enabled: bool) -> None:
        """Explain a blocked control, and put its own tooltip back on lifting.

        The control's own tooltip is restored only if nobody replaced ours in
        the meantime.
        """
        try:
            if enabled:
                saved = self._saved_tooltips.pop(widget, None)
                if saved is not None and widget.toolTip() == _BLOCKED_TOOLTIP:
                    widget.setToolTip(saved)
            elif widget not in self._saved_tooltips:
                self._saved_tooltips[widget] = widget.toolTip()
                widget.setToolTip(_BLOCKED_TOOLTIP)
        except RuntimeError:  # the widget was deleted
            return


__all__ = ["CiliamlWorkspaceRefusal"]
