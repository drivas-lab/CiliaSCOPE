"""A count on the page, and every name behind a button.

A sentence about a folder's images or packages says how many there are and,
when they were left out for different reasons, how many for each reason. The
names themselves are behind a "Show list…" button that opens a scrolling,
read-only list of every one, so a folder of hundreds does not bury the panel
the sentence sits in.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialog, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from ciliascope.name_lists import some_names
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role

SHOW_LIST_LABEL = "Show list…"


def counted_by_reason(reasons: Iterable[str]) -> list[tuple[str, int]]:
    """Each distinct reason with how many items gave it, most frequent first.

    Reasons that tie keep the order in which they were first given.
    """

    counts: dict[str, int] = {}
    for reason in reasons:
        counts[reason] = counts.get(reason, 0) + 1
    return sorted(counts.items(), key=lambda item: -item[1])


def reasons_sentence(reasons: Iterable[str]) -> str:
    """The reasons as a count-first clause: "pixel size missing" or
    "pixel size missing (238), manifest unreadable (2)".

    One reason is said alone; several are said with their counts, the most
    frequent first, and past three as "and N more reasons".
    """

    counted = counted_by_reason(reason.strip().rstrip(".") for reason in reasons)
    if len(counted) == 1:
        return counted[0][0]
    return some_names((f"{reason} ({count})" for reason, count in counted), rest="reasons")


def names_list_dialog(parent: QWidget | None, title: str, lines: Sequence[str]) -> QDialog:
    """Every line in a scrolling, read-only view, in a window of its own."""

    dialog = QDialog(parent)
    # Not modal, and deleted on close so repeated clicks do not accumulate
    # hidden windows for the dock's lifetime.
    dialog.setAttribute(Qt.WA_DeleteOnClose, True)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    view = QPlainTextEdit(dialog)
    view.setObjectName("CiliaSCOPENamesListView")
    view.setReadOnly(True)
    # The whole list on request: this window is where a capped sentence
    # sends the person to read every name.
    view.setPlainText("\n".join(lines))
    layout.addWidget(view)
    dialog.resize(480, 320)
    return dialog


class ShowListButton(QPushButton):
    """Opens the full list behind a count; hidden while there is no list."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(SHOW_LIST_LABEL, parent)
        set_button_role(self, "secondary")
        allow_narrow_width(self)
        self._title = ""
        self._lines: tuple[str, ...] = ()
        self.dialog: QDialog | None = None
        self.clicked.connect(self.open_list)
        self.setVisible(False)

    def set_list(self, title: str, lines: Iterable[str]) -> None:
        """Hold ``lines`` for the window titled ``title``; an empty list hides the button."""

        self._title = title
        self._lines = tuple(lines)
        self.setVisible(bool(self._lines))

    def lines(self) -> tuple[str, ...]:
        return self._lines

    def open_list(self) -> None:
        if not self._lines:
            return
        self.dialog = names_list_dialog(self.window(), self._title, self._lines)
        self.dialog.show()


__all__ = [
    "SHOW_LIST_LABEL",
    "ShowListButton",
    "counted_by_reason",
    "names_list_dialog",
    "reasons_sentence",
]
