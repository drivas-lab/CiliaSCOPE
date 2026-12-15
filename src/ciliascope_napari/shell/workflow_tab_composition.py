"""Workflow tab scroll-area composition for the per-sample dock shell.

Each workflow page sits in a scroll area. The pages are laid out to fit the
dock at its minimum width with nothing to spare, so a scrollbar inside the
scroll area would take its width from the page and clip the widest controls
on every page that is taller than the dock. The dock keeps an empty margin to
the right of the pages, and :class:`PageScrollArea` draws the page's scrollbar
there, so a page has the same width whether or not it scrolls.
"""

from __future__ import annotations

from collections.abc import MutableMapping

from qtpy.QtCore import QEvent, QPoint, QSize, Qt
from qtpy.QtWidgets import QFrame, QScrollArea, QScrollBar, QVBoxLayout, QWidget

from ciliascope_napari.shared.status.locked_landing import LockedLanding

# The narrowest margin a scrollbar is drawn in. A host with less than this to
# the right of its pages gets the scroll area's ordinary scrollbar.
_NARROWEST_GUTTER_PX = 8
# Clear space left between the page and the scrollbar in the margin.
_GUTTER_GAP_PX = 2


class _WidthlessScrollBar(QScrollBar):
    """A scroll area's own vertical scrollbar, given no width.

    It still holds the range and the position and takes the wheel and the
    keyboard, but the scroll area sets no width aside for it.
    """

    def sizeHint(self) -> QSize:
        return QSize(0, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())


class PageScrollArea(QScrollArea):
    """The scroll area of one workflow page, with its scrollbar outside the page.

    ``gutter_host`` is the widget whose layout leaves an empty right margin
    beside the pages (the dock). The scrollbar the user sees is a child of
    that widget, placed in the margin level with this scroll area and kept in
    step with the scroll area's own scrollbar, which has no width. Without a
    host, or with a host whose margin is narrower than a scrollbar can be
    drawn in, this is an ordinary scroll area.
    """

    def __init__(self, parent: QWidget | None = None, *, gutter_host: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.NoFrame)
        self._gutter_host: QWidget | None = None
        self.margin_scrollbar: QScrollBar | None = None
        layout = gutter_host.layout() if gutter_host is not None else None
        if layout is None or layout.contentsMargins().right() < _NARROWEST_GUTTER_PX:
            return
        self._gutter_host = gutter_host
        self.setVerticalScrollBar(_WidthlessScrollBar(Qt.Vertical, self))
        self.margin_scrollbar = QScrollBar(Qt.Vertical, gutter_host)
        self.margin_scrollbar.hide()
        own = self.verticalScrollBar()
        own.rangeChanged.connect(self._place_margin_scrollbar)
        own.valueChanged.connect(self.margin_scrollbar.setValue)
        self.margin_scrollbar.valueChanged.connect(own.setValue)
        gutter_host.installEventFilter(self)

    def _place_margin_scrollbar(self, *_range: int) -> None:
        """Show the scrollbar in the host's margin beside this page, or hide it."""
        bar = self.margin_scrollbar
        if bar is None:
            return
        own = self.verticalScrollBar()
        if not self.isVisible() or own.maximum() <= own.minimum():
            bar.hide()
            return
        host = self._gutter_host
        corner = self.mapTo(host, QPoint(self.width(), 0))
        width = host.width() - corner.x() - _GUTTER_GAP_PX - 1
        if width < _NARROWEST_GUTTER_PX - _GUTTER_GAP_PX - 1:
            bar.hide()
            return
        bar.setRange(own.minimum(), own.maximum())
        bar.setPageStep(own.pageStep())
        bar.setSingleStep(own.singleStep())
        bar.setValue(own.value())
        bar.setGeometry(corner.x() + _GUTTER_GAP_PX, corner.y(), width, self.height())
        bar.show()
        bar.raise_()

    def eventFilter(self, watched, event) -> bool:
        # The host laying its rows out again can move this page without
        # resizing it.
        if watched is self._gutter_host and event.type() in (
            QEvent.Type.Resize, QEvent.Type.LayoutRequest,
        ):
            self._place_margin_scrollbar()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_margin_scrollbar()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._place_margin_scrollbar()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._place_margin_scrollbar()


def _page_scroll_area(workflow_tabs, sections: tuple[QWidget, ...], gutter_host) -> PageScrollArea:
    body = QWidget(workflow_tabs)
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 0, 0, 0)
    body_layout.setSpacing(4)
    for section in sections:
        body_layout.addWidget(section, 0)
    # Sections laid out at their own height sit at the top of the page.
    body_layout.addStretch(1)

    scroll_area = PageScrollArea(workflow_tabs, gutter_host=gutter_host)
    scroll_area.setWidget(body)
    return scroll_area


def add_workflow_tab(
    workflow_tabs,
    workflow_tab_indices: MutableMapping[str, int],
    title: str,
    sections: tuple[QWidget, ...],
    *,
    tooltip: str,
    key: str | None = None,
    gutter_host: QWidget | None = None,
) -> int:
    """Add a scroll-backed workflow tab and record its route key.

    ``gutter_host`` is the widget in whose right margin the page's scrollbar
    is drawn (see :class:`PageScrollArea`).
    """

    scroll_area = _page_scroll_area(workflow_tabs, sections, gutter_host)
    index = workflow_tabs.addTab(scroll_area, title)
    workflow_tabs.setTabToolTip(index, tooltip)
    workflow_tab_indices[title if key is None else key] = index
    return index


def add_locked_workflow_tab(
    workflow_tabs,
    workflow_tab_indices: MutableMapping[str, int],
    title: str,
    sections: tuple[QWidget, ...],
    *,
    tooltip: str,
    key: str,
    landing_title: str,
    cta_label: str,
    cta_target_key: str,
    on_cta,
    gutter_host: QWidget | None = None,
) -> int:
    """Add a workflow tab whose body is a LockedLanding wrapping the real sections."""
    scroll_area = _page_scroll_area(workflow_tabs, sections, gutter_host)

    landing = LockedLanding(
        content=scroll_area,
        title=landing_title,
        reason="",
        cta_label=cta_label,
        cta_target_key=cta_target_key,
        on_cta=on_cta,
    )
    index = workflow_tabs.addTab(landing, title)
    workflow_tabs.setTabToolTip(index, tooltip)
    workflow_tab_indices[key] = index
    return index
