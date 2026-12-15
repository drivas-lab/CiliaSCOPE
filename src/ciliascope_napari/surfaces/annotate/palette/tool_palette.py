"""Mask-toolbox tool palette: paint, fit, and instance-edit dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from qtpy.QtCore import Signal
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, style_inner_section
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width

_GRID_COLUMNS = 3
_GROUP_ORDER = ("Add", "Multi", "Edit")
type DisabledReason = str | Callable[[AnnotationState], str | None]


class _OptionsPaneHost(QWidget):
    """Holds the tool option panes and shows one at a time.

    A ``QStackedWidget`` takes the height of its tallest page, and its
    height-for-width is the largest over every page, which leaves a short
    pane (the brush size row) above an empty band as tall as the longest
    pane. Here the panes share a vertical layout and only the current
    one is shown; a layout skips hidden widgets, so the host is exactly as
    tall as the pane on show. The methods mirror the ``QStackedWidget``
    calls the palette makes.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._panes: list[QWidget] = []
        self._current: QWidget | None = None

    def addWidget(self, pane: QWidget) -> int:
        self._panes.append(pane)
        self._layout.addWidget(pane)
        if self._current is None:
            self._current = pane
        pane.setVisible(pane is self._current)
        return len(self._panes) - 1

    def removeWidget(self, pane: QWidget) -> None:
        if pane not in self._panes:
            return
        self._panes.remove(pane)
        self._layout.removeWidget(pane)
        pane.setVisible(False)
        if self._current is pane:
            self._current = self._panes[0] if self._panes else None
            if self._current is not None:
                self._current.setVisible(True)

    def indexOf(self, pane: QWidget) -> int:
        return self._panes.index(pane) if pane in self._panes else -1

    def count(self) -> int:
        return len(self._panes)

    def widget(self, index: int) -> QWidget | None:
        return self._panes[index] if 0 <= index < len(self._panes) else None

    def currentWidget(self) -> QWidget | None:
        return self._current

    def setCurrentWidget(self, pane: QWidget) -> None:
        if pane not in self._panes:
            return
        self._current = pane
        for other in self._panes:
            other.setVisible(other is pane)

# Stylesheet applied to every tool tile. The base :checked rule mirrors
# napari's selected-row cue so the tile reads as active in both light
# and dark themes. The ciliascopeActiveSessionTile rule layers a stronger
# treatment on top whenever an edit session is in flight: explicit
# primary-accent border and bold text so the active tool stands out
# against the surrounding tiles regardless of the napari theme's
# resolved palette(highlight) contrast.
_TOOL_BUTTON_STYLESHEET = (
    "QPushButton:checked {"
    " background-color: palette(highlight);"
    " color: palette(highlighted-text);"
    " border: 1px solid palette(highlight);"
    " }"
    " QPushButton[ciliascopeActiveSessionTile=\"true\"]:checked {"
    f" background-color: {tokens.primary_button_bg};"
    f" color: {tokens.primary_button_fg};"
    f" border: 2px solid {tokens.primary_button_bg};"
    " font-weight: bold;"
    " }"
)


@dataclass(frozen=True)
class ToolHandler:
    """One row in the mask toolbox palette.

    The ``options_pane`` is shown in the active-tool options bar when
    the corresponding palette button is selected. It typically wraps an
    existing section widget unchanged so per-tool settings stay in their
    original implementation. ``enabled_when`` runs against the current
    annotation state and decides whether the button is interactive;
    consumers must re-evaluate it whenever state changes (no signal is
    declared on AnnotationState: the widget calls a refresh hook from
    its existing mutation handlers). ``disabled_reason``, when supplied,
    is shown as the button tooltip while the predicate returns False so
    the annotator can see why a tool is unavailable.

    ``label`` is the canonical tool label used by callers and tests.
    The palette may shorten it on the physical button when the full
    label would not fit in a narrow dock. ``name`` is the full tool
    name shown in tooltips alongside the shortcut. ``description``, when
    given, says on a second tooltip line what to do on the canvas with
    the tool armed.
    """

    label: str
    name: str
    shortcut: str
    options_pane: QWidget
    enabled_when: Callable[[AnnotationState], bool]
    disabled_reason: DisabledReason | None = None
    group: str = "Add"
    # Mode-toggle tiles (Brush, Erase, Fill) stay engaged until the
    # annotator picks a different tile or ends the session via Save /
    # Discard. The Stop tool footer button reads wrong on them
    # ("Stop Brush" implies a transient tool); the palette hides the
    # footer button while one of these is active.
    is_cancellable_tool: bool = True
    description: str = ""


class ToolPalette(QWidget):
    """Compact mask-tool palette + active-tool options bar.

    Buttons live in a three-column grid. Clicking a button activates the
    corresponding tool: the button visibly toggles checked, the options
    stack switches to the tool's ``options_pane`` after the composition
    root accepts the ``tool_requested`` signal. The grid auto-sizes to
    the number of handlers; unused cells stay empty.

    The footer slot carries the ``Stop tool`` action below the groups.
    The composition root pushes active-tool state into the palette so
    the dynamic ``Stop {tool}`` label reads the same truth as the rest
    of the Masks.
    """

    tool_requested = Signal(str)
    cancel_tool_requested = Signal()

    def __init__(
        self,
        handlers: Sequence[ToolHandler],
        *,
        state: AnnotationState,
        theme_broker,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._theme_broker = theme_broker
        self._handlers: tuple[ToolHandler, ...] = tuple(handlers)
        # The active tool is rendered truth: the widget passes the name
        # in via ``render`` and the palette mirrors it onto button check
        # state. ``active_tool_index`` reads this field so a transient
        # Qt button toggle (a clicked button that the composition root
        # subsequently rejected) does not desync the palette from the
        # workflow controller.
        self._active_tool_name: str | None = None
        # While an Edit session (Add new / Edit selected) is active, the
        # only valid exits are the session footer's Save / Discard. The
        # tool palette's Stop-tool button is hidden for the duration of
        # the session so the user sees one unambiguous exit pair. The
        # coordinator toggles this flag via ``set_session_active`` when
        # the session footer shows / hides; visibility is otherwise
        # decided by ``_refresh_cancel_button_visibility``.
        self._session_active: bool = False
        self.tool_buttons: list[QPushButton] = []
        # Where ``_arrange_tool_buttons`` last put the buttons, so that a
        # resize that changes nothing moves nothing.
        self._tool_button_arrangement: list[tuple[str, int, int, int]] | None = None
        self.tool_shortcuts: list[QShortcut] = []
        self.tool_groups: list[QGroupBox] = []
        self.group_grid_hosts: dict[str, QWidget] = {}
        self.group_button_grid_layouts: dict[str, QGridLayout] = {}
        allow_narrow_width(self)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.options_stack = _OptionsPaneHost(self)
        allow_narrow_width(self.options_stack)

        for group_name in _GROUP_ORDER:
            group_box = style_inner_section(QGroupBox(group_name, self))
            group_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            allow_narrow_width(group_box)
            group_layout = QVBoxLayout(group_box)
            group_layout.setContentsMargins(6, 14, 6, 6)
            group_layout.setSpacing(4)

            grid_host = QWidget(group_box)
            allow_narrow_width(grid_host)
            grid = self._new_button_grid(grid_host)
            group_layout.addWidget(grid_host)

            self.tool_groups.append(group_box)
            self.group_grid_hosts[group_name] = grid_host
            self.group_button_grid_layouts[group_name] = grid
            outer.addWidget(group_box)

        self.button_grid_layout = self.group_button_grid_layouts[_GROUP_ORDER[0]]

        for index, handler in enumerate(self._handlers):
            self._add_handler_widget(index, handler)
        self._refresh_group_sizes()

        self.footer_slot = QWidget(self)
        allow_narrow_width(self.footer_slot)
        footer_layout = QHBoxLayout(self.footer_slot)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(4)
        self.cancel_tool_button = set_button_role(
            QPushButton("Stop tool", self.footer_slot), "secondary"
        )
        self.cancel_tool_button.setEnabled(False)
        self.cancel_tool_button.clicked.connect(
            self.cancel_tool_requested.emit
        )
        allow_narrow_width(self.cancel_tool_button)
        footer_layout.addWidget(self.cancel_tool_button)
        self.footer_slot.hide()

        outer.addWidget(self.options_stack)
        self.options_stack.setVisible(False)
        self._refresh_minimum_height()

    def _new_button_grid(self, parent: QWidget) -> QGridLayout:
        grid = QGridLayout(parent)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        # Pre-populate the grid to its three-column shape so rowCount /
        # columnCount reflect the slot grid even when the last cell is
        # unused. QGridLayout dimensions otherwise track the largest
        # row/col actually populated.
        for row in range(4):
            grid.setRowStretch(row, 1)
        for col in range(_GRID_COLUMNS):
            grid.setColumnStretch(col, 1)
        return grid

    def _add_handler_widget(self, index: int, handler: ToolHandler) -> None:
        group_name = _handler_group(handler)
        grid = self.group_button_grid_layouts[group_name]
        group_index = sum(
            1
            for existing in self._handlers[:index]
            if _handler_group(existing) == group_name
        )
        # Three to a row until the palette is shown and its width is known;
        # ``_arrange_tool_buttons`` then gives a caption too wide for one
        # column a row of its own.
        row, col = divmod(group_index, _GRID_COLUMNS)
        button = set_button_role(QPushButton(_button_text(handler), self), "secondary")
        button.setCheckable(True)
        button.setToolTip(_enabled_tooltip(handler))
        button.setMinimumHeight(28)
        button.setProperty("ciliascopeActiveSessionTile", False)
        button.setStyleSheet(_TOOL_BUTTON_STYLESHEET)
        allow_narrow_width(button)
        button.clicked.connect(lambda _checked, i=index: self._activate(i))
        grid.addWidget(button, row, col)
        self.tool_buttons.append(button)
        # Two handlers may share the same options pane (Brush and Erase
        # both show the brush-size controls). The pane is held once, so the
        # second handler adds nothing and setCurrentWidget shows the one
        # pane both handlers name.
        if self.options_stack.indexOf(handler.options_pane) == -1:
            self.options_stack.addWidget(handler.options_pane)
        allow_narrow_width(handler.options_pane)

        shortcut = QShortcut(QKeySequence(handler.shortcut), self)
        shortcut.activated.connect(lambda i=index: self._activate(i))
        self.tool_shortcuts.append(shortcut)

    def _arrange_tool_buttons(self) -> None:
        """Place each group's buttons on its grid so that no caption is cut.

        Buttons sit three to a row. In a dock at its narrowest a column is
        about 65 px, which holds "Brush" or "Erase" and cuts "Fit points"
        at both ends. A button whose caption needs more than one column is
        therefore given a row of its own across the grid, and the others
        stay side by side in the order the handlers give. A wider dock,
        where the caption fits its column, keeps three to a row. Nothing
        is moved while the palette is not shown, since its width is not
        known then.
        """

        if not self.isVisible():
            return
        by_group: dict[str, list[QPushButton]] = {}
        for handler, button in zip(self._handlers, self.tool_buttons, strict=False):
            by_group.setdefault(_handler_group(handler), []).append(button)
        arrangement: list[tuple[str, int, int, int]] = []
        places: list[tuple[QGridLayout, QPushButton, int, int, int]] = []
        for group_name, buttons in by_group.items():
            grid = self.group_button_grid_layouts[group_name]
            host_width = self.group_grid_hosts[group_name].width()
            if host_width <= 0:
                return
            column_width = (
                host_width - (_GRID_COLUMNS - 1) * grid.horizontalSpacing()
            ) / _GRID_COLUMNS
            row = col = 0
            for button in buttons:
                if button.sizeHint().width() > column_width:
                    if col:
                        row, col = row + 1, 0
                    places.append((grid, button, row, 0, _GRID_COLUMNS))
                    arrangement.append((group_name, row, 0, _GRID_COLUMNS))
                    row += 1
                    continue
                places.append((grid, button, row, col, 1))
                arrangement.append((group_name, row, col, 1))
                col += 1
                if col == _GRID_COLUMNS:
                    row, col = row + 1, 0
        if arrangement == self._tool_button_arrangement:
            return
        self._tool_button_arrangement = arrangement
        for grid, button, _row, _col, _span in places:
            grid.removeWidget(button)
        for grid, button, row, col, span in places:
            grid.addWidget(button, row, col, 1, span)
        self._refresh_minimum_height()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange_tool_buttons()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._arrange_tool_buttons()

    def _refresh_group_sizes(self) -> None:
        counts = {group_name: 0 for group_name in _GROUP_ORDER}
        for handler in self._handlers:
            counts[_handler_group(handler)] += 1
        for group_name, count in counts.items():
            rows = (count + _GRID_COLUMNS - 1) // _GRID_COLUMNS
            height = rows * 28 + max(0, rows - 1) * 4
            self.group_grid_hosts[group_name].setMinimumHeight(height)
            self.tool_groups[_GROUP_ORDER.index(group_name)].setVisible(count > 0)
        self._refresh_minimum_height()

    def _refresh_minimum_height(self) -> None:
        # Each group_grid_host carries its own minimumHeight from the
        # button grid, and the footer and options_stack contribute their
        # own minimums; Qt's default sum-of-children minimum propagates
        # up from those. Calling setMinimumHeight(self.sizeHint().height())
        # here would pin a stale height the next time the active options
        # pane changes the palette's natural size.
        self.updateGeometry()

    def _activate(self, index: int) -> None:
        """Emit tool_requested for the composition root to mediate.

        After the composition root finishes mediating (synchronously)
        the palette re-renders from ``self._active_tool_name``. The
        re-render snaps the Qt button check state back to the rendered
        truth so a Qt click that the workflow controller rejected does
        not leave a button stuck in a check that the controller does
        not back.
        """
        if not (0 <= index < len(self._handlers)):
            return
        if not self._handler_enabled(index):
            self.render(active_tool_name=self._active_tool_name)
            return
        handler = self._handlers[index]
        self.tool_requested.emit(handler.name)
        self.render(active_tool_name=self._active_tool_name)

    def active_tool_index(self) -> int | None:
        """Return the index of the rendered active tool, or None."""
        if self._active_tool_name is None:
            return None
        for i, handler in enumerate(self._handlers):
            if handler.name == self._active_tool_name:
                return i
        return None

    def clear_active_tool(self) -> None:
        """Deactivate the active tool and hide its options pane."""
        self.render(active_tool_name=None)

    def render(
        self,
        active_tool_name: str | None = None,
        enabled_by_name: dict[str, bool] | None = None,
    ) -> None:
        """Render palette state from controller truth."""
        from qtpy.QtCore import QSignalBlocker

        if active_tool_name is not None and not any(
            handler.name == active_tool_name for handler in self._handlers
        ):
            # The requested tool is not in the current handler list (a
            # ``set_handlers`` swap dropped it). Drop the active tile
            # rather than leaving the options stack pointing at an
            # arbitrary pane.
            active_tool_name = None
        self._active_tool_name = active_tool_name
        for i, button in enumerate(self.tool_buttons):
            handler = self._handlers[i]
            is_active = handler.name == active_tool_name
            with QSignalBlocker(button):
                button.setChecked(is_active)
            if enabled_by_name is not None:
                button.setEnabled(enabled_by_name.get(handler.name, True))
        self._refresh_active_session_tile_property()
        self.options_stack.setVisible(active_tool_name is not None)
        if active_tool_name is not None:
            for _i, handler in enumerate(self._handlers):
                if handler.name == active_tool_name:
                    self.options_stack.setCurrentWidget(handler.options_pane)
                    break
        self._refresh_cancel_button_visibility()

    def _refresh_active_session_tile_property(self) -> None:
        """Set the ciliascopeActiveSessionTile property on each tile.

        The stronger active-session :checked stylesheet rule only kicks
        in when this property is True, so the tile gets the filled
        primary treatment only while an edit session is in flight and
        that tile is the rendered active tool.
        """
        active_index = self.active_tool_index()
        for index, button in enumerate(self.tool_buttons):
            should_mark = (
                self._session_active
                and active_index is not None
                and index == active_index
            )
            # QObject.property round-trips through QVariant; the stored
            # value may come back as True/False, an int, or None for an
            # unset key. Compare by value (==) rather than identity to
            # avoid spurious repolishes on backends that don't return
            # the same Python singleton.
            previous = button.property("ciliascopeActiveSessionTile")
            if previous == should_mark:
                continue
            button.setProperty("ciliascopeActiveSessionTile", should_mark)
            # A dynamic-property change does not retrigger stylesheet
            # evaluation by itself; unpolish/polish is the documented
            # Qt path for re-resolving the selector chain.
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    @property
    def handlers(self) -> tuple[ToolHandler, ...]:
        """Public read-only view over the configured tool handlers."""
        return self._handlers

    def activate(self, index: int) -> None:
        """Activate tool ``index`` programmatically (public API)."""
        self._activate(index)

    def set_handlers(self, handlers: Sequence[ToolHandler]) -> None:
        """Replace the palette's handler list and rebuild the button grid.

        The Masks target radio swaps which tools the palette
        offers when the user picks Nucleus or Cilium. Each target
        carries its own short list of relevant tools; this method
        rebuilds the grid in place rather than reconstructing the
        palette widget.
        """
        for shortcut in self.tool_shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self.tool_shortcuts = []
        for button in self.tool_buttons:
            for grid in self.group_button_grid_layouts.values():
                grid.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.tool_buttons = []
        while self.options_stack.count():
            widget = self.options_stack.widget(0)
            self.options_stack.removeWidget(widget)
        self._handlers = tuple(handlers)
        for index, handler in enumerate(self._handlers):
            self._add_handler_widget(index, handler)
        self._refresh_group_sizes()
        self._tool_button_arrangement = None
        self._arrange_tool_buttons()
        self.refresh_enablement()
        self.options_stack.setVisible(False)

    def refresh_enablement(self) -> None:
        """Re-evaluate every handler's predicate against the current state.

        The widget calls this from its existing AnnotationState mutation
        hooks so the palette stays in sync without subscribing to
        per-section signals. If the rendered active tool becomes
        disabled, the rendered active state is cleared so callers see
        ``active_tool_index() is None``.
        """
        for index, (handler, button) in enumerate(
            zip(self._handlers, self.tool_buttons)
        ):
            enabled = self._handler_enabled(index)
            button.setEnabled(enabled)
            if index < len(self.tool_shortcuts):
                self.tool_shortcuts[index].setEnabled(enabled)
            if enabled:
                button.setToolTip(_enabled_tooltip(handler))
            else:
                button.setChecked(False)
                button.setToolTip(self._disabled_reason(handler) or "")
                if handler.name == self._active_tool_name:
                    self._active_tool_name = None
        self.options_stack.setVisible(self.active_tool_index() is not None)

    def set_action_state(
        self,
        *,
        can_cancel_tool: bool,
        active_tool_label: str | None,
    ) -> None:
        """Update footer-action button enablement and the Stop-tool label.

        The composition root pushes the live
        ``can_cancel_annotate_tool_state`` / active palette tool into the
        palette so the footer reads the same truth as the rest of the
        Masks without subscribing to AnnotationState.
        """
        self.cancel_tool_button.setEnabled(bool(can_cancel_tool))
        self.footer_slot.hide()
        if active_tool_label and self._active_tool_is_cancellable():
            self.cancel_tool_button.setText(f"Stop {active_tool_label}")
        else:
            self.cancel_tool_button.setText("Stop tool")
        self._refresh_cancel_button_visibility()

    def _active_tool_is_cancellable(self) -> bool:
        active_index = self.active_tool_index()
        if active_index is None or active_index >= len(self._handlers):
            return False
        return self._handlers[active_index].is_cancellable_tool

    def _refresh_cancel_button_visibility(self) -> None:
        """Hide the Stop-tool footer button while a mode-toggle tile is active.

        Brush, Erase, and Fill are mode toggles; the footer button text
        would read "Stop Brush" which misrepresents the action, since the
        tile is exited by switching tiles or by ending the session. The
        cancellable tools (Click-add, Outline, Closed contour, Merge, Split)
        keep the footer button visible.

        While an Edit session is active (Add new / Edit selected) the
        button is hidden unconditionally: the session's Save / Discard
        in the session footer are the only valid exits. The
        ``cancel_tool_requested`` signal and keyboard shortcut paths are
        unaffected; they remain available to any caller that drives
        cancellation programmatically.
        """
        self.footer_slot.hide()
        if self._session_active:
            self.cancel_tool_button.hide()
            return
        active_index = self.active_tool_index()
        if active_index is None or active_index >= len(self._handlers):
            self.cancel_tool_button.show()
            return
        handler = self._handlers[active_index]
        if handler.is_cancellable_tool:
            self.cancel_tool_button.show()
        else:
            self.cancel_tool_button.hide()

    def set_session_active(self, active: bool) -> None:
        """Suppress / restore the Stop-tool footer button for the duration
        of an Edit session, and re-evaluate the active-session tile cue.

        The edit-session coordinator calls this with ``True`` when the
        session footer is shown and ``False`` when it is hidden. The
        symmetric restore re-runs ``_refresh_cancel_button_visibility``
        so the button returns to whatever state the current active tool
        and handler list dictate. The active-session tile property is
        refreshed at the same time so the filled primary cue tracks the
        session lifecycle without requiring a separate render() call.
        """
        if self._session_active == bool(active):
            return
        self._session_active = bool(active)
        self._refresh_cancel_button_visibility()
        self._refresh_active_session_tile_property()

    def _handler_enabled(self, index: int) -> bool:
        if not (0 <= index < len(self._handlers)):
            return False
        try:
            return bool(self._handlers[index].enabled_when(self._state))
        except Exception:
            return False

    def _disabled_reason(self, handler: ToolHandler) -> str | None:
        reason = handler.disabled_reason
        if reason is None or isinstance(reason, str):
            return reason
        try:
            return reason(self._state)
        except Exception:
            return None


def _enabled_tooltip(handler: ToolHandler) -> str:
    """The tool's name and key, then what to do on the canvas with it armed."""

    head = f"{_button_text(handler)} ({handler.shortcut})"
    return f"{head}\n{handler.description}" if handler.description else head


def _button_text(handler: ToolHandler) -> str:
    short_labels = {
        "Click-add": "Click",
        "Fit to points": "Fit points",
        "Spline-fit": "Spline",
        "Closed contour": "Contour",
        "Trace mask": "Trace",
    }
    return short_labels.get(handler.label, handler.label)


def _handler_group(handler: ToolHandler) -> str:
    if handler.group == "Select-and-mutate":
        return "Multi"
    if handler.group in _GROUP_ORDER:
        return handler.group
    return "Add"
