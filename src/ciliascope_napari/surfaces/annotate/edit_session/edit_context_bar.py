"""One context bar for the Annotate selection / edit / add loop.

The Masks presents a single bar that moves through three states
so the controls for a given step sit together instead of scattered down
the dock:

- **Idle**: nothing selected. A muted prompt plus the primary
  ``Add new`` entry.
- **Selection**: an instance is selected. An identity chip names it and
  the bar offers ``Edit C3`` (the explicit edit-session entry),
  ``Add new`` (still reachable), and ``Deselect``.
- **Session**: an edit or add session is in flight. The header reads
  ``Editing C3`` or ``Adding new {target}`` (hovering it gives the
  canvas keys), a save-refusal banner slot covers the connectivity gate,
  and the only
  exits are ``Save`` and ``Discard``. ``Deselect`` is withheld here so the
  session is left only through Save or Discard.

One widget carries the selection summary, the add-entry and
session-header controls, and the save/discard footer, so the coordinator
and the workflow wiring drive a single object across all three states.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from ciliascope.instance_edit.piece_sentences import (
    SPLIT_FRAGMENTS_ACTION,
    SPLIT_FRAGMENTS_TOOLTIP,
    disconnected_fragments_sentence,
    split_fragments_helper,
)
from ciliascope.name_lists import some_names

from ciliascope_napari.surfaces.annotate.object_names import (
    OBJECTS_NAMED,
    count_phrase,
    objects_phrase,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_input_widgets import DockSpinBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.theme_colors import ThemeColorBroker
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.surfaces.annotate.edit_session.add_new_gate import NO_TARGET_ADD_BLOCKER
from ciliascope_napari.surfaces.annotate.link.review_id_state import handle_in_words

# Built-in fallback when the user preference is unset. Three pixels at
# the typical 0.09 µm/px Leica field corresponds to roughly 0.27 µm of
# bridge thickness: small enough to leave a one-pixel split between
# fragments closable, large enough that two-pixel cracks routinely
# observed at the cellpose boundary close in one click.
DEFAULT_WRAP_MERGE_RADIUS_PX = 3

_IDLE_PROMPT = "Click an object to edit it."


def _names_joined(names: list[str], kind: str) -> str:
    """Several named objects as one phrase: ``cilia 1 and 2``, or ``12 cilia``.

    Names of one kind share the plural noun; mixed names are listed whole.
    Up to three are named; past three the phrase is a count of ``kind``, so
    a selection of dozens of objects stays one short line.
    """

    if len(names) == 1:
        return names[0]
    if len(names) > OBJECTS_NAMED:
        return count_phrase(kind, len(names))
    nouns = {name.split(" ", 1)[0] for name in names}
    if len(nouns) == 1 and next(iter(nouns)) in {"cilium", "nucleus"}:
        numbers = [name.split(" ", 1)[1] for name in names]
        return objects_phrase(next(iter(nouns)), numbers)
    return some_names(names)


SESSION_OPERATING_TIP = "Right-click to pan · Ctrl+Z to undo stroke"


class EditContextBar(QWidget):
    """Selection, edit-entry, and active-session controls in one bar."""

    add_new_requested = Signal()
    edit_requested = Signal()
    clear_requested = Signal()
    done_requested = Signal()
    cancel_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        state: AnnotationState,
        theme_broker: ThemeColorBroker,
        set_connectivity_status: Callable[[str | None], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._theme_broker = theme_broker
        self._set_connectivity_status = set_connectivity_status or (
            lambda _text: None
        )
        self.setObjectName("annotateEditContextBar")
        allow_narrow_width(self)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        # Bar state. ``_mode`` is the rendered top-level state; selection
        # facts are stored from ``refresh`` so they survive a re-render
        # that an idle/session transition triggers.
        self._mode = "idle"
        self._has_selection = False
        self._has_target = True
        self._target: str | None = None
        self._clear_enabled = True
        self._add_disabled_reason: str | None = None
        self._edit_disabled_reason: str | None = None
        self._session_header_text = ""
        self._handle_provider: Callable[[str, int], str | None] | None = None

        self._build_ui()
        self._render()

    # -- Build -------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        # Identity / header line. One label carries the idle prompt, the
        # selection chip, and the active-session header; its styling
        # changes with the state so the eye lands on one anchor.
        self.header_label = QLabel(_IDLE_PROMPT, self)
        self.header_label.setObjectName("editContextHeaderLabel")
        self.header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header_label.setWordWrap(True)
        allow_narrow_width(self.header_label)
        layout.addWidget(self.header_label)
        # The header line carries the idle prompt, the selection chip, and
        # the active-session header; ``summary_label`` / ``empty_label``
        # name it from the selection-summary perspective.
        self.summary_label = self.header_label
        self.empty_label = self.header_label

        # Selection-state actions: Edit on a row of its own, Add new and
        # Deselect sharing the row under it. Three buttons side by side
        # leave each about 57 px in a dock at its narrowest, which cuts
        # all three captions; two rows give every caption room. A hidden
        # button gives its space to the one beside it, so the idle state's
        # lone Add new still spans the bar.
        self._selection_row = QGridLayout()
        self._selection_row.setSpacing(4)
        self.edit_button = set_button_role(QPushButton("Edit", self), "primary")
        self.edit_button.setObjectName("editContextEditButton")
        self.edit_button.clicked.connect(self.edit_requested.emit)
        self.add_new_button = set_button_role(
            QPushButton("Add new", self), "secondary"
        )
        self.add_new_button.setObjectName("editContextAddNewButton")
        self.add_new_button.clicked.connect(self.add_new_requested.emit)
        self.clear_button = set_button_role(QPushButton("Deselect", self), "secondary")
        self.clear_button.setObjectName("editContextClearButton")
        self.clear_button.clicked.connect(self.clear_requested.emit)
        for button in (self.edit_button, self.add_new_button, self.clear_button):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            allow_narrow_width(button)
        self._selection_row.addWidget(self.edit_button, 0, 0, 1, 2)
        self._selection_row.addWidget(self.add_new_button, 1, 0)
        self._selection_row.addWidget(self.clear_button, 1, 1)
        layout.addLayout(self._selection_row)
        # The idle ``Add new`` is the primary call to action, so it gets
        # its own full-width row. The same QPushButton serves both the
        # idle (primary) and selection (secondary) states; its role is
        # re-tagged per state.
        self._add_btn = self.add_new_button

        # Save-refusal banner (connectivity gate / training-write block).
        self.connectivity_banner = InlineBanner("", parent=self)
        self.connectivity_banner_label = self.connectivity_banner.message_label
        self._connectivity_radius_row = QHBoxLayout()
        self._connectivity_radius_row.setSpacing(4)
        self.connectivity_banner.add_layout(self._connectivity_radius_row)
        # The actions are stacked, one to a line. Side by side, the two or
        # three of them ("Split fragments", "Wrap fragments", "Keep
        # editing") get under 70 px each in a dock at its narrowest and
        # every caption is cut.
        self._connectivity_button_row = QVBoxLayout()
        self._connectivity_button_row.setSpacing(4)
        self.connectivity_banner.add_layout(self._connectivity_button_row)
        self.connectivity_banner.setVisible(False)
        layout.addWidget(self.connectivity_banner)

        # Active-session action row: Save / Discard.
        self._session_row = QHBoxLayout()
        self._session_row.setSpacing(4)
        self._done_btn = set_button_role(QPushButton("Save", self), "primary")
        self._done_btn.setToolTip("Keep this edit.")
        self._done_btn.clicked.connect(self.done_requested.emit)
        self._cancel_btn = set_button_role(
            QPushButton("Discard", self), "destructive"
        )
        self._cancel_btn.setToolTip("Discard all edits and revert the mask.")
        self._cancel_btn.clicked.connect(self.hide_connectivity_refusal)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        for button in (self._done_btn, self._cancel_btn):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            allow_narrow_width(button)
            self._session_row.addWidget(button)
        layout.addLayout(self._session_row)

    # -- Public API: selection summary -------------------------------

    def refresh(self, *, is_neutral: bool, clear_enabled: bool = True) -> None:
        """Update the stored selection facts and re-render if idle.

        ``is_neutral`` is True whenever the selection surface should be
        shown (idle or selection state); it is False only while an add
        session has taken over the surface. ``clear_enabled`` is False
        while a session is active, which withholds the Deselect control.
        """

        self._clear_enabled = bool(clear_enabled)
        self._has_selection = bool(self._positive_selected_ids())
        if self._mode != "session":
            self._render()

    # -- Public API: state entry -------------------------------------

    def show_idle(
        self,
        *,
        has_selection: bool,
        has_target: bool = True,
        target: str | None = None,
        add_disabled_reason: str | None = None,
        edit_disabled_reason: str | None = None,
    ) -> None:
        self._mode = "idle"
        self._has_selection = bool(has_selection)
        self._has_target = bool(has_target)
        self._target = target
        self._add_disabled_reason = add_disabled_reason
        self._edit_disabled_reason = edit_disabled_reason
        self._render()

    def show_session(self, *, header: str, session_active: bool = True) -> None:
        del session_active  # the bar's session row is governed by mode
        self._mode = "session"
        self._session_header_text = header
        self._render()

    def show_add_new(self, *, header: str, session_active: bool = True) -> None:
        self.show_session(header=header, session_active=session_active)

    # -- Public API: save-refusal banner -----------------------------

    def show_connectivity_refusal(
        self,
        *,
        instance_id: int,
        component_count: int,
        target: str,
        on_split: Callable[[], None],
        on_keep_editing: Callable[[], None],
        on_wrap_merge: Callable[[int], None] | None = None,
        initial_wrap_radius_px: int | None = None,
    ) -> None:
        """Show the Save-refusal banner.

        The banner stays visible until one of the action buttons is
        clicked. Each click invokes the supplied callback (which the
        coordinator wires to its split / dismiss handlers) and then
        hides the banner.

        When ``on_wrap_merge`` is supplied (nucleus targets only:
        cilium fragments cannot be wrap-merged because the resulting
        2-D blob's skeleton diameter is unrelated to cilium length), a
        third "Wrap fragments" button appears with a radius spinner
        pre-filled from ``initial_wrap_radius_px``.
        """

        message = disconnected_fragments_sentence(
            target, ((int(instance_id), int(component_count)),)
        )
        self.connectivity_banner_label.setText(message)
        self._set_connectivity_status(message)

        self._clear_connectivity_button_row()

        def _wrap(callback: Callable[[], None]) -> Callable[[], None]:
            def _handler() -> None:
                self.hide_connectivity_refusal()
                callback()

            return _handler

        split_btn = set_button_role(
            QPushButton(SPLIT_FRAGMENTS_ACTION, self.connectivity_banner), "primary"
        )
        # What the action does to the records of the object it splits is
        # read on hover, before the press.
        split_btn.setToolTip(f"{SPLIT_FRAGMENTS_TOOLTIP} {split_fragments_helper(target)}")
        split_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(split_btn)
        split_btn.clicked.connect(_wrap(on_split))
        self._connectivity_button_row.addWidget(split_btn)

        wrap_spin: DockSpinBox | None = None
        if on_wrap_merge is not None and target == "nucleus":
            wrap_label = QLabel("Wrap radius", self.connectivity_banner)
            wrap_label.setToolTip("How far the join reaches across the gap between pieces.")
            allow_narrow_width(wrap_label)
            self._connectivity_radius_row.addWidget(wrap_label)

            wrap_spin = DockSpinBox(self.connectivity_banner)
            wrap_spin.setObjectName("saveGateWrapRadiusSpin")
            wrap_spin.setRange(1, 64)
            wrap_spin.setSuffix(" px")
            wrap_spin.setValue(
                int(initial_wrap_radius_px)
                if initial_wrap_radius_px is not None
                else DEFAULT_WRAP_MERGE_RADIUS_PX
            )
            allow_narrow_width(wrap_spin)
            self._connectivity_radius_row.addWidget(wrap_spin)

            wrap_btn = set_button_role(
                QPushButton("Wrap fragments", self.connectivity_banner),
                "secondary",
            )
            wrap_btn.setObjectName("saveGateWrapMergeButton")
            wrap_btn.setToolTip(
                "Join the nucleus pieces by filling the gap between them, up to "
                "the wrap radius."
            )
            wrap_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            allow_narrow_width(wrap_btn)

            def _wrap_handler() -> None:
                radius_px = int(wrap_spin.value())
                self.hide_connectivity_refusal()
                on_wrap_merge(radius_px)

            wrap_btn.clicked.connect(_wrap_handler)
            self._connectivity_button_row.addWidget(wrap_btn)

        keep_btn = set_button_role(
            QPushButton("Keep editing", self.connectivity_banner), "secondary"
        )
        keep_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        allow_narrow_width(keep_btn)
        keep_btn.clicked.connect(_wrap(on_keep_editing))
        self._connectivity_button_row.addWidget(keep_btn)
        self.connectivity_banner.setVisible(True)

    def show_training_write_refusal(self, message: str) -> None:
        """Show a save-refusal message in the existing banner frame."""

        self._clear_connectivity_button_row()
        self.connectivity_banner_label.setText(message)
        self._set_connectivity_status(message)
        self.connectivity_banner.setVisible(True)

    def hide_connectivity_refusal(self) -> None:
        """Dismiss the save-refusal banner without acting on any button."""

        self.connectivity_banner_label.setText("")
        self._set_connectivity_status(None)
        self._clear_connectivity_button_row()
        self.connectivity_banner.setVisible(False)

    def _clear_connectivity_button_row(self) -> None:
        for row in (self._connectivity_radius_row, self._connectivity_button_row):
            while row.count():
                item = row.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

    # -- Rendering ---------------------------------------------------

    def _render(self) -> None:
        if self._mode == "session":
            self._render_session()
        elif self._has_selection:
            self._render_selection()
        else:
            self._render_idle()
        # Add new shares its row with Deselect; with Deselect hidden it
        # takes the whole row, as the lone idle action must.
        alone = self.clear_button.isHidden()
        self._selection_row.removeWidget(self.add_new_button)
        self._selection_row.addWidget(self.add_new_button, 1, 0, 1, 2 if alone else 1)

    def _render_idle(self) -> None:
        self.header_label.setText(_IDLE_PROMPT)
        self.header_label.setToolTip("")
        self._set_header_chip(active=False)
        self.edit_button.setVisible(False)
        self.clear_button.setVisible(False)
        self.clear_button.setEnabled(False)
        # The idle ``Add new`` is the primary call to action.
        self.add_new_button.setVisible(True)
        set_button_role(self.add_new_button, "primary")
        self._apply_add_new_enablement()
        self.connectivity_banner.setVisible(False)
        self._done_btn.setVisible(False)
        self._cancel_btn.setVisible(False)

    def _render_selection(self) -> None:
        ids = self._positive_selected_ids()
        joined = _names_joined([self._handle(value) for value in ids], self._kind_word())
        self.header_label.setText(f"{joined[:1].upper()}{joined[1:]} selected")
        self.header_label.setToolTip("")
        self._set_header_chip(active=True)

        single = len(ids) == 1
        # Edit acts on one object; with several selected the actions below
        # (Merge, Delete) are the ones that apply, so Edit is not shown.
        self.edit_button.setVisible(single)
        set_button_role(self.edit_button, "primary")
        if single:
            self.edit_button.setText(f"Edit {self._handle(ids[0])}")
        else:
            self.edit_button.setText("Edit")
        edit_ok = single and self._edit_disabled_reason is None
        self.edit_button.setEnabled(edit_ok)
        if self._edit_disabled_reason is not None:
            self.edit_button.setToolTip(
                active_voice_hint(f"edit this {self._target_noun()}", self._edit_disabled_reason)
            )
        elif not single:
            self.edit_button.setToolTip(
                active_voice_hint(
                    f"edit a {self._target_noun()}",
                    f"Select a single {self._target_noun()}",
                )
            )
        else:
            self.edit_button.setToolTip("")

        self.add_new_button.setVisible(True)
        set_button_role(self.add_new_button, "secondary")
        self._apply_add_new_enablement()

        self.clear_button.setVisible(self._clear_enabled)
        self.clear_button.setEnabled(self._clear_enabled)
        self.connectivity_banner.setVisible(False)
        self._done_btn.setVisible(False)
        self._cancel_btn.setVisible(False)

    def _render_session(self) -> None:
        # Colour the leading dot with the active "running" accent so it
        # reads as a live-session light rather than a typographic bullet.
        dot = (
            f'<span style="color: {tokens.status_glyph_running_color};">'
            "●</span>"
        )
        self.header_label.setText(f"{dot} {escape(self._session_header_text)}")
        # The canvas keys of an edit are read on hovering its header.
        self.header_label.setToolTip(SESSION_OPERATING_TIP)
        self._set_header_chip(active=False, session=True)
        self.edit_button.setVisible(False)
        self.add_new_button.setVisible(False)
        # Deselect is withheld during a session; exits are Save / Discard.
        self.clear_button.setVisible(False)
        self.clear_button.setEnabled(False)
        self._done_btn.setVisible(True)
        self._cancel_btn.setVisible(True)

    def _target_noun(self) -> str:
        """The kind of object the bar acts on, for its tooltips."""

        if not self._has_target:
            return "object"
        return "nucleus" if self._target == "nucleus" else "cilium"

    def _apply_add_new_enablement(self) -> None:
        if self._add_disabled_reason is not None:
            self.add_new_button.setEnabled(False)
            self.add_new_button.setToolTip(
                active_voice_hint(f"add a new {self._target_noun()}", self._add_disabled_reason)
            )
            return
        if not self._has_target:
            self.add_new_button.setEnabled(False)
            self.add_new_button.setToolTip(
                active_voice_hint("add a new object", NO_TARGET_ADD_BLOCKER)
            )
            return
        self.add_new_button.setEnabled(True)
        self.add_new_button.setToolTip("")

    # -- Styling -----------------------------------------------------

    def _set_header_chip(self, *, active: bool, session: bool = False) -> None:
        if active:
            tint = (
                tokens.selection_chip_tint_nucleus
                if self._state.active_annotate_target == "nucleus"
                else tokens.selection_chip_tint_cilium
            )
            self.header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.header_label.setStyleSheet(
                f"QLabel {{ background: {tint};"
                f" color: {self._theme_broker.colors.foreground};"
                f" font-weight: {tokens.section_header_font_weight};"
                f" font-size: {tokens.selection_chip_font_size_px}px;"
                f" padding: {tokens.selection_chip_padding_vertical_px}px"
                f" {tokens.selection_chip_padding_horizontal_px}px;"
                f" border-radius: {tokens.selection_chip_radius_px}px; }}"
            )
            self.setProperty("selection_bar_active", True)
        elif session:
            self.header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.header_label.setStyleSheet(
                "QLabel {"
                f" font-weight: {tokens.section_header_font_weight};"
                f" font-size: {tokens.section_header_font_size_px}px;"
                " padding: 2px; }"
            )
            self.setProperty("selection_bar_active", False)
        else:
            self.header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.header_label.setStyleSheet(
                f"QLabel {{ color: {self._theme_broker.colors.muted};"
                f" font-weight: {tokens.section_header_font_weight};"
                f" font-size: {tokens.section_header_font_size_px}px;"
                " padding: 2px; }"
            )
            self.setProperty("selection_bar_active", False)
        self.setStyleSheet(self._bar_stylesheet())

    def _bar_stylesheet(self) -> str:
        # The active fill comes from the dock stylesheet, resolved per
        # theme; the bar only clears itself when no selection is active.
        return (
            'QWidget#annotateEditContextBar[selection_bar_active="false"] {'
            " background: transparent;"
            " border: 0px;"
            "}"
        )

    # -- Helpers -----------------------------------------------------

    def _positive_selected_ids(self) -> tuple[int, ...]:
        return tuple(
            int(value)
            for value in (self._state.selected_ids or ())
            if int(value) > 0
        )

    def _kind_word(self) -> str:
        return "nucleus" if self._selection_kind() == "nucleus" else "cilium"

    def _selection_kind(self) -> str:
        """Whether the selection holds nuclei or cilia.

        The mask target says so while one is picked. An object picked for
        link or basal-body review leaves no target picked; the kind is then
        the one the review made active.
        """

        target = self._state.active_annotate_target
        if target in {"cilium", "nucleus"}:
            return target
        selection = getattr(self._state, "selection", None)
        if (
            selection is not None
            and selection.active_nucleus_object_id is not None
            and selection.active_cilium_id is None
        ):
            return "nucleus"
        return "cilium"

    def set_handle_provider(self, provider: Callable[[str, int], str | None] | None) -> None:
        """Name selected objects with ``provider(kind, id)`` where it gives a name.

        Parent links numbers objects by handles of its own, painted on the
        canvas badges and listed in its queue; while it is open the bar uses
        them, so one object has one name on the screen. ``None`` from the
        provider falls back to the stored id.
        """

        self._handle_provider = provider

    def _handle(self, instance_id: int) -> str:
        kind = self._selection_kind()
        provider = self._handle_provider
        named = provider(kind, int(instance_id)) if provider is not None else None
        if named:
            return handle_in_words(named)
        return f"{self._kind_word()} {instance_id}"
