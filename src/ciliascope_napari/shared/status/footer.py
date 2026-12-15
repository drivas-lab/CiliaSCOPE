"""State-prioritized dock-bottom status footer."""

from __future__ import annotations

from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QLabel

# One ordered table of (source, tier) pairs. Ordering is priority, highest
# first: when more than one source has an active message, ``render`` shows
# the first one it finds here. Keeping priority and tier in a single table
# means a source cannot be added to one and forgotten in the other.
_STATUS_SOURCES: tuple[tuple[str, str], ...] = (
    ("lifecycle_guard", "warning"),
    ("runtime_error", "warning"),
    ("precondition_blocker", "warning"),
    ("export_blocker", "neutral"),
    ("connectivity_refusal", "warning"),
    # Durable corpus and training events (registration completed, batch action
    # queued, ledger persistence). Outranks transient toasts so a
    # registration confirmation is not paved over by an inference tick.
    ("training_event", "neutral"),
    ("inference_progress", "neutral"),
    ("analysis_progress", "neutral"),
    ("transient_action", "neutral"),
    # How far the reading of a newly opened folder's image files has got.
    # Last: it is background progress, and any error, refusal or
    # confirmation of what the person just did is shown over it.
    ("folder_reading", "neutral"),
)

_STATUS_PRIORITY = tuple(source for source, _tier in _STATUS_SOURCES)
_STATUS_TIERS = dict(_STATUS_SOURCES)

# How long a passing line stays: long enough to read it. Three seconds,
# and three tenths of a second more per word, but never more than fifteen.
_READING_BASE_MS = 3000
_READING_PER_WORD_MS = 300
_READING_MAX_MS = 15000


def reading_time_ms(text: str) -> int:
    """How long a passing footer line of ``text`` stays before it clears."""

    words = len((text or "").split())
    return min(_READING_BASE_MS + _READING_PER_WORD_MS * words, _READING_MAX_MS)


def tier_for_source(source: str) -> str | None:
    """Return the rendering tier for a footer status source, or ``None``."""

    return _STATUS_TIERS.get(source)


def status_source_has_click_affordance(source: str | None) -> bool:
    return source is not None and tier_for_source(source) == "warning"


def save_scoped_export_blocker_message(
    message: str | None,
    save_tab_active: bool,
) -> str | None:
    text = (message or "").strip()
    if not text or not save_tab_active:
        return None
    return text


def elide_at_word(metrics, text: str, width: int) -> str:
    """Cut ``text`` to whole words that fit in ``width``, ending with an ellipsis.

    Qt's own right-elision cuts inside a word, which leaves the footer
    reading "Discard remove..." with the verb lost. Dropping whole words
    keeps every shown word intact.

    One long word can defeat that: a line whose second word is a file or
    image name wider than the room left would be cut to its first word
    alone ("Saved…"), with most of the line empty. When the word that did
    not fit is such a name (it holds a digit, an underscore, a dot or a
    path separator) and the whole words that fit are a single word, or
    fill less than half of ``width``, the line is cut inside that name, so
    it shows as much of itself as there is room for. A word of the
    sentence itself is never cut ("CiliaML's w…" says nothing).
    """

    if metrics.horizontalAdvance(text) <= width:
        return text
    words = text.split(" ")
    kept = len(words)
    candidate = ""
    while kept > 1:
        kept -= 1
        candidate = " ".join(words[:kept]).rstrip(",;:") + "…"
        if metrics.horizontalAdvance(candidate) <= width:
            break
    else:
        # Not even the first word fits.
        return metrics.elidedText(text, Qt.ElideRight, width)
    if not _is_a_name(words[kept]):
        return candidate
    if kept > 1 and 2 * metrics.horizontalAdvance(candidate) >= width:
        return candidate
    # The words kept, then as much of the name as fits.
    return metrics.elidedText(text, Qt.ElideRight, width)


def _as_sentence(text: str) -> str:
    """``text`` ending as a sentence, so that another can follow it on the line."""

    return text if text.endswith((".", "!", "?", "…")) else f"{text}."


def _is_a_name(word: str) -> bool:
    """Whether a word is a file or image name rather than a word of the sentence."""

    return any(character.isdigit() or character in "_./\\" for character in word)


class StatusFooterClickLabel(QLabel):
    """QLabel that emits ``clicked`` and toggles the cursor when armed.

    The dock status footer is the rendering surface for the
    :class:`StatusAggregator`. When the active source is a warning
    tier the label becomes a click target that opens the full-message
    popover. A line of any tier that is drawn shortened is a click target
    too, so the part cut off can always be read; a neutral line that fits
    stays a passive readout. ``set_clickable`` is driven by the widget's
    footer affordance refresh after every aggregator change so the cursor
    and click behaviour follow the active source rather than the message
    text.
    """

    clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__("", parent)
        self._clickable = False
        self._elided = False
        self._full_text = ""

    def set_clickable(self, clickable: bool) -> None:
        self._clickable = bool(clickable)
        self._render_status_text()

    def is_clickable(self) -> bool:
        return self._clickable

    def is_elided(self) -> bool:
        """Whether the line is drawn shortened, so part of it can only be read on a click."""

        return self._elided

    def _refresh_cursor(self) -> None:
        if self._clickable or self._elided:
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.unsetCursor()

    def setText(self, text: str) -> None:
        self._full_text = text
        self._render_status_text()

    def text(self) -> str:
        """The whole line the footer was given, whatever part of it fits on screen.

        What is drawn is cut to the label's width at the moment; a reader of
        the footer's message must not get a line cut to a width the label
        had before it was laid out. :meth:`drawn_text` is what is on screen.
        """

        return self._full_text

    def drawn_text(self) -> str:
        """The line as it is drawn: whole when it fits, else cut at a word with an ellipsis."""

        return QLabel.text(self)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_status_text()

    def showEvent(self, event) -> None:
        # A line set while the label was hidden was drawn uncut, and one set
        # before the dock was laid out was cut to a width the label no longer
        # has; either way it is drawn again for the width it is shown at.
        super().showEvent(event)
        self._render_status_text()

    def _render_status_text(self) -> None:
        self._elided = False
        self._draw_status_text()
        self._refresh_cursor()

    def _draw_status_text(self) -> None:
        if not self._full_text:
            QLabel.setText(self, "")
            return

        one_line = " ".join(self._full_text.splitlines())
        if not self.isVisible():
            QLabel.setText(self, one_line)
            return

        available_width = self.contentsRect().width()
        if available_width <= 0:
            QLabel.setText(self, one_line)
            return

        metrics = self.fontMetrics()
        if metrics.horizontalAdvance(one_line) <= available_width:
            QLabel.setText(self, one_line)
            return

        self._elided = True
        if not self._clickable:
            QLabel.setText(self, elide_at_word(metrics, one_line, available_width))
            return

        chevron = " ›"
        chevron_width = metrics.horizontalAdvance(chevron)
        elide_width = max(0, available_width - chevron_width)
        QLabel.setText(
            self,
            f"{elide_at_word(metrics, one_line, elide_width)}{chevron}",
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (self._clickable or self._elided) and event.button() == Qt.LeftButton:
            event.accept()
            self.clicked.emit()
            return
        super().mousePressEvent(event)


class StatusAggregator(QObject):
    """Render the highest-priority active status source into a QLabel."""

    def __init__(
        self,
        label: QLabel,
        *,
        idle_text: str = "",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._idle_text = idle_text
        self._sources: dict[str, str] = {}
        # The whole of a message whose line in the footer is a shortened
        # form, by source; the footer's tooltip shows it.
        self._full_texts: dict[str, str] = {}
        self._active_source: str | None = None
        # The line and full text of the action the transient slot reports, kept
        # while it shows so that a confirmation of what followed (a save after
        # a run) is added after it rather than putting it out of sight.
        self._transient_action: tuple[str, str] | None = None
        self._label.destroyed.connect(self._on_label_destroyed)
        self._transient_timer = QTimer(self)
        self._transient_timer.setSingleShot(True)
        self._transient_timer.timeout.connect(self._clear_transient)
        self.render()

    def active_source(self) -> str | None:
        """Return the source whose message is currently rendered, or ``None``."""

        return self._active_source

    def active_message(self) -> str | None:
        """Return the rendered message, or ``None`` when the footer is idle."""

        if self._active_source is None:
            return None
        return self._sources.get(self._active_source)

    def active_full_text(self) -> str | None:
        """The rendered message in full, or ``None`` when the footer is idle.

        The whole sentence where the source gave one beside a shortened
        line, otherwise the line itself.
        """

        if self._active_source is None:
            return None
        return self._full_texts.get(self._active_source) or self._sources.get(
            self._active_source
        )

    def message_for(self, source: str) -> str | None:
        return self._sources.get(source)

    def _on_label_destroyed(self, *_args: object) -> None:
        self._transient_timer.stop()
        self._label = None

    def _clear_transient(self) -> None:
        self._transient_action = None
        self.clear_source("transient_action")

    def clear_transient(self) -> None:
        """Withdraw the action line, with any timer that would have cleared it later.

        For when what the line reports no longer concerns what is on screen.
        """

        self._transient_timer.stop()
        self._clear_transient()

    def set_source(
        self, source: str, message: str | None, full_text: str | None = None
    ) -> None:
        """Set or clear the message of ``source``.

        ``full_text`` is the whole of a message that ``message`` gives in a
        shortened form. The footer holds one line, so a long reason is cut
        there; its tooltip is where the whole reason is read.
        """

        if source not in _STATUS_PRIORITY:
            raise ValueError(f"unknown status source {source!r}")
        text = (message or "").strip()
        whole = (full_text or "").strip()
        if text:
            self._sources[source] = text
        else:
            self._sources.pop(source, None)
        if text and whole:
            self._full_texts[source] = whole
        else:
            self._full_texts.pop(source, None)
        self.render()

    def clear_source(self, source: str) -> None:
        self.set_source(source, None)

    def set_transient(
        self,
        message: str,
        *,
        clear_after_ms: int | None = None,
        full_text: str | None = None,
        action: bool = False,
    ) -> None:
        """Show ``message`` for a while; ``full_text`` is its unshortened form, for the tooltip.

        With ``action`` the message reports what an action did (a run's
        result), and a :meth:`confirm_transient` that follows while it shows
        keeps it in view. ``clear_after_ms`` left out gives the line the
        time it takes to read (:func:`reading_time_ms`).
        """

        if clear_after_ms is None:
            clear_after_ms = reading_time_ms(message)
        self._transient_timer.stop()
        self.set_source("transient_action", message, full_text)
        text = (message or "").strip()
        self._transient_action = (
            (text, (full_text or "").strip() or text) if action and text else None
        )
        if clear_after_ms > 0:
            self._transient_timer.start(int(clear_after_ms))

    def confirm_transient(
        self,
        message: str,
        *,
        after_action: str,
        full_text: str | None = None,
        clear_after_ms: int | None = None,
    ) -> None:
        """Confirm something that followed an action, without hiding the action's line.

        While the transient slot shows an action's line (see
        :meth:`set_transient`), the footer keeps that line and adds
        ``after_action`` after it, and the tooltip holds the action's whole
        line followed by ``full_text``: a save that lands in the same second
        as a run's result would otherwise replace the only line saying what
        the run did. With no action line showing, ``message`` is shown on its
        own, as :meth:`set_transient` would.
        """

        action = self._transient_action
        showing = self._sources.get("transient_action") or ""
        if action is None or not showing.startswith(action[0]):
            # No action line, or another message has taken the slot since.
            self.set_transient(message, clear_after_ms=clear_after_ms, full_text=full_text)
            return
        line, whole = action
        self._transient_timer.stop()
        shown = f"{_as_sentence(line)} {after_action}"
        self.set_source(
            "transient_action",
            shown,
            f"{_as_sentence(whole)} {(full_text or '').strip() or message}",
        )
        if clear_after_ms is None:
            clear_after_ms = reading_time_ms(shown)
        if clear_after_ms > 0:
            self._transient_timer.start(int(clear_after_ms))

    def withdraw_confirmation(self, full_text: str) -> None:
        """Take down a confirmation that no longer holds, keeping the action line before it.

        A save's confirmation ("Saved: 27 cilia, 27 links.") describes the
        image as it was written, and the next edit makes it untrue before the
        next save lands. ``full_text`` is the confirmation's whole text as
        given to :meth:`confirm_transient`. Shown after an action's line, the
        confirmation is dropped and the action's line shows alone again; shown
        on its own, the slot clears. A slot holding anything else is left as
        it is.
        """

        whole = (full_text or "").strip()
        shown_whole = self._full_texts.get("transient_action") or ""
        if not whole or not shown_whole.endswith(whole):
            return
        action = self._transient_action
        if action is not None and shown_whole != whole:
            line, action_whole = action
            self.set_source("transient_action", line, action_whole)
            return
        self._transient_timer.stop()
        self._clear_transient()

    def render(self) -> None:
        if self._label is None:
            return
        for source in _STATUS_PRIORITY:
            message = self._sources.get(source)
            if message:
                self._set_label_tier(_STATUS_TIERS[source])
                self._active_source = source
                try:
                    self._label.setText(message)
                    self._label.setToolTip(self._full_texts.get(source) or message)
                except RuntimeError:
                    self._label = None
                return
        self._set_label_tier("idle")
        self._active_source = None
        if self._label is None:
            return
        try:
            self._label.setText(self._idle_text)
            self._label.setToolTip("")
        except RuntimeError:
            self._label = None

    def _set_label_tier(self, tier: str) -> None:
        if self._label is None:
            return
        try:
            if self._label.property("ciliascope_status_tier") == tier:
                return
        except RuntimeError:
            self._label = None
            return
        try:
            self._label.setProperty("ciliascope_status_tier", tier)
            style = self._label.style()
            style.unpolish(self._label)
            style.polish(self._label)
            self._label.update()
        except RuntimeError:
            self._label = None
