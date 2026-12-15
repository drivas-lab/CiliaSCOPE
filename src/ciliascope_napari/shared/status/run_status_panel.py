"""One row per image while objects are being found or measured.

A folder run reports :class:`~ciliascope.batch.progress.FieldProgress`
events; this panel keeps a row per field, updated in place, a header with
the settled count, a progress bar of images settled, a stop button labelled
by its real granularity (the driver stops between fields, never mid-field),
and after the run a one-line tally with the two next steps.

A run over one image shows that image's row throughout. A run over several
shows only the rows a person acts on: the image being worked on while the
run goes, and every image that failed or was skipped, which opens when
clicked. The done images are counted in the header and the tally; a row for
each of them would push the page's controls hundreds of lines down.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.batch.progress import FieldProgress, estimate_folder_time
from ciliascope.batch.records import NO_PACKAGE_TO_MEASURE
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, configure_wrapping_label
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.run_end_words import STOPPED_BY_YOU, run_end_word

_SETTLED = frozenset({"done", "failed", "skipped", "reused"})

_PHASE_WORDS = {
    "predicting": "finding",
    "measuring": "measuring",
    "planning": "planning",
    "summary": "summary",
    "cancelled": STOPPED_BY_YOU,
    "reused": "already done",
    "done": "done",
    "failed": "failed",
    "skipped": "skipped",
}

NEXT_STEPS: tuple[tuple[str, str], ...] = (
    ("Next: check masks", "annotate"),
    ("Next: measure", "measure"),
)
"""What follows a run that found objects."""

NEXT_STEPS_AFTER_MEASURE: tuple[tuple[str, str], ...] = (
    ("Compare groups ›", "compare"),
)
"""What follows a run that measured; measuring again is not a next step."""

_MEASUREMENT_TERMINAL_STATUSES = frozenset(
    {"complete", "partial", "failed", "cancelled"}
)


# Said of a field that failed with no sentence of its own: its error code
# names the failure to a program, and the session log holds the detail.
_FAILED_WITHOUT_A_REASON = (
    "the image could not be processed; details are in the session log"
)


def _is_code(text: str) -> bool:
    """Whether ``text`` is an error code (``CHILD_PROCESS_FAILED``) rather than words."""

    code_like = "_" in text or text.isupper()
    return bool(text) and code_like and " " not in text and text.replace("_", "").isalpha()


def _why(event: FieldProgress) -> str:
    """Why a field failed or was skipped, in the words a person reads.

    A failure that carries a sentence saying why is given by that sentence;
    its error code identifies the failure to a program and is never shown.
    A failure with only a code says so in plain words. A skip's reason is
    already words (``no pixel size``, ``no masks to measure``), and a skip
    that carries a sentence about this one image (which of its channels has
    no stain) is given by the sentence.
    """

    if event.phase in ("failed", "skipped") and event.message and event.message.strip():
        # The reason is a sentence and keeps its full stop.
        sentence = event.message.strip()
        return sentence if sentence.endswith((".", "!", "?")) else f"{sentence}."
    detail = (event.detail or "").strip()
    if event.phase == "failed" and (not detail or _is_code(detail)):
        return _FAILED_WITHOUT_A_REASON
    return detail.rstrip(".")


class _ImageRow(QLabel):
    """One image's row; a failed or skipped image's row opens the image."""

    activated = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._openable = False

    def set_openable(self, openable: bool) -> None:
        self._openable = bool(openable)
        font = self.font()
        font.setUnderline(self._openable)
        self.setFont(font)
        if self._openable:
            self.setCursor(QCursor(Qt.PointingHandCursor))
            self.setFocusPolicy(Qt.TabFocus)
        else:
            self.unsetCursor()
            self.setFocusPolicy(Qt.NoFocus)

    def is_openable(self) -> bool:
        return self._openable

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._openable and event.button() == Qt.LeftButton:
            self.activated.emit()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._openable and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.activated.emit()
            return
        super().keyPressEvent(event)


def _counted(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _duration(seconds: float) -> str:
    if seconds < 1:
        return "<1 s"
    if seconds < 90:
        return f"{seconds:.0f} s"
    # The unit is chosen after rounding, so 59.97 min reads "1 h", not "60 min".
    minutes = round(seconds / 60, 1)
    if minutes < 60:
        return f"{minutes:g} min"
    return f"{round(seconds / 3600, 1):g} h"


def _unbroken(reading: str) -> str:
    return reading.replace(" ", "\u00a0")


def _row_text(label: str, event: FieldProgress | None) -> str:
    if event is None:
        return f"{label} · queued"
    parts = [label, _PHASE_WORDS.get(event.phase, event.phase)]
    if event.phase in ("failed", "skipped") and (event.detail or event.message):
        parts.append(_why(event))
    if event.phase in ("done", "reused"):
        if event.nucleus_count is not None:
            parts.append(_counted(event.nucleus_count, "nucleus", "nuclei"))
        if event.cilium_count is not None:
            parts.append(_counted(event.cilium_count, "cilium", "cilia"))
        if event.phase == "done" and event.elapsed_seconds is not None and event.elapsed_seconds > 0:
            parts.append(_duration(event.elapsed_seconds).replace(" ", "\u00a0"))
    return " · ".join(parts)


class RunStatusPanel(QWidget):
    changed = Signal()
    """The header line, a row, or the run state changed."""

    def __init__(
        self,
        *,
        on_stop: Callable[[], None] | None = None,
        on_next: Callable[[str], None] | None = None,
        on_open_image: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """``on_open_image`` is given a failed or skipped image's sample id
        when its row is clicked; without it those rows are plain text."""

        super().__init__(parent)
        self._on_stop = on_stop
        self._on_next = on_next
        self._on_open_image = on_open_image
        self._verb = "Finding objects"
        self._total = 0
        self._order: list[str] = []
        self._events: dict[str, FieldProgress] = {}
        self._rows: dict[str, _ImageRow] = {}
        self._labels: dict[str, str] = {}
        self._running = False
        # The image the run is working on: the last one reported and not
        # yet settled.
        self._current: str | None = None
        self._failure: str | None = None
        self._terminal_status: str | None = None
        self._rows_shown = True
        self._current_row_only = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.dense_row_gap_px)

        self._head_host = QWidget(self)
        head = QHBoxLayout(self._head_host)
        head.setContentsMargins(0, 0, 0, 0)
        self.header_label = QLabel("", self)
        self.header_label.setProperty("ciliascope_text_role", "helper")
        configure_wrapping_label(self.header_label)
        head.addWidget(self.header_label, 1)
        self.stop_button = set_button_role(
            QPushButton("Stop after this image", self), "secondary"
        )
        self.stop_button.setToolTip(
            "Finish the image being worked on, then stop. Images already "
            "done keep their results."
        )
        self.stop_button.clicked.connect(self._stop_clicked)
        head.addWidget(self.stop_button, 0)
        layout.addWidget(self._head_host)

        # Images settled of the run's images, for a run over several; the
        # header line, here or in the folder strip, says the same count.
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        allow_narrow_width(self.progress_bar)
        layout.addWidget(self.progress_bar)

        self._rows_host = QWidget(self)
        self._rows_layout = QVBoxLayout(self._rows_host)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        allow_narrow_width(self._rows_host)
        layout.addWidget(self._rows_host)

        self.completion_label = QLabel("", self)
        self.completion_label.setProperty("ciliascope_text_role", "helper")
        self.completion_label.setWordWrap(True)
        allow_narrow_width(self.completion_label)
        layout.addWidget(self.completion_label)

        next_row = QHBoxLayout()
        next_row.setContentsMargins(0, 0, 0, 0)
        self._next_keys: list[str] = [key for _text, key in NEXT_STEPS]
        self.next_buttons: tuple[QPushButton, ...] = tuple(
            set_button_role(QPushButton(text, self), "secondary")
            for text, _key in NEXT_STEPS
        )
        for position, button in enumerate(self.next_buttons):
            allow_narrow_width(button)
            button.clicked.connect(
                lambda _checked=False, position=position: self._next_clicked(position)
            )
            next_row.addWidget(button)
        layout.addLayout(next_row)

        self._show_idle()

    # -- run lifecycle --------------------------------------------------------

    def begin(
        self,
        *,
        total: int,
        sample_ids: Sequence[str],
        verb: str = "Finding objects",
        labels: dict[str, str] | None = None,
    ) -> None:
        """Start a run over ``sample_ids``; every row begins queued.

        ``labels`` maps a sample id to the short name its row shows (the
        field prefix); a folder-qualified sample id would not fit the dock.
        """

        self._verb = verb
        self._total = int(total)
        self._failure = None
        self._terminal_status = None
        self._events.clear()
        self._labels = dict(labels or {})
        self._apply_next_steps(
            NEXT_STEPS_AFTER_MEASURE if verb.lower().startswith("measur") else NEXT_STEPS
        )
        for label in self._rows.values():
            self._rows_layout.removeWidget(label)
            label.deleteLater()
        self._rows.clear()
        self._order = list(sample_ids)
        self._current = None
        for sample_id in self._order:
            label = self._row_label(sample_id)
            label.setText(_row_text(self._label_for(sample_id), None))
            self._rows_layout.addWidget(label)
            self._rows[sample_id] = label
        self._running = True
        self.completion_label.setVisible(False)
        for button in self.next_buttons:
            button.setVisible(False)
        self.stop_button.setVisible(True)
        self.stop_button.setEnabled(True)
        self.stop_button.setText("Stop after this image")
        self._rows_host.setVisible(self._rows_shown)
        self._refresh_header()
        self._refresh_rows()
        self.setVisible(True)
        self.changed.emit()

    def _row_label(self, sample_id: str) -> _ImageRow:
        """One image's row. It wraps, so a failure's whole reason stays readable
        in the narrow dock rather than running past its edge."""

        label = _ImageRow(self._rows_host)
        label.setProperty("ciliascope_text_role", "helper")
        label.setWordWrap(True)
        allow_narrow_width(label)
        label.activated.connect(lambda sample_id=sample_id: self._open_image(sample_id))
        return label

    def on_event(self, event: FieldProgress) -> None:
        """Update one field's row in place; run-level messages refresh the header."""

        if event.phase == "cancelled" and self._failure is None:
            # A stop the user asked for, between images or on the one image
            # of a live run, is not a clean finish: the tally must say how
            # many images the run never reached, and that the user stopped it.
            self._failure = STOPPED_BY_YOU
        if not event.sample_id:
            self._refresh_header()
            return
        self._events[event.sample_id] = event
        label = self._rows.get(event.sample_id)
        if label is None:
            label = self._row_label(event.sample_id)
            self._rows_layout.addWidget(label)
            self._rows[event.sample_id] = label
            self._order.append(event.sample_id)
        text = _row_text(self._label_for(event.sample_id), event)
        label.setText(text)
        label.setToolTip(text)
        self._current = event.sample_id if event.phase not in _SETTLED else self._current
        self._refresh_header()
        self._refresh_rows()
        self.changed.emit()

    def fail(self, message: str) -> None:
        """The run stopped on an error before it settled every image; the
        tally names the stop so it does not read as a clean finish."""

        self._failure = message

    def set_terminal_status(self, status: str) -> None:
        """Set the measurement driver's exact terminal classification."""

        if status not in _MEASUREMENT_TERMINAL_STATUSES:
            raise ValueError(f"unknown measurement terminal status {status!r}")
        self._terminal_status = status
        self._refresh_header()
        self.changed.emit()

    def finish(self) -> None:
        """Close the run: hide the stop button, show the tally and next steps."""

        self._running = False
        self._current = None
        self.stop_button.setVisible(False)
        self._refresh_rows()
        self.completion_label.setText(self.completion_text())
        self.completion_label.setVisible(True)
        can_advance = not self.failed_before_any_image_started() and (
            not self._verb.lower().startswith("measur")
            or self._terminal_status == "complete"
        )
        for button, key in zip(self.next_buttons, self._next_keys):
            button.setVisible(bool(key) and can_advance)
        self._refresh_header()
        self.changed.emit()

    def reset(self) -> None:
        """Forget the last run: another folder is open, and its rows and
        tally would otherwise follow the user there."""

        if self._running:
            return
        self._order = []
        self._current = None
        self._events.clear()
        self._failure = None
        self._terminal_status = None
        self._labels = {}
        for label in self._rows.values():
            self._rows_layout.removeWidget(label)
            label.deleteLater()
        self._rows.clear()
        self.completion_label.setText("")
        self._show_idle()
        self.changed.emit()

    # -- readouts ------------------------------------------------------------

    def row_shown(self, sample_id: str) -> bool:
        """Whether the image's row is on the panel (see the module docstring)."""

        label = self._rows.get(sample_id)
        return label is not None and not label.isHidden() and not self._rows_host.isHidden()

    def row_opens_image(self, sample_id: str) -> bool:
        """Whether clicking the image's row opens the image."""

        label = self._rows.get(sample_id)
        return label is not None and label.is_openable()

    def open_row(self, sample_id: str) -> None:
        """Act as a click on the image's row."""

        label = self._rows.get(sample_id)
        if label is not None and label.is_openable():
            label.activated.emit()

    def row_text(self, sample_id: str) -> str:
        label = self._rows.get(sample_id)
        if label is not None:
            return label.text()
        return _row_text(self._label_for(sample_id), self._events.get(sample_id))

    def _label_for(self, sample_id: str) -> str:
        return self._labels.get(sample_id, sample_id)

    def header_text(self) -> str:
        return self.header_label.text()

    def completion_text(self) -> str:
        if self.failed_before_any_image_started():
            return f"No image was started: {self._failure}"
        settled = [e for e in self._events.values() if e.phase in _SETTLED]
        images = sum(1 for e in settled if e.phase in ("done", "reused"))
        failed = sum(1 for e in settled if e.phase == "failed")
        skipped = sum(1 for e in settled if e.phase == "skipped")
        cilia = sum(e.cilium_count or 0 for e in settled)
        nuclei = sum(e.nucleus_count or 0 for e in settled)
        noun = "image" if images == 1 else "images"
        text = (
            f"{images} {noun} · {_counted(cilia, 'cilium', 'cilia')} · "
            f"{_counted(nuclei, 'nucleus', 'nuclei')} · {failed} failed"
        )
        if skipped:
            text += f" · {skipped} skipped"
            # A skipped image is not counted as failed, but it is not done
            # either: a run that skipped every image did nothing and the
            # header calls it failed. When every skip had the same cause,
            # no masks to measure, the line names it, so the header's
            # word is read with its reason.
            reasons = {e.detail for e in settled if e.phase == "skipped"}
            if reasons == {NO_PACKAGE_TO_MEASURE}:
                text += f" ({NO_PACKAGE_TO_MEASURE})"
                if images == 0 and not failed:
                    text += ", so nothing was measured"
        if self._failure:
            unsettled = max(self._expected_total() - len(settled), 0)
            if self._failure == STOPPED_BY_YOU:
                if unsettled:
                    text += f" · {unsettled} not done, {STOPPED_BY_YOU}"
            elif unsettled:
                text += f" · {unsettled} not done: {self._failure}"
            else:
                text += f" · finished with errors: {self._failure}"
        return text

    def set_head_visible(self, visible: bool) -> None:
        """Show or hide the progress line and its stop button.

        While the folder strip above the dock carries the same line and its
        own stop button, the panel keeps only its per-image rows, so the
        progress is said once.
        """

        self._head_host.setVisible(bool(visible))

    def set_rows_visible(self, visible: bool, *, current_while_running: bool = False) -> None:
        """Show or hide the row per image.

        A surface whose result lists the images the run left out, and holds
        every image's outcome in a table, keeps only the progress line, its
        count and the stop button; a row per image would only push that
        result down the page. With ``current_while_running`` such a surface
        still shows the one row of the image being worked on while the run
        goes, so a person waiting on it sees which image it has reached;
        the row goes when the run ends.
        """

        self._rows_shown = bool(visible)
        self._current_row_only = not self._rows_shown and bool(current_while_running)
        self._rows_host.setVisible(self._rows_shown)
        self._refresh_rows()

    def is_running(self) -> bool:
        return self._running

    def failed_before_any_image_started(self) -> bool:
        """Whether the shown run ended on an error before any image work was reported.

        This includes both a planning refusal and an error such as a model
        failing to load. An image's in-progress event counts as work, even
        if it never settled. A user-requested stop remains a separate result,
        and so does a measurement whose record states how it ended: that
        run was made, and its header names the end its record gives.
        """

        return (
            not self._running
            and bool(self._failure)
            and self._failure != STOPPED_BY_YOU
            and not self._events
            and self._terminal_status is None
        )

    # -- internals -----------------------------------------------------------

    def _settled_count(self) -> int:
        return sum(1 for e in self._events.values() if e.phase in _SETTLED)

    def _expected_total(self) -> int:
        # A run can report an image the roster did not name (a field found
        # on disk after the roster was taken); the total grows with it.
        return max(self._total, len(self._order))

    def _refresh_rows(self) -> None:
        """Show the rows a person acts on, and make the openable ones open."""

        several = self._expected_total() > 1
        failed_before_start = self.failed_before_any_image_started()
        for sample_id, label in self._rows.items():
            event = self._events.get(sample_id)
            phase = event.phase if event is not None else None
            needs_a_look = phase in ("failed", "skipped")
            label.set_openable(needs_a_look and self._on_open_image is not None)
            if label.is_openable():
                label.setToolTip(f"{label.text()}\nClick to open this image.")
            working_on = self._running and sample_id == self._current
            if self._current_row_only:
                label.setVisible(working_on and phase not in _SETTLED)
                continue
            label.setVisible(
                not failed_before_start and (not several or needs_a_look or working_on)
            )
        if self._current_row_only:
            self._rows_host.setVisible(
                any(not label.isHidden() for label in self._rows.values())
            )
        self.progress_bar.setVisible(self._running and several)
        self.progress_bar.setRange(0, max(self._expected_total(), 1))
        self.progress_bar.setValue(self._settled_count())

    def _open_image(self, sample_id: str) -> None:
        if self._on_open_image is not None:
            self._on_open_image(sample_id)

    def _refresh_header(self) -> None:
        if self.failed_before_any_image_started():
            self.header_label.setText(self._completed_verb())
            return
        if not self._order and not self._running:
            self.header_label.setText("")
            return
        if self._running:
            # While the run goes, the count is progress: images settled.
            settled, total = self._settled_count(), self._expected_total()
            # Each reading keeps its words together (no-break spaces) when the
            # Stop button leaves room for only one reading per line.
            count = _unbroken(f"{settled}/{_counted(total, 'image', 'images')}")
            text = f"{self._verb} · {count}"
            estimate = estimate_folder_time(self._events.values(), remaining=total - settled)
            if estimate is not None:
                average, left = estimate
                text += f" · {_unbroken(_duration(average) + '/image')}"
                if left >= 1:
                    text += f" · {_unbroken('about ' + _duration(left) + ' left')}"
                elif left > 0:
                    text += f" · {_unbroken('under 1 s left')}"
        else:
            # Once it has ended, the count is what the run did: images
            # measured (or found) against the folder, as the Measure tab
            # says it; a skipped or failed image is not counted.
            done = sum(
                1 for e in self._events.values() if e.phase in ("done", "reused")
            )
            text = f"{self._completed_verb()} · {done}/{self._expected_total()}"
        self.header_label.setText(text)

    def _completed_verb(self) -> str:
        lowered = self._verb.lower()
        status = self._terminal_status or self._status_from_rows()
        # The record's terminal word, read as a person says how a run ended.
        word = "not started" if self.failed_before_any_image_started() else run_end_word(status)
        if lowered.startswith("find"):
            return f"Find objects: {word}"
        if lowered.startswith("measur"):
            # A run that measured images, all or some, says so; the result
            # line on Measure says which were left out and why.
            if status in ("complete", "partial") and not self.failed_before_any_image_started():
                return "Measured"
            return f"Measurement: {word}"
        return f"{self._verb}: {word}"

    def _status_from_rows(self) -> str:
        """The run's terminal word when the run record's was not given.

        The rule of the run record (``BatchRunSummary.terminal_status``):
        every image done is complete, some is partial, none is failed, and
        an image skipped (for no masks or any other reason) is not done. A
        run that ended with images not reached was stopped by the user when
        the user asked, failed when an error ended it, and otherwise stopped.
        """

        if self._expected_total() - self._settled_count() > 0:
            if self._failure == STOPPED_BY_YOU:
                return "cancelled"
            return "failed" if self._failure else "stopped"
        settled = [e for e in self._events.values() if e.phase in _SETTLED]
        done = sum(1 for e in settled if e.phase in ("done", "reused"))
        if done == 0:
            return "failed"
        return "complete" if done == len(settled) else "partial"

    def _show_idle(self) -> None:
        self.progress_bar.setVisible(False)
        self.stop_button.setVisible(False)
        self.completion_label.setVisible(False)
        for button in self.next_buttons:
            button.setVisible(False)
        self.header_label.setText("")
        self.setVisible(False)

    def _stop_clicked(self) -> None:
        self.stop_button.setEnabled(False)
        self.stop_button.setText("Stopping after this image…")
        if self._on_stop is not None:
            self._on_stop()

    def _apply_next_steps(self, steps: tuple[tuple[str, str], ...]) -> None:
        self._next_keys = []
        for position, button in enumerate(self.next_buttons):
            if position < len(steps):
                text, key = steps[position]
                button.setText(text)
                self._next_keys.append(key)
            else:
                self._next_keys.append("")
            button.setVisible(False)

    def _next_clicked(self, position: int) -> None:
        key = self._next_keys[position] if position < len(self._next_keys) else ""
        if key and self._on_next is not None:
            self._on_next(key)


__all__ = ["NEXT_STEPS", "NEXT_STEPS_AFTER_MEASURE", "RunStatusPanel"]
