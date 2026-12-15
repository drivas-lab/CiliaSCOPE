"""Sample-change coordination for the napari widget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from ciliascope_napari.shell.sample.lifecycle import (
    confirm_edit_session_navigation,
    what_follows_the_edit,
)

DirtySampleChangeDecision = Literal["save", "discard", "cancel"]


def _when(reason: str) -> str:
    """When, for the person, a write is made: "before switching images", "before closing"."""

    _verb, when = what_follows_the_edit(reason)
    return when


def _not_done(reason: str, why: str) -> str:
    """The status line for a change the person asked for that did not go ahead.

    ``reason`` names the change for the program ("switch FOV", "close the
    widget", "restore working copy"); the line says instead what the person
    sees: still on this image, the window still open, or the working copy
    not restored. ``why`` follows as a clause.
    """

    verb, _when = what_follows_the_edit(reason)
    if verb == "quit":
        return f"Did not quit; {why}"
    if verb == "close":
        return f"Did not close; {why}"
    if verb == "restore":
        return f"Did not restore the saved draft; {why}"
    return f"Stayed on this image; {why}"


class SampleChangeOutcome(StrEnum):
    PROCEED = "proceed"
    CANCEL = "cancel"
    PENDING = "pending"


@dataclass(frozen=True)
class SampleChangePorts:
    """Named widget capabilities needed for sample-change decisions."""

    modal_parent: Any
    is_edit_session_available: Callable[[], bool]
    is_edit_session_active: Callable[[], bool]
    auto_save_edit_session: Callable[[str], bool]
    discard_edit_session: Callable[[], None]
    is_fov_dirty: Callable[[], bool]
    set_fov_dirty: Callable[[bool], None]
    request_working_copy_save: Callable[[Callable[[bool], None]], None]
    discard_pending_persistence: Callable[[Callable[[bool], None]], None]
    show_discard_fov_edits_modal: Callable[..., DirtySampleChangeDecision]
    set_transient_status: Callable[[str], None]
    # Whether an edit is waiting for the working-copy autosave timer, and
    # the call that writes it without waiting for the timer: at once, or,
    # while a background write of an earlier state is under way, once that
    # write has ended, calling back with the outcome either way.
    working_copy_autosave_pending: Callable[[], bool] = lambda: False
    write_pending_working_copy_autosave: Callable[
        [Callable[[bool], None]], None
    ] = lambda callback: callback(False)
    is_shutting_down: Callable[[], bool] = lambda: False
    # Shows a status line that stays until it is taken down, and takes it
    # down if it still shows: the line saying that leaving the image waits
    # for the write of its working copy, from the click until the write ends.
    show_lasting_status: Callable[[str], None] = lambda _line: None
    withdraw_lasting_status: Callable[[str], None] = lambda _line: None


class SampleChangeCoordinator:
    """Owns dirty-sample and edit-session navigation policy."""

    def __init__(self, *, ports: SampleChangePorts) -> None:
        self._ports = ports
        self._continuation_sequence = 0
        self._active_continuation: int | None = None
        self._active_cancellation: Callable[[], None] | None = None
        # The status line of a change that waits on a working-copy write,
        # shown until the write ends; None when no change waits.
        self._waiting_line: str | None = None

    def confirm_discard_fov_edits(
        self,
        *,
        allow_working_save: bool = True,
    ) -> DirtySampleChangeDecision:
        """Ask the widget-hosted modal how to handle unsaved sample edits."""

        return self._ports.show_discard_fov_edits_modal(
            allow_working_save=allow_working_save
        )

    def dirty_sample_change_decision(
        self,
        *,
        allow_working_save: bool = True,
    ) -> DirtySampleChangeDecision:
        """Return the user's decision, refusing a save the caller disallowed."""

        decision = self.confirm_discard_fov_edits(
            allow_working_save=allow_working_save,
        )
        if decision == "save" and not allow_working_save:
            return "cancel"
        if decision in {"save", "discard", "cancel"}:
            return decision
        raise ValueError(f"unknown dirty-sample decision: {decision!r}")

    def prepare_sample_change(
        self,
        reason: str,
        *,
        allow_working_save: bool = True,
        continuation: Callable[[], None] | None = None,
        cancellation: Callable[[], None] | None = None,
    ) -> SampleChangeOutcome:
        """Decide or asynchronously prepare replacement of the active sample.

        If deciding raises (a modal or a persistence port fails before the
        change is settled or handed off as pending), the change is treated
        as cancelled: its continuation is finished, ``cancellation`` runs
        once, and the exception propagates. Without this the failed change
        would stay registered and the next sample change would run its
        cancellation.
        """
        if self._waiting_line is not None and self._active_continuation is not None:
            # Leaving the image already waits on the write of its working
            # copy and goes ahead when it ends; this change is not made, and
            # nothing is asked, as nothing is unsaved that the write will not
            # save. (A change waiting on a Save or a discard chosen in the
            # question is replaced by a later one instead.)
            self._ports.show_lasting_status(self._waiting_line)
            if cancellation is not None:
                cancellation()
            return SampleChangeOutcome.CANCEL
        sequence = self._begin_continuation(cancellation)
        try:
            return self._decide_sample_change(
                sequence,
                reason,
                allow_working_save=allow_working_save,
                continuation=continuation,
                cancellation=cancellation,
            )
        except BaseException:
            if self._finish_continuation(sequence) and cancellation is not None:
                cancellation()
            raise

    def settle_open_edit(self, reason: str) -> bool:
        """Ask what to do with an open edit; True when none is open afterwards.

        The same question a sample change asks: save the edit, discard
        it, or cancel. With no edit open nothing is asked.
        """

        if not self._ports.is_edit_session_available():
            return True
        return confirm_edit_session_navigation(
            parent=self._ports.modal_parent,
            is_edit_session_active=self._ports.is_edit_session_active,
            save_edit_session=lambda: self._ports.auto_save_edit_session(reason),
            discard_edit_session=self._ports.discard_edit_session,
            reason=reason,
        )

    def _decide_sample_change(
        self,
        sequence: int,
        reason: str,
        *,
        allow_working_save: bool,
        continuation: Callable[[], None] | None,
        cancellation: Callable[[], None] | None,
    ) -> SampleChangeOutcome:
        if self._ports.is_edit_session_available():
            if not confirm_edit_session_navigation(
                parent=self._ports.modal_parent,
                is_edit_session_active=self._ports.is_edit_session_active,
                save_edit_session=lambda: self._ports.auto_save_edit_session(
                    reason
                ),
                discard_edit_session=self._ports.discard_edit_session,
                reason=reason,
            ):
                self._finish_continuation(sequence)
                if cancellation is not None:
                    cancellation()
                return SampleChangeOutcome.CANCEL
        if not self._ports.is_fov_dirty():
            self._finish_continuation(sequence)
            return SampleChangeOutcome.PROCEED
        if allow_working_save and self._ports.working_copy_autosave_pending():
            # An edit made a moment ago is waiting for the autosave timer.
            # It needs no question: the autosave would write it anyway, so
            # it is written here, before the image is left. The question
            # is asked when that write cannot be made, and for unsaved
            # edits no autosave is waiting to write.
            synchronous: list[bool] = []
            returned = False

            def write_completed(succeeded: bool) -> None:
                if not returned:
                    synchronous.append(bool(succeeded))
                    return
                self._complete_write_continuation(
                    sequence,
                    succeeded=succeeded,
                    reason=reason,
                    continuation=continuation,
                )

            self._ports.write_pending_working_copy_autosave(write_completed)
            if not synchronous:
                returned = True
                self._wait_on_write(sequence, f"Saving the draft {_when(reason)}…")
                return SampleChangeOutcome.PENDING
            if synchronous[0]:
                self._finish_continuation(sequence)
                return SampleChangeOutcome.PROCEED
        return self._ask_about_unsaved_edits(
            sequence,
            reason,
            allow_working_save=allow_working_save,
            continuation=continuation,
            cancellation=cancellation,
        )

    def _ask_about_unsaved_edits(
        self,
        sequence: int,
        reason: str,
        *,
        allow_working_save: bool,
        continuation: Callable[[], None] | None,
        cancellation: Callable[[], None] | None,
    ) -> SampleChangeOutcome:
        """Ask what to do with edits that could not be written before leaving.

        Reached when the image has unsaved edits and no autosave is waiting
        to write them, when the working copy may not be saved for this
        change, or when the write of a waiting autosave just failed. The
        dialog names why saving is not available; where it offers Save,
        choosing it writes the working copy and stays on the image if that
        fails.
        """

        decision = self.dirty_sample_change_decision(
            allow_working_save=allow_working_save,
        )
        if decision == "save":
            synchronous: list[bool] = []
            returned = False

            def save_completed(succeeded: bool) -> None:
                if not returned:
                    synchronous.append(bool(succeeded))
                    return
                self._complete_save_continuation(
                    sequence,
                    succeeded=succeeded,
                    reason=reason,
                    continuation=continuation,
                )

            self._ports.request_working_copy_save(save_completed)
            if synchronous:
                self._finish_continuation(sequence)
                if synchronous[0]:
                    return SampleChangeOutcome.PROCEED
                self._ports.set_transient_status(
                    _not_done(reason, "the draft was not saved.")
                )
                if cancellation is not None:
                    cancellation()
                return SampleChangeOutcome.CANCEL
            returned = True
            return SampleChangeOutcome.PENDING
        if decision == "cancel":
            self._finish_continuation(sequence)
            self._ports.set_transient_status(
                _not_done(reason, "the changes are kept.")
            )
            if cancellation is not None:
                cancellation()
            return SampleChangeOutcome.CANCEL
        completed_synchronously: list[bool] = []
        returned = False

        def discarded(succeeded: bool) -> None:
            if not returned:
                completed_synchronously.append(bool(succeeded))
                return
            self._complete_discard_continuation(
                sequence,
                succeeded=succeeded,
                reason=reason,
                continuation=continuation,
            )

        self._ports.discard_pending_persistence(discarded)
        if completed_synchronously:
            self._finish_continuation(sequence)
            if completed_synchronously[0]:
                self._ports.set_fov_dirty(False)
                return SampleChangeOutcome.PROCEED
            self._ports.set_transient_status(
                _not_done(reason, "the changes could not be discarded.")
            )
            if cancellation is not None:
                cancellation()
            return SampleChangeOutcome.CANCEL
        returned = True
        return SampleChangeOutcome.PENDING

    def on_source_changed(self) -> None:
        """Invalidate any continuation captured for the previous source."""

        self._begin_continuation(None)
        self._active_continuation = None
        self._end_wait()

    def _wait_on_write(self, sequence: int, line: str) -> None:
        """Say that the change ``sequence`` waits on the write of the image, until it ends.

        Leaving an image while the autosave of an earlier edit is being
        written waits for that write (as long as a second or so). Without a
        line the click would seem to do nothing; this one stays up for as
        long as the write takes, and another change asked for meanwhile is
        not made (see :meth:`prepare_sample_change`).
        """

        if self._active_continuation != sequence:
            return
        self._waiting_line = line
        self._ports.show_lasting_status(line)

    def _end_wait(self) -> None:
        line, self._waiting_line = self._waiting_line, None
        if line is not None:
            self._ports.withdraw_lasting_status(line)

    def _begin_continuation(
        self,
        cancellation: Callable[[], None] | None,
    ) -> int:
        prior_cancellation = self._active_cancellation
        self._active_cancellation = cancellation
        if self._active_continuation is not None and prior_cancellation is not None:
            prior_cancellation()
        self._continuation_sequence += 1
        self._active_continuation = self._continuation_sequence
        return self._continuation_sequence

    def _finish_continuation(self, sequence: int) -> bool:
        if self._active_continuation != sequence:
            return False
        self._active_continuation = None
        self._active_cancellation = None
        self._end_wait()
        return True

    def _complete_write_continuation(
        self,
        sequence: int,
        *,
        succeeded: bool,
        reason: str,
        continuation: Callable[[], None] | None,
    ) -> None:
        """Finish a change whose working-copy write settled after the call returned."""

        if self._active_continuation != sequence:
            return
        self._end_wait()
        if self._ports.is_shutting_down():
            # The dock is closing; there is no image to move to.
            self._finish_continuation(sequence)
            return
        if succeeded:
            self._finish_continuation(sequence)
            if continuation is not None:
                continuation()
            return
        outcome = self._ask_about_unsaved_edits(
            sequence,
            reason,
            allow_working_save=True,
            continuation=continuation,
            cancellation=self._active_cancellation,
        )
        if outcome is SampleChangeOutcome.PROCEED and continuation is not None:
            continuation()

    def _complete_save_continuation(
        self,
        sequence: int,
        *,
        succeeded: bool,
        reason: str,
        continuation: Callable[[], None] | None,
    ) -> None:
        cancellation = self._active_cancellation
        if not self._finish_continuation(sequence):
            return
        if not succeeded:
            self._ports.set_transient_status(
                _not_done(reason, "the draft was not saved.")
            )
            if cancellation is not None:
                cancellation()
            return
        if continuation is not None:
            continuation()

    def _complete_discard_continuation(
        self,
        sequence: int,
        *,
        succeeded: bool,
        reason: str,
        continuation: Callable[[], None] | None,
    ) -> None:
        cancellation = self._active_cancellation
        if not self._finish_continuation(sequence):
            return
        if not succeeded:
            self._ports.set_transient_status(
                _not_done(reason, "the changes could not be discarded.")
            )
            if cancellation is not None:
                cancellation()
            return
        self._ports.set_fov_dirty(False)
        if continuation is not None:
            continuation()


def _dock_is_gone(widget: Any) -> bool:
    """Whether the dock is closing for good or its Qt object was destroyed.

    A working-copy write started on leaving an image can finish after the
    dock was closed; the move it was waiting for must not run then.
    """

    if getattr(widget, "_shutting_down", False):
        return True
    try:
        widget.objectName()
    except RuntimeError:
        # Qt raises this for a wrapper whose C++ object was deleted.
        return True
    return False


def _discarded(widget: Any, succeeded: bool, callback: Callable[[bool], None]) -> None:
    """Put the folder back as it was before a discarded edit, then report the discard.

    The working copy has been put back to what it held before the edit. The
    folder is given back what it held then: the part of the edit already
    written goes, and the write still queued for it is forgotten, so the
    folder holds no edit the person discarded and nothing is asked about
    it on the way out. When the folder cannot be put back the discard is
    reported as failed and the person stays on the image.

    When the folder already holds what is on the canvas, the question
    offered "Leave", not a discard: the folder keeps the canvas, and only
    what was kept for putting it back is let go.
    """

    if succeeded:
        if widget._canvas_is_saved_in_the_folder():
            widget._cohort_persistence.unsaved_edit_settled()
        else:
            succeeded = widget._cohort_persistence.discard_pending_write()
    callback(succeeded)


def sample_change_ports_for_widget(widget: Any) -> SampleChangePorts:
    """Bind the ports to the dock widget, resolving coordinators at call time."""

    def edit_coord() -> Any | None:
        return widget._edit_session_coord

    def is_edit_session_active() -> bool:
        coord = edit_coord()
        if coord is None:
            return False
        return bool(coord.session.is_active or coord.object_edit_is_active)

    def auto_commit(reason: str) -> bool:
        coord = edit_coord()
        return True if coord is None else bool(coord.auto_save_if_active(reason))

    def discard() -> None:
        coord = edit_coord()
        if coord is not None:
            coord.cancel_if_active()

    return SampleChangePorts(
        modal_parent=widget,
        is_edit_session_available=lambda: edit_coord() is not None,
        is_edit_session_active=is_edit_session_active,
        auto_save_edit_session=auto_commit,
        discard_edit_session=discard,
        is_fov_dirty=lambda: bool(getattr(widget, "_fov_dirty", False)),
        set_fov_dirty=lambda value: setattr(widget, "_fov_dirty", bool(value)),
        request_working_copy_save=(
            lambda callback: widget._working_copy_coord.request_save(callback)
        ),
        working_copy_autosave_pending=(
            lambda: widget._working_copy_coord.autosave_is_pending()
        ),
        write_pending_working_copy_autosave=(
            lambda callback: (
                widget._working_copy_coord.write_pending_autosave_after_writes_under_way(callback)
            )
        ),
        is_shutting_down=lambda: _dock_is_gone(widget),
        discard_pending_persistence=(
            lambda callback: widget._working_copy_coord.discard_pending_persistence(
                lambda succeeded: _discarded(widget, succeeded, callback)
            )
        ),
        show_discard_fov_edits_modal=(
            lambda **kwargs: widget._show_discard_fov_edits_modal(**kwargs)
        ),
        set_transient_status=widget.set_transient_status,
        show_lasting_status=(
            lambda line: widget.set_transient_status(line, clear_after_ms=0, full_text=line)
        ),
        withdraw_lasting_status=widget.withdraw_transient_confirmation,
    )
