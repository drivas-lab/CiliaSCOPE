"""Application-owned close guard for pending working-copy writes.

Closing the napari window, quitting the application, or closing the dock
while a working-copy save or a registry worker is still running would
abandon a filesystem write that cannot be cancelled. The guard installed
here intercepts those close requests, waits for the writes to settle, and
offers a wait / cancel / retry / quit-keeping-the-saved-draft dialog when they do
not settle in time. Other work runs on registry workers too; while such work,
and no save, is what closing waits for, the dialog says so and
offers only to wait or to cancel the close.

A folder run is the one piece of work a close stops instead of waiting for.
When the window, the application or the dock is closed while one runs, the
dialog asks first: the run is stopped only once the user has chosen to stop
it and close, and cancelling the close leaves it running.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from pathlib import Path

from qtpy.compat import isalive
from qtpy.QtCore import QEvent, QObject, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_stylesheet import (
    apply_dock_stylesheet,
    set_button_role,
)
from ciliascope_napari.shared.chrome.qt_utils import main_window_for
from ciliascope_napari.shared.workers import active_worker_count
from ciliascope_napari.shell.working_copy.persistence_worker import DurableWorkingCheckpoint

# How long an application close waits for pending working-copy writes before
# offering the wait/cancel dialog.
PERSISTENCE_SHUTDOWN_TIMEOUT_MS = 5000
_APPLICATION_SHUTDOWN_GUARD = None


_SAVING_TITLE = "Saving annotation state"
_WAITING_TITLE = "Waiting to close"
_FOLDER_RUN_TITLE = "Work on every image is still going on"
QUIT_KEEPING_DRAFT_LABEL = "Quit, keep last saved draft"
LAST_SAVED_DRAFT_TEXT = (
    "The last saved draft of this image is kept. Edits made after it are lost if you quit."
)
NO_SAVED_DRAFT_TEXT = "This image has no saved draft, so quitting would lose its edits."


class PersistenceShutdownDialog(QDialog):
    """Explain why closing is deferred without offering an unsafe action."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_SAVING_TITLE)
        self.setModal(True)
        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.checkpoint_label = QLabel(self)
        self.checkpoint_label.setWordWrap(True)
        self.wait_button = set_button_role(QPushButton("Wait", self), "primary")
        self.cancel_button = set_button_role(QPushButton("Cancel close", self), "secondary")
        self.retry_button = set_button_role(QPushButton("Retry save", self), "secondary")
        self.quit_button = set_button_role(
            QPushButton(QUIT_KEEPING_DRAFT_LABEL, self), "destructive"
        )
        self.stop_run_button = set_button_role(
            QPushButton("Stop and close", self), "destructive"
        )
        self.stop_run_button.setVisible(False)
        buttons = QHBoxLayout()
        for button in (
            self.wait_button,
            self.stop_run_button,
            self.cancel_button,
            self.retry_button,
            self.quit_button,
        ):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addWidget(self.checkpoint_label)
        layout.addLayout(buttons)
        self.resize(620, 150)

    def show_waiting(self, waiting_on: str | None = None) -> None:
        """Say what closing waits for and offer to keep waiting or to cancel the close.

        ``waiting_on`` is the start of a sentence naming work other than a
        save ("Work in the background is still running"); ``None`` when a
        save of the working copy is what is running. Retrying a save and
        quitting with the last saved draft concern a save only, so they are shown
        for a save and hidden otherwise.
        """
        saving = waiting_on is None
        self.wait_button.setVisible(True)
        self.stop_run_button.setVisible(False)
        self.setWindowTitle(_SAVING_TITLE if saving else _WAITING_TITLE)
        self.status_label.setText(f"{'Saving is still running' if saving else waiting_on}.")
        # Retrying and quitting cannot be pressed while the save runs, so
        # they are not offered until it has failed.
        self.retry_button.setVisible(False)
        self.quit_button.setVisible(False)
        self.checkpoint_label.clear()
        self.checkpoint_label.setToolTip("")
        self.wait_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.retry_button.setEnabled(False)
        self.retry_button.setToolTip("Wait for the current save to finish before retrying.")
        self.quit_button.setEnabled(False)
        self.quit_button.setToolTip("Wait for the current save to finish before quitting.")
        self.show()
        self.raise_()

    def show_folder_run(self) -> None:
        """Ask whether to stop the folder run that is running and close, or not to close."""
        self.setWindowTitle(_FOLDER_RUN_TITLE)
        self.status_label.setText(
            "Finding objects or measuring in every image is still going on, and "
            "closing stops it."
        )
        self.checkpoint_label.clear()
        self.checkpoint_label.setToolTip("")
        self.wait_button.setVisible(False)
        self.retry_button.setVisible(False)
        self.quit_button.setVisible(False)
        self.stop_run_button.setVisible(True)
        self.cancel_button.setEnabled(True)
        self.show()
        self.raise_()

    def show_failed(self, message: str, checkpoint: object | None) -> None:
        self.setWindowTitle(_SAVING_TITLE)
        # Nothing is left to wait for once the save has failed.
        self.wait_button.setVisible(False)
        self.stop_run_button.setVisible(False)
        self.retry_button.setVisible(True)
        self.quit_button.setVisible(True)
        self.status_label.setText(f"Save failed: {message}")
        path = getattr(checkpoint, "path", None)
        # The body says what quitting keeps; the folder of the draft is in
        # the hover text, where a long location does not stretch the dialog.
        if path is None:
            self.checkpoint_label.setText(NO_SAVED_DRAFT_TEXT)
            self.checkpoint_label.setToolTip("")
        else:
            self.checkpoint_label.setText(LAST_SAVED_DRAFT_TEXT)
            self.checkpoint_label.setToolTip(f"Saved draft folder: {path}")
        self.wait_button.setEnabled(False)
        self.wait_button.setToolTip("Retry the save or cancel close.")
        self.cancel_button.setEnabled(True)
        self.retry_button.setEnabled(True)
        self.retry_button.setToolTip("")
        self.quit_button.setEnabled(path is not None)
        self.quit_button.setToolTip(
            "" if path is not None else "Quitting needs a saved draft of this image; retry the save."
        )
        self.show()
        self.raise_()


class ApplicationShutdownGuard(QObject):
    """Process-owned close interceptor for non-cancellable filesystem writes."""

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self._app = app
        self._widget_ref: weakref.ReferenceType | None = None
        self._main_window_ref: weakref.ReferenceType | None = None
        self._epoch = 0
        self._pending = False
        self._allow_app_quit = False
        self._allow_main_close = False
        self._allow_dock_close = False
        self._reissue: Callable[[], None] | None = None
        self._cohort_flushed_epoch: int | None = None
        # The close attempt for which a running folder run may be stopped:
        # the user chose to stop it, or the dock's own close already did.
        self._folder_stop_epoch: int | None = None
        # A close of the dock itself that is held back by the folder-run
        # question, and the one close of the dock that may then go ahead and
        # stop the run.
        self._dock_close_asked = False
        self._dock_folder_stop_allowed = False
        # What the close under way is, in the words a question about an
        # open edit uses for it ("close the application").
        self._closing = "close the widget"
        self._dialog: PersistenceShutdownDialog | None = None
        self._poll_epoch: int | None = None
        self._poll_failure_message: str | None = None
        self._worker_poll_timer = QTimer(self)
        self._worker_poll_timer.setInterval(10)
        self._worker_poll_timer.timeout.connect(self._poll_shutdown_state)
        app.installEventFilter(self)

    def attach(self, widget: QWidget) -> None:
        prior_widget = None if self._widget_ref is None else self._widget_ref()
        if prior_widget is not None and prior_widget is not widget:
            self._epoch += 1
            self._pending = False
            self._reissue = None
            self._stop_worker_poll()
            self._delete_dialog()
        if prior_widget is not widget:
            # A quit or close let through for the previous dock is spent: if
            # it never arrived (QApplication.quit does nothing outside a
            # running event loop), it must not let the new dock's first quit
            # past the question about its unsaved work.
            self._allow_app_quit = False
            self._allow_main_close = False
            self._allow_dock_close = False
            self._epoch += 1
            attachment_epoch = self._epoch
            self._widget_ref = weakref.ref(widget)
            widget.destroyed.connect(
                lambda _object=None, captured=attachment_epoch: self._on_widget_destroyed(captured)
            )
        # The window held is the attached dock's own, or none: a window kept
        # from an earlier dock may since have been deleted, and the close
        # question would then be built on it.
        main_window = main_window_for(widget)
        prior = self._main_window()
        if prior is not None and prior is not main_window:
            prior.removeEventFilter(self)
        self._main_window_ref = None if main_window is None else weakref.ref(main_window)
        if main_window is not None:
            main_window.installEventFilter(self)

    def _on_widget_destroyed(self, attachment_epoch: int) -> None:
        if attachment_epoch != self._epoch:
            return
        self._epoch += 1
        self._pending = False
        self._reissue = None
        self._widget_ref = None
        self._stop_worker_poll()
        self._delete_dialog()

    def _widget(self):
        widget = None if self._widget_ref is None else self._widget_ref()
        return widget if widget is not None and isalive(widget) else None

    def _main_window(self):
        window = None if self._main_window_ref is None else self._main_window_ref()
        return window if window is not None and isalive(window) else None

    def consume_dock_close(self) -> bool:
        if not self._allow_dock_close:
            return False
        self._allow_dock_close = False
        return True

    def hold_dock_close_for_folder_run(self) -> bool:
        """Ask whether to stop the running folder run before the dock closes.

        Returns ``True`` when the question is now on show and the close has
        to be held back, ``False`` when the close may go ahead: the user has
        just chosen to stop the run and close, or there is no dock to ask
        for.
        """
        if self._dock_folder_stop_allowed:
            self._dock_folder_stop_allowed = False
            return False
        widget = self._widget()
        if widget is None:
            return False
        self._dock_close_asked = True
        self._ensure_dialog(widget).show_folder_run()
        return True

    def intercept_dock_close(self, event) -> bool:
        if self.consume_dock_close():
            return False
        widget = self._widget()
        if widget is None:
            return False
        persistence = widget._working_copy_coord
        # A plain dock close already belongs to WidgetLifecycleCoordinator,
        # which snapshots, cancels, and joins the folder thread. This
        # application-owned guard only takes that path when persistence or a
        # registry worker needs its non-cancellable quiescence contract. The
        # application/main-window paths have no later dock lifecycle and do
        # include the folder thread in ``_workers_active``.
        if not persistence.is_pending() and active_worker_count() == 0:
            return False
        event.ignore()
        self._begin_quiesced_close(self._reissue_dock_close)
        return True

    def _begin_quiesced_close(self, reissue: Callable[[], None]) -> None:
        """Wait after the dock lifecycle has already approved sample change."""

        if self._pending or self._widget() is None:
            return
        self._closing = "close the widget"
        self._epoch += 1
        epoch = self._epoch
        self._pending = True
        self._reissue = reissue
        # WidgetLifecycleCoordinator has already persisted the live cohort
        # before this application-owned wait path is entered, and has already
        # stopped a running folder run.
        self._cohort_flushed_epoch = epoch
        self._folder_stop_epoch = epoch
        self._quiesce(epoch)

    def eventFilter(self, watched, event) -> bool:
        event_type = event.type()
        if watched is self._app and event_type == QEvent.Quit:
            if self._allow_app_quit:
                self._allow_app_quit = False
                return False
            if self._widget() is None:
                return False
            self._begin("application", self._reissue_application_quit)
            return True
        if watched is self._main_window() and event_type == QEvent.Close:
            if self._allow_main_close:
                self._allow_main_close = False
                return False
            if self._widget() is None:
                return False
            if hasattr(event, "ignore"):
                event.ignore()
            self._begin("window", self._reissue_main_window_close)
            return True
        return False

    def _begin(self, kind: str, reissue: Callable[[], None]) -> None:
        if self._pending:
            return
        widget = self._widget()
        if widget is None:
            return
        self._closing = f"close the {kind}"
        try:
            # Masks the folder cannot store are put to the person here, once;
            # staying ends the close before anything else is asked or stopped.
            persistence = widget._cohort_persistence
            if not persistence.flush_pending() and not (
                persistence.resolve_refused_write_on_leaving(f"close the {kind}")
            ):
                return
        except (AttributeError, RuntimeError):
            return
        self._epoch += 1
        epoch = self._epoch
        self._pending = True
        self._reissue = reissue
        self._cohort_flushed_epoch = epoch
        try:
            outcome = widget._sample_change_coord.prepare_sample_change(
                f"close the {kind}",
                continuation=lambda: self._quiesce(epoch),
                cancellation=lambda: self._on_prepare_cancelled(epoch),
            )
        except (AttributeError, RuntimeError):
            self._cancel(epoch)
            return
        if str(outcome) == "proceed":
            self._quiesce(epoch)
        elif str(outcome) == "cancel":
            self._on_prepare_cancelled(epoch)

    def _on_prepare_cancelled(self, epoch: int) -> None:
        if epoch != self._epoch:
            return
        widget = self._widget()
        if widget is None:
            self._cancel(epoch)
            return
        error = widget._working_copy_coord.last_persistence_error()
        if error:
            self._show_failed(epoch, error)
            return
        self._cancel(epoch)

    def _flush_cohort_if_needed(self, widget, epoch: int) -> bool:
        """Persist cohort state that is newer than this close attempt's flush."""

        persistence = widget._cohort_persistence
        needs_cohort_flush = self._cohort_flushed_epoch != epoch
        if not needs_cohort_flush:
            try:
                needs_cohort_flush = persistence.has_pending()
            except (AttributeError, RuntimeError):
                return False
        if not needs_cohort_flush:
            return True
        try:
            if not persistence.flush_pending() and not (
                persistence.resolve_refused_write_on_leaving(self._closing)
            ):
                return False
        except (AttributeError, RuntimeError):
            return False
        self._cohort_flushed_epoch = epoch
        return True

    def _quiesce(self, epoch: int) -> None:
        if epoch != self._epoch:
            return
        widget = self._widget()
        if widget is None:
            self._cancel(epoch)
            return
        if not self._flush_cohort_if_needed(widget, epoch):
            # Keep the widget and its retry timer live. The flush path already
            # puts the concrete write failure in the dock status, and another
            # close attempt retries the same canonical cohort-package write.
            self._cancel(epoch)
            return
        folder_thread = self._active_folder_thread(widget)
        if folder_thread is not None and self._folder_stop_epoch != epoch:
            # Nothing has been stopped or switched off yet, so cancelling the
            # close from this dialog leaves the run and the dock as they were.
            self._ensure_dialog(widget).show_folder_run()
            return
        widget._shutting_down = True
        widget._stop_widget_owned_timers()
        if folder_thread is not None:
            controller = getattr(widget, "_cohort_scope_controller", None)
            if controller is not None:
                controller.cancel()
        widget._working_copy_coord.quiesce(lambda: self._on_quiesced(epoch))
        timeout_ms = int(widget._persistence_shutdown_timeout_ms)
        QTimer.singleShot(max(0, timeout_ms), lambda: self._on_timeout(epoch))

    def _on_quiesced(self, epoch: int) -> None:
        if epoch != self._epoch or not self._pending:
            return
        widget = self._widget()
        if widget is None:
            self._cancel(epoch)
            return
        error = widget._working_copy_coord.last_persistence_error()
        if error:
            self._show_failed(epoch, error)
            return
        if self._workers_active(widget):
            self._start_worker_poll(epoch)
            return
        self._stop_worker_poll()
        if not self._flush_cohort_if_needed(widget, epoch):
            self._cancel(epoch)
            return
        widget._working_copy_coord.release_recovery_store()
        self._accept(epoch)

    def _on_timeout(self, epoch: int) -> None:
        if epoch != self._epoch or not self._pending:
            return
        widget = self._widget()
        if widget is None:
            self._cancel(epoch)
            return
        if not widget._working_copy_coord.is_pending() and not self._workers_active(widget):
            self._on_quiesced(epoch)
            return
        dialog = self._ensure_dialog(widget)
        dialog.show_waiting(self._waiting_on(widget))

    def _show_failed(self, epoch: int, message: str) -> None:
        widget = self._widget()
        if widget is None or epoch != self._epoch:
            return
        if widget._working_copy_coord.is_pending() or self._workers_active(widget):
            self._start_worker_poll(epoch, failure_message=message)
            return
        self._stop_worker_poll()
        dialog = self._ensure_dialog(widget)
        checkpoint = widget._working_copy_coord.durable_checkpoint()
        dialog.show_failed(
            message,
            checkpoint if _durable_checkpoint_exists(checkpoint) else None,
        )

    def _ensure_dialog(self, widget) -> PersistenceShutdownDialog:
        if self._dialog is not None and not isalive(self._dialog):
            self._dialog = None
        if self._dialog is None:
            parent = self._main_window() or widget
            self._dialog = PersistenceShutdownDialog(parent)
            theme_name = getattr(getattr(widget, "theme_broker", None), "current_theme", "dark")
            apply_dock_stylesheet(self._dialog, theme_name=theme_name)
            self._dialog.wait_button.clicked.connect(self._continue_waiting)
            self._dialog.cancel_button.clicked.connect(self.cancel_close)
            self._dialog.stop_run_button.clicked.connect(self.stop_run_and_close)
            self._dialog.retry_button.clicked.connect(self.retry_save)
            self._dialog.quit_button.clicked.connect(self.quit_from_checkpoint)
        return self._dialog

    def _continue_waiting(self) -> None:
        self._hide_dialog()
        widget = self._widget()
        timeout_ms = (
            PERSISTENCE_SHUTDOWN_TIMEOUT_MS
            if widget is None
            else int(widget._persistence_shutdown_timeout_ms)
        )
        epoch = self._epoch
        QTimer.singleShot(max(0, timeout_ms), lambda: self._on_timeout(epoch))

    def cancel_close(self) -> None:
        self._cancel(self._epoch)

    def stop_run_and_close(self) -> None:
        """Go on with the close the folder-run question held back, stopping the run."""
        if self._dock_close_asked:
            self._dock_close_asked = False
            self._hide_dialog()
            widget = self._widget()
            if widget is not None:
                self._dock_folder_stop_allowed = True
                try:
                    widget.close()
                finally:
                    self._dock_folder_stop_allowed = False
            return
        if not self._pending:
            return
        self._folder_stop_epoch = self._epoch
        self._hide_dialog()
        self._quiesce(self._epoch)

    def retry_save(self) -> None:
        widget = self._widget()
        if widget is None or not self._pending:
            return
        if widget._working_copy_coord.is_pending() or self._workers_active(widget):
            return
        epoch = self._epoch
        self._hide_dialog()
        widget._shutting_down = False
        widget._working_copy_coord.request_save(
            lambda succeeded: self._on_retry_completed(epoch, bool(succeeded))
        )

    def _on_retry_completed(self, epoch: int, succeeded: bool) -> None:
        if epoch != self._epoch or not self._pending:
            return
        widget = self._widget()
        if widget is None:
            return
        if succeeded:
            self._quiesce(epoch)
            return
        self._show_failed(
            epoch,
            widget._working_copy_coord.last_persistence_error() or "the draft was not saved",
        )

    def quit_from_checkpoint(self) -> None:
        widget = self._widget()
        if widget is None or not self._pending:
            return
        if widget._working_copy_coord.is_pending() or self._workers_active(widget):
            return
        if not _durable_checkpoint_exists(widget._working_copy_coord.durable_checkpoint()):
            return
        self._accept(self._epoch)

    @staticmethod
    def _active_folder_thread(widget):
        controller = getattr(widget, "_cohort_scope_controller", None)
        if controller is None:
            return None
        try:
            thread = controller.active_thread()
            return thread if thread is not None and thread.isRunning() else None
        except RuntimeError:
            # Qt can delete the C++ QThread between the Python reference read
            # and ``isRunning`` during teardown; that thread is no longer live.
            return None

    @staticmethod
    def _waiting_on(widget) -> str | None:
        """What closing waits for when it is not a save of the working copy, or ``None``."""
        if widget._working_copy_coord.is_pending():
            return None
        return "Work in the background is still running"

    def _workers_active(self, widget) -> bool:
        return bool(active_worker_count() != 0 or self._active_folder_thread(widget) is not None)

    def _cancel(self, epoch: int) -> None:
        if epoch != self._epoch:
            return
        widget = self._widget()
        if widget is not None:
            widget._shutting_down = False
            # The dock stays open, so the "... before closing" line
            # describing the wait no longer applies.
            widget.set_status_source("lifecycle_guard", "")
            # Masks the person agreed to leave out of the folder for this
            # close stay pending, with their refusal line, on the image they
            # are still on.
            _tell_persistence(widget, "leave_cancelled")
            # A close asked for from the dock's close button no longer
            # removes the dock when some later close goes through.
            lifecycle = getattr(widget, "_widget_lifecycle_coord", None)
            if lifecycle is not None:
                lifecycle.held_close_cancelled()
        self._pending = False
        self._reissue = None
        self._dock_close_asked = False
        self._stop_worker_poll()
        self._hide_dialog()

    def _accept(self, epoch: int) -> None:
        if epoch != self._epoch or not self._pending:
            return
        reissue = self._reissue
        self._pending = False
        self._reissue = None
        self._stop_worker_poll()
        self._hide_dialog()
        widget = self._widget()
        if widget is not None:
            # The deferred wait is settling and the close is about to
            # actually proceed; whatever guard message described what
            # closing was waiting on (the folder run, an inference
            # thread, measurement, or the export) no longer applies.
            widget.set_status_source("lifecycle_guard", "")
            # The close goes ahead, so masks the person agreed to leave out
            # of the folder are now left in the working copy alone.
            _tell_persistence(widget, "confirm_left")
        if reissue is not None:
            reissue()

    def _hide_dialog(self) -> None:
        dialog = self._dialog
        if dialog is None:
            return
        if not isalive(dialog):
            self._dialog = None
            return
        dialog.hide()

    def _delete_dialog(self) -> None:
        dialog = self._dialog
        self._dialog = None
        if dialog is None or not isalive(dialog):
            return
        dialog.hide()
        dialog.deleteLater()

    def _start_worker_poll(
        self,
        epoch: int,
        *,
        failure_message: str | None = None,
    ) -> None:
        self._poll_epoch = epoch
        self._poll_failure_message = failure_message
        if not self._worker_poll_timer.isActive():
            self._worker_poll_timer.start()

    def _stop_worker_poll(self) -> None:
        self._worker_poll_timer.stop()
        self._poll_epoch = None
        self._poll_failure_message = None

    def _poll_shutdown_state(self) -> None:
        epoch = self._poll_epoch
        if epoch is None or epoch != self._epoch or not self._pending:
            self._stop_worker_poll()
            return
        message = self._poll_failure_message
        if message is None:
            self._on_quiesced(epoch)
            return
        self._show_failed(epoch, message)

    def _reissue_dock_close(self) -> None:
        widget = self._widget()
        if widget is None:
            return
        self._allow_dock_close = True
        widget.close()

    def _reissue_main_window_close(self) -> None:
        main_window = self._main_window()
        if main_window is None:
            return
        self._allow_main_close = True
        self._allow_app_quit = True
        main_window.close()

    def _reissue_application_quit(self) -> None:
        self._allow_app_quit = True
        self._app.quit()


def install_application_shutdown_guard(
    widget: QWidget,
) -> ApplicationShutdownGuard | None:
    """Attach the live dock to the application-owned shutdown receiver."""

    global _APPLICATION_SHUTDOWN_GUARD
    app = QApplication.instance()
    if app is None:
        return None
    guard = _APPLICATION_SHUTDOWN_GUARD
    if guard is None or guard.parent() is not app:
        guard = ApplicationShutdownGuard(app)
        _APPLICATION_SHUTDOWN_GUARD = guard
    guard.attach(widget)
    return guard


def _tell_persistence(widget, method: str) -> None:
    """Call a method of the dock's folder persistence, which may be gone during teardown."""

    try:
        getattr(widget._cohort_persistence, method)()
    except (AttributeError, RuntimeError):
        pass


def _durable_checkpoint_exists(checkpoint: object | None) -> bool:
    if not isinstance(checkpoint, DurableWorkingCheckpoint):
        return False
    path = getattr(checkpoint, "path", None)
    if path is None:
        return False
    root = Path(path)
    return bool(
        root.is_dir() and (root / "working.yaml").is_file() and (root / "working.zarr").is_dir()
    )
