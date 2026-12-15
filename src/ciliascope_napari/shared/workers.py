"""Run a callable off the UI thread without a teardown-time QThread abort.

The thread is unparented and held in a module-level registry (not on any
widget) until it is deleted, so closing the dock mid-run never destroys a
running QThread, the failure mode that aborts on Linux/PySide6.

The worker thread only calls the callable and stores its outcome on the thread
object. The thread's finished signal is queued to the UI thread, where the
outcome is read, the callable released and the callback run; the thread object
lives on the UI thread and is deleted there too. Nothing Python-wrapped is torn
down on the worker thread, because that teardown takes the interpreter lock and
can do so while Qt holds one of its connection locks. The UI thread, connecting
a signal for the next worker, holds the interpreter lock and waits for that
connection lock, and the two threads deadlock.
"""
from __future__ import annotations

import weakref
from collections.abc import Callable

from qtpy.compat import isalive
from qtpy.QtCore import QCoreApplication, QObject, Qt, QThread, Slot

from ciliascope_napari.shared.copy.failure_text import worker_failure_text

# Keep-alive registries: pin each worker thread and callback receiver so the
# binding does not collect them when the widget that started the work goes
# away. Every add and discard happens on the UI thread.
_ACTIVE_WORKERS: set[QThread] = set()
_ACTIVE_CALLBACK_RECEIVERS: set[QObject] = set()


def _register_active_worker(thread: QThread) -> None:
    _ACTIVE_WORKERS.add(thread)


def _release_active_worker(thread: QThread) -> None:
    _ACTIVE_WORKERS.discard(thread)


def _register_callback_receiver(receiver: QObject) -> None:
    _ACTIVE_CALLBACK_RECEIVERS.add(receiver)


def _release_callback_receiver(receiver: QObject) -> None:
    _ACTIVE_CALLBACK_RECEIVERS.discard(receiver)


def active_worker_threads() -> tuple[QThread, ...]:
    """Return a stable snapshot of process-owned background worker threads."""

    return tuple(_ACTIVE_WORKERS)


def active_worker_count() -> int:
    """Return how many process-owned background workers are still live."""

    return len(_ACTIVE_WORKERS)


def active_callback_receiver_count() -> int:
    """Return how many UI callback receivers await signal delivery."""

    return len(_ACTIVE_CALLBACK_RECEIVERS)


class _CallbackReference:
    """Avoid pinning a QObject solely because one of its methods is a callback."""

    def __init__(self, callback: Callable | None) -> None:
        owner = getattr(callback, "__self__", None)
        if callback is not None and isinstance(owner, QObject):
            self._owner_ref = weakref.ref(owner)
            self._method_name = callback.__name__
            self._strong = None
        else:
            self._owner_ref = None
            self._method_name = None
            self._strong = callback

    def resolve(self) -> Callable | None:
        if self._owner_ref is None:
            return self._strong
        owner = self._owner_ref()
        if owner is None or not isalive(owner):
            return None
        return getattr(owner, self._method_name)

    def clear(self) -> None:
        self._owner_ref = None
        self._method_name = None
        self._strong = None


class _WorkerThread(QThread):
    def __init__(self, fn: Callable[[], object]) -> None:
        super().__init__()
        self._fn: Callable[[], object] | None = fn
        self._outcome: tuple[bool, object] | None = None

    def run(self) -> None:
        try:
            self._outcome = (True, self._fn())
        except Exception as exc:  # a worker must never crash its thread
            self._outcome = (False, exc)

    def take_outcome(self) -> tuple[bool, object]:
        """Release the callable and return ``(succeeded, result or exception)``."""

        self._fn = None
        outcome, self._outcome = self._outcome, None
        if outcome is None:
            return False, RuntimeError("background worker finished without an outcome")
        return outcome


class _CallbackReceiver(QObject):
    """Deliver a worker's outcome through an object with UI-thread affinity."""

    def __init__(
        self,
        thread: _WorkerThread,
        on_done: Callable[[object], None],
        on_failed: Callable[[str], None] | None,
    ) -> None:
        super().__init__(QCoreApplication.instance())
        self._thread: _WorkerThread | None = thread
        self._on_done = _CallbackReference(on_done)
        self._on_failed = _CallbackReference(on_failed)

    def _dispose(self) -> None:
        self._thread = None
        self._on_done.clear()
        self._on_failed.clear()
        _release_callback_receiver(self)
        self.deleteLater()

    @Slot()
    def handle_finished(self) -> None:
        thread = self._thread
        try:
            if thread is None:
                return
            succeeded, value = thread.take_outcome()
            if succeeded:
                callback = self._on_done.resolve()
                if callback is not None:
                    callback(value)
            else:
                callback = self._on_failed.resolve()
                if callback is not None:
                    callback(worker_failure_text(value))
        finally:
            self._dispose()


def run_in_background(
    fn: Callable[[], object],
    on_done: Callable[[object], None],
    on_failed: Callable[[str], None] | None = None,
) -> QThread:
    """Run ``fn`` on a worker thread and deliver its result to ``on_done``.

    Returns the started :class:`QThread` so the caller can query
    ``isRunning()`` at teardown. The thread cleans itself up on completion.
    """
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() != app.thread():
        raise RuntimeError("run_in_background must be called from the Qt UI thread")
    thread = _WorkerThread(fn)
    receiver = _CallbackReceiver(thread, on_done, on_failed)
    _register_active_worker(thread)
    _register_callback_receiver(receiver)
    receiver.destroyed.connect(_release_callback_receiver)
    # finished is emitted on the worker thread and queued to the UI thread,
    # where the receiver delivers the outcome before the thread is deleted;
    # the registry release runs during that deletion.
    thread.finished.connect(receiver.handle_finished, Qt.QueuedConnection)
    thread.finished.connect(thread.deleteLater, Qt.QueuedConnection)
    thread.destroyed.connect(lambda _obj=None: _release_active_worker(thread))
    thread.start()
    return thread


def live_thread_or_none(thread: QThread | None) -> QThread | None:
    """Return ``thread`` while it is running, otherwise ``None``.

    A worker thread from :func:`run_in_background` deletes its C++ object
    on completion; a Python reference that outlived it raises
    ``RuntimeError`` on any call, which here means the thread is gone.
    """
    if thread is None:
        return None
    try:
        running = thread.isRunning()
    except RuntimeError:
        return None
    return thread if running else None


def stop_thread_on_close(thread: QThread | None, *, timeout_ms: int = 2000) -> None:
    """Wait up to ``timeout_ms`` for a still-running worker's callable to return.

    Called from a widget's ``closeEvent`` so closing the widget never
    destroys a ``QThread`` mid-run. The callable cannot be interrupted; a
    thread still running after the wait stays pinned by the registry.
    """
    live = live_thread_or_none(thread)
    if live is not None:
        live.wait(timeout_ms)


__all__ = [
    "active_callback_receiver_count",
    "active_worker_count",
    "active_worker_threads",
    "live_thread_or_none",
    "run_in_background",
    "stop_thread_on_close",
]
