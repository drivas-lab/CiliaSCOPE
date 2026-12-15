"""Off-thread worker that runs a cohort predict/measure batch job.

The heavy work is the headless :func:`predict_batch` / :func:`measure_batch`,
which the controller wraps in a ``job`` closure that takes a progress reporter
and a cancel predicate. This worker only runs that closure on a background
thread and ferries its progress, result, and failure back as signals, so the
UI thread stays free for navigation while a cohort predicts or measures. It
touches no Qt object beyond its own signals and no napari layer.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from qtpy.QtCore import QObject, Signal, Slot


class CohortBatchScopeWorker(QObject):
    """Runs one cohort batch job, reporting progress and cooperating on cancel."""

    progressed = Signal(str)
    field_event = Signal(object)
    """One :class:`~ciliascope.batch.progress.FieldProgress` per driver report."""
    succeeded = Signal(object)
    failed = Signal(object)
    """The raised exception, translated for display by the controller."""
    finished = Signal()

    def __init__(
        self,
        job: Callable[
            [Callable[[str], None], Callable[[], bool], Callable[[object], None]],
            object,
        ],
    ) -> None:
        super().__init__()
        self._job = job
        self._cancel = threading.Event()

    def request_cancel(self) -> None:
        """Ask the running job to stop before its next field (cooperative)."""

        self._cancel.set()

    @Slot()
    def run(self) -> None:
        try:
            result = self._job(
                self.progressed.emit, self._cancel.is_set, self.field_event.emit
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(exc)
        finally:
            self.finished.emit()


__all__ = ["CohortBatchScopeWorker"]
