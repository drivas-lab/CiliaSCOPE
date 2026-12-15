"""The Qt worker that runs a training job off the interface thread.

A training run lasts minutes to hours, so it runs on a ``QThread`` and reports
progress back through signals; napari stays responsive throughout.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from qtpy.QtCore import QObject, Signal, Slot

from ciliascope_napari.shared.copy.failure_text import plain_failure_reason, worker_failure_text


class TrainingWorker(QObject):
    """Run or resume one training job; ``stop()`` asks the run to stop at its next check."""

    progress = Signal(object)
    succeeded = Signal(object)
    # The outcome (refused, stopped or failed) and its message in plain words.
    ended = Signal(str, str)
    finished = Signal()

    def __init__(self, call: Callable[..., object]) -> None:
        super().__init__()
        self._call = call
        self.cancel = threading.Event()

    def stop(self) -> None:
        self.cancel.set()

    @Slot()
    def run(self) -> None:
        from ciliascope.training.jobs.errors import TrainingRefused, TrainingStopped

        try:
            result = self._call(progress=self.progress.emit, cancel=self.cancel)
        except (TrainingRefused, TrainingStopped) as error:
            # Both are said to the person as the job wrote them.
            outcome = "refused" if isinstance(error, TrainingRefused) else "stopped"
            self.ended.emit(outcome, plain_failure_reason(error) or "")
        except Exception as error:  # the run records its own state; the tab must still learn it ended
            # A failure is said in plain words; the error, with the exit
            # code, paths and traceback, goes to the session log.
            self.ended.emit("failed", worker_failure_text(error))
        else:
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


__all__ = ["TrainingWorker"]
