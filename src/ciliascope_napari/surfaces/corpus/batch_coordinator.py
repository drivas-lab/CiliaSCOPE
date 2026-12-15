"""Sequential batch cilium-finding queue over corpus rows.

The corpus table can dispatch cilium prediction across many registered sample
packages at once. Running them concurrently would fight over the one per-sample
surface, so this coordinator drives them one at a time: it loads each package
into the per-sample surface, waits for that package's prediction thread to
finish, then advances. It reaches the per-sample surface through the narrow
``PerSampleDockPort`` registered for the viewer rather than holding the widget
itself.

It carries no scientific logic: inference itself lives in the per-sample run
surface. This is Qt/thread orchestration only, which is why it stays in the
napari shell rather than the headless core.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QTimer

from ciliascope.datasets.package_batch_ops import BatchOpResult
from ciliascope.io.package.reader import load_sample_package
from ciliascope_napari.shared.viewer.viewer_registry import get_per_sample_dock_port


def batch_progress_text(sample_name: str, position: int, total: int) -> str:
    """The progress line while cilia are being found in one sample of a batch."""

    return f"Finding cilia in {sample_name}: {position} of {total}."


def batch_stopping_text(sample_name: str) -> str:
    """The progress line after Stop, while the sample under way finishes."""

    return f"Stopping after {sample_name}…"


# Called with the progress line and whether a stop was asked for while a
# batch runs, and with ``None`` once it has ended.
BatchProgressListener = Callable[[str | None, bool], None]


def _packages(count: int) -> str:
    return "1 image" if count == 1 else f"{count} images"


def _sample_id_for_package(package_dir: Path) -> str:
    return load_sample_package(package_dir / "sample.yaml").sample_id


class CorpusBatchCoordinator:
    """Drive batch cilium finding across corpus rows, one package at a time."""

    def __init__(self, *, viewer, status) -> None:
        self._viewer = viewer
        # ``status`` is a StatusAggregator; the coordinator routes progress and
        # stop reasons through the host footer's ``training_event`` source and
        # real failures through ``runtime_error``.
        self._status = status
        self._queue: list[Path] = []
        self._total = 0
        self._first_load_already_guarded = False
        # The package whose cilia are being found, while a batch runs.
        self._current: Path | None = None
        # The queue position of ``_current``, counting from 1.
        self._position = 0
        # How many packages of this batch had their cilia searched for.
        self._searched = 0
        self._stop_requested = False
        self._listener: BatchProgressListener | None = None

    def set_progress_listener(self, listener: BatchProgressListener | None) -> None:
        """Tell ``listener`` the progress line while a batch runs, and ``None`` when it ends."""

        self._listener = listener

    def is_running(self) -> bool:
        """Whether a batch is queued or one of its samples is under way."""

        return self._current is not None or bool(self._queue)

    def request_stop(self) -> None:
        """Stop the batch once the sample under way is finished.

        The samples still queued are dropped at once; the one being searched
        runs to its end, so its masks are either written whole or not at all.
        """

        if not self.is_running():
            return
        self._queue = []
        self._stop_requested = True
        if self._current is not None:
            line = batch_stopping_text(self._current.name)
            self._status.set_source("training_event", line)
            self._notify(line)

    def _notify(self, line: str | None) -> None:
        if self._listener is not None:
            self._listener(line, self._stop_requested)

    def _end(self, message: str) -> None:
        """Leave the running state and say how the batch ended."""

        self._queue = []
        self._current = None
        self._stop_requested = False
        self._status.set_source("training_event", message)
        self._notify(None)

    def run(self, package_dirs: tuple[Path, ...]) -> BatchOpResult:
        per_sample = get_per_sample_dock_port(self._viewer)
        if per_sample is None or per_sample.cilium_run is None:
            raise RuntimeError(
                "open the per-sample dock from this row's Open action before finding "
                "cilia in a batch"
            )
        cilium_run = per_sample.cilium_run
        if cilium_run.is_cilium_running():
            raise RuntimeError("cilia are already being found in the open image")
        if cilium_run.is_nucleus_running():
            raise RuntimeError("nuclei are being found in the open image")
        outcome = per_sample.prepare_sample_transition(
            "run batch cilium prediction",
            lambda: self._begin(package_dirs),
            self._cancel_pending_transition,
        )
        if outcome == "cancel":
            raise RuntimeError("finding cilia was cancelled")
        if outcome == "proceed":
            self._begin(package_dirs)
        sample_ids = tuple(_sample_id_for_package(path) for path in package_dirs)
        if outcome == "proceed":
            return BatchOpResult(
                changed_sample_ids=sample_ids,
                message=f"Finding cilia in {_packages(len(sample_ids))}.",
            )
        return BatchOpResult(
            changed_sample_ids=(),
            message=(
                "Finding cilia waits for the draft to be saved before queuing "
                f"{_packages(len(sample_ids))}."
            ),
        )

    def _cancel_pending_transition(self) -> None:
        self._queue = []
        self._status.set_source(
            "training_event",
            "Finding cilia cancelled; the draft was not saved.",
        )

    def _begin(self, package_dirs: tuple[Path, ...]) -> None:
        self._queue = list(package_dirs)
        self._total = len(package_dirs)
        self._first_load_already_guarded = True
        self._stop_requested = False
        self._searched = 0
        self._start_next()

    def _start_next(self) -> None:
        finished = self._current
        if not self._queue:
            if self._stop_requested and finished is not None:
                self._end(
                    f"Finding cilia stopped after {finished.name}: "
                    f"{self._position} of {self._total} images searched."
                )
            else:
                self._end(f"Finished finding cilia in {_packages(self._searched)}.")
            return
        per_sample = get_per_sample_dock_port(self._viewer)
        if per_sample is None or per_sample.cilium_run is None:
            self._end("Finding cilia stopped: the image dock was closed.")
            return
        package_dir = self._queue.pop(0)
        guard = not self._first_load_already_guarded
        self._first_load_already_guarded = False
        if guard:
            outcome = per_sample.prepare_sample_transition(
                "continue batch cilium prediction",
                lambda: self._load_and_run(package_dir),
                lambda: self._stop_before(package_dir),
            )
            if outcome == "pending":
                return
            if outcome == "cancel":
                self._stop_before(package_dir)
                return
            self._load_and_run(package_dir)
            return
        self._load_and_run(package_dir)

    def _stop_before(self, package_dir: Path) -> None:
        self._end(f"Finding cilia stopped before opening {package_dir.name}.")

    def _load_and_run(self, package_dir: Path) -> None:
        per_sample = get_per_sample_dock_port(self._viewer)
        if per_sample is None or per_sample.cilium_run is None:
            self._stop_before(package_dir)
            return
        cilium_run = per_sample.cilium_run
        if not per_sample.open_package(package_dir, guard=False):
            self._stop_before(package_dir)
            return
        cilium_run.refresh_cilium_button()
        if not cilium_run.can_run_cilium():
            reason = cilium_run.cilium_run_blocker_text()
            self._end(f"Finding cilia stopped at {package_dir.name}: {reason}")
            return
        position = self._total - len(self._queue)
        self._current = package_dir
        self._position = position
        self._searched += 1
        line = batch_progress_text(package_dir.name, position, self._total)
        self._status.set_source("training_event", line)
        self._notify(line)
        cilium_run.run_cilium()
        thread = cilium_run.current_cilium_thread()
        if thread is None:
            QTimer.singleShot(0, self._start_next)
            return
        thread.finished.connect(self._start_next)
