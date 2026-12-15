"""Run per-object measurement on a live in-memory payload, off the UI thread.

This measures the masks the user is editing right now, with no finalized
package on disk: it takes an array snapshot captured on the UI thread,
builds an in-memory payload in the headless core, runs the measurement
profile over it, and writes the CSV bundle, with no package on disk. The
worker touches no Qt object and no napari layer; the section captures every
array and identity value before the worker starts. The measurement itself is
:func:`ciliascope.measurement.run.run_live_measurement`; this module owns only
the Qt worker lifecycle and the surface's status rendering.
"""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtCore import QObject, QThread, Signal, Slot
from qtpy.QtWidgets import QLabel, QWidget

from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.measurement.run import (
    LiveMeasurementRequest,
    LiveMeasurementResult,
    run_live_measurement,
)
from ciliascope_napari.surfaces.annotate.save.export_result_block import ExportResultBlock
from ciliascope_napari.surfaces.measure.measurement_notices_block import (
    MeasurementNoticesBlock,
    clipping_notices,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure


_FAILED_PREFIX = "Measurement failed: "
# Said on hover over the result of a run whose masks no saved image backs:
# the run records no model behind them.
QUICK_LOOK_NOTE = (
    "Quick look: measured from the masks on screen; measure a saved image "
    "for results that record the model behind its masks."
)


class _LiveMeasurementWorker(QObject):
    succeeded = Signal(object)  # LiveMeasurementResult
    failed = Signal(object)  # the raised exception
    finished = Signal()

    def __init__(self, request: LiveMeasurementRequest) -> None:
        super().__init__()
        self._request = request

    @Slot()
    def run(self) -> None:
        try:
            result = run_live_measurement(self._request)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(exc)
        finally:
            self.finished.emit()


class LiveMeasurementController(QObject):
    """Own the Measure surface's live-measurement worker lifecycle."""

    def __init__(
        self,
        *,
        owner: QWidget,
        build_request: Callable[[], LiveMeasurementRequest],
        status_label: QLabel,
        result_block: ExportResultBlock,
        notices_block: MeasurementNoticesBlock,
        on_finished: Callable[[], None],
        on_succeeded: Callable[[], bool] | None = None,
        on_results_rendered: Callable[[], None] | None = None,
        current_sample_id: Callable[[], str] | None = None,
        results_panel=None,
        marker_library: Callable[[], MarkerLibrary] | None = None,
    ) -> None:
        super().__init__(owner)
        self._owner = owner
        self._build_request = build_request
        self._status_label = status_label
        self._result_block = result_block
        self._notices_block = notices_block
        self._results_panel = results_panel
        # The library the run's markers are named from in its clipping notices.
        self._marker_library = marker_library
        self._on_finished = on_finished
        self._on_succeeded_cb = on_succeeded
        self._on_results_rendered = on_results_rendered
        # The run records which sample it measured; a worker result that
        # arrives after the user switched samples must not repaint this
        # surface's status onto the sample they switched to.
        self._current_sample_id = current_sample_id
        self._run_sample_id: str | None = None
        self._thread: QThread | None = None
        self._worker: _LiveMeasurementWorker | None = None

    def is_running(self) -> bool:
        return self._thread is not None

    def active_measurement_thread(self) -> QThread | None:
        """Return the live worker thread or ``None`` when idle.

        The dock's close handler folds this thread into the same
        wait-and-orphan grace as the inference workers, so widget teardown
        never destroys a QThread that is still running a measurement.
        """

        return self._thread

    def _run_outlived_its_sample(self) -> bool:
        """True once the active sample is no longer the run's sample.

        The worker's result slots arrive on later event-loop turns, so a
        sample switch can land between the run and its result. The run gate
        refuses to start without a non-empty sample id, so an id-only check
        is unambiguous here: no ``None`` sample can start a run and read as
        a spurious match. With no active run there is nothing to outlive.
        """

        if self._run_sample_id is None or self._current_sample_id is None:
            return False
        return self._run_sample_id != self._current_sample_id()

    def run(self) -> None:
        if self._thread is not None:
            return
        # Snapshot the layers and identity on the UI thread; the worker
        # sees only plain arrays and values, never a live napari layer.
        request = self._build_request()
        self._run_sample_id = request.sample_id

        thread = QThread(self._owner)
        worker = _LiveMeasurementWorker(request)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(thread.quit)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_worker)
        self._thread = thread
        self._worker = worker
        self._notices_block.clear()
        self._status_label.setText("Measuring this image…")
        thread.start()

    @Slot(object)
    def _on_succeeded(self, result: LiveMeasurementResult) -> None:
        if self._run_outlived_its_sample():
            return
        # The section captured the mask revision/signature when this run
        # started. Let it reject a result whose masks changed before this slot
        # settles *before* any receipt or table is rendered; otherwise a
        # mutation can clear the old result and this late callback immediately
        # republishes stale numbers for the earlier snapshot.
        if self._on_succeeded_cb is not None and not self._on_succeeded_cb():
            return
        # The result line says the run is done and opens its folder; the
        # numbers are in the summary under it, the tables in that folder.
        self._status_label.setText("")
        self._status_label.setToolTip("")
        self._result_block.show_success(
            title="Measured this image",
            body="",
            open_folder_path=result.output_dir,
        )
        self._result_block.title_label.setToolTip(
            QUICK_LOOK_NOTE if result.provenance_tier == "quick_look" else ""
        )
        # Render the written per-cilium numbers in the panel before the
        # section's success callback runs, so its mask-identity link guard
        # reads the freshly loaded result. The clipping notices are counted
        # from the rows the panel loaded.
        clipping: tuple[str, ...] = ()
        if self._results_panel is not None:
            self._results_panel.show_run(
                result.output_dir, result.property_summaries
            )
            if self._marker_library is not None:
                clipping = clipping_notices(
                    self._results_panel.current_result(), self._marker_library()
                )
        self._notices_block.show_notices((*result.notices, *clipping))
        if self._results_panel is not None and self._on_results_rendered is not None:
            self._on_results_rendered()

    @Slot(object)
    def _on_failed(self, error: BaseException) -> None:
        if self._run_outlived_its_sample():
            return
        message = user_facing_failure("Measurement", error)
        # The exception and its causes are in the session log. The result
        # line says the failure once: its title, then why.
        self._status_label.setText("")
        self._status_label.setToolTip("")
        self._notices_block.clear()
        reason = message.removeprefix(_FAILED_PREFIX)
        self._result_block.show_error(
            title="Measurement failed",
            body=reason[:1].upper() + reason[1:],
        )

    @Slot()
    def _clear_worker(self) -> None:
        self._thread = None
        self._worker = None
        self._run_sample_id = None
        self._on_finished()


__all__ = ["LiveMeasurementController"]
