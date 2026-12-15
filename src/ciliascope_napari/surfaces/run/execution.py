"""QThread execution lifecycle for the Run surface."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from qtpy.QtCore import Qt, QThread
from qtpy.QtWidgets import QProgressBar, QPushButton, QWidget

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.runtime.runner_metadata import runner_source_model_id
from ciliascope.inference.profiles.model_profile_store import (
    nucleus_dispatch_extra_env,
    nucleus_runner_id_for_profile_id,
)
from ciliascope.runtime.child_env import CILIUM_PROFILE_ID_ENV_VAR
from ciliascope_napari.shared.debug.session_log import (
    log_run_begin,
    log_run_cancel_requested,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.run.presentation import (
    RunCancelButtonState,
    present_cilium_cancel_action,
    present_nucleus_cancel_action,
)
from ciliascope_napari.surfaces.run.records import (
    CiliumRunContext,
    NucleusRunContext,
    RunLogContext,
)
from ciliascope_napari.surfaces.run.workers import (
    _CiliumRunWorker,
    _NucleusRunWorker,
)


class RunExecutionController:
    """Own the worker/thread lifecycle for nucleus and cilium prediction runs.

    The run workers emit ``succeeded``, ``failed``, and ``finished`` from
    their own ``QThread``. Every slot connected to those signals needs a
    receiver that lives on the GUI thread; otherwise Qt has no receiver
    thread to target and delivers the slot as a direct call in the worker
    thread, where touching a QWidget races the GUI thread and clears the
    thread reference the section waits on before the run result has been
    applied. The controller is a plain object with no Qt thread affinity,
    so it never connects its own methods to a worker. The Run section is a
    ``QObject`` on the GUI thread and supplies every worker slot: the
    run-applied and failure handlers and the ``settle_nucleus`` /
    ``settle_cilium`` teardown callbacks. Qt therefore resolves the section as
    the receiver and queues each slot onto the GUI thread. Result handlers
    follow ``succeeded`` / ``failed`` in emission order, while teardown is
    driven by ``QThread.finished`` so the controller never publishes an idle
    state while the underlying thread remains live. The teardown body lives here as
    :meth:`finish_nucleus_run` / :meth:`finish_cilium_run`. Keeping the
    controller off the widget tree also leaves it out of the per-run Qt
    teardown graph.
    """

    def __init__(
        self,
        *,
        parent: QWidget,
        state: AnnotationState,
        elapsed_timer: Callable[[], float],
        run_nucleus_button: QPushButton,
        cancel_nucleus_button: QPushButton,
        nucleus_run_progress: QProgressBar,
        run_cilium_button: QPushButton,
        cancel_cilium_button: QPushButton,
        cilium_run_progress: QProgressBar,
        apply_cancel_button_state: Callable[[QPushButton, RunCancelButtonState], None],
        refresh_nucleus_button: Callable[[], None],
        refresh_nucleus_replace_button: Callable[[], None],
        refresh_cilium_button: Callable[[], None],
        refresh_cilium_replace_button: Callable[[], None],
        clear_nucleus_failure_panel: Callable[[], None],
        clear_cilium_failure_panel: Callable[[], None],
        chain_pending_cilium: Callable[[], None],
        settle_nucleus: Callable[[], None],
        settle_cilium: Callable[[], None],
    ) -> None:
        self._parent = parent
        self._state = state
        self._elapsed_timer = elapsed_timer
        self._run_nucleus_button = run_nucleus_button
        self._cancel_nucleus_button = cancel_nucleus_button
        self._nucleus_run_progress = nucleus_run_progress
        self._run_cilium_button = run_cilium_button
        self._cancel_cilium_button = cancel_cilium_button
        self._cilium_run_progress = cilium_run_progress
        self._apply_cancel_button_state = apply_cancel_button_state
        self._refresh_nucleus_button = refresh_nucleus_button
        self._refresh_nucleus_replace_button = refresh_nucleus_replace_button
        self._refresh_cilium_button = refresh_cilium_button
        self._refresh_cilium_replace_button = refresh_cilium_replace_button
        self._clear_nucleus_failure_panel = clear_nucleus_failure_panel
        self._clear_cilium_failure_panel = clear_cilium_failure_panel
        self._chain_pending_cilium = chain_pending_cilium
        self._settle_nucleus = settle_nucleus
        self._settle_cilium = settle_cilium

        self.nucleus_thread: QThread | None = None
        self.nucleus_worker: _NucleusRunWorker | None = None
        self.nucleus_context: NucleusRunContext | None = None
        self.nucleus_log_context: RunLogContext | None = None
        self.nucleus_merge_policy = "auto"
        self.cilium_thread: QThread | None = None
        self.cilium_worker: _CiliumRunWorker | None = None
        self.cilium_context: CiliumRunContext | None = None
        self.cilium_log_context: RunLogContext | None = None
        self.cilium_merge_policy = "auto"

    def start_nucleus(
        self,
        *,
        runner: object | None,
        profile_id: str | None,
        nucleus_image: np.ndarray,
        pixel_size_um: float,
        device_label: str | None,
        nucleus_diameter_px: float | None,
        context: NucleusRunContext,
        on_succeeded: Callable[..., None],
        on_failed: Callable[..., None],
    ) -> None:
        thread = QThread(self._parent)
        self.nucleus_context = context
        runner_id: str | None = None
        extra_env: dict[str, str] = {}
        if profile_id is not None:
            runner_id = nucleus_runner_id_for_profile_id(profile_id)
            extra_env.update(nucleus_dispatch_extra_env(profile_id))
        # The diameter travels as a per-request runner argument rather
        # than worker-identity environment: it is applied at eval time
        # and selects no model state, so one warm worker serves fixed-
        # and native-resolution requests alike.
        runner_kwargs = (
            None
            if nucleus_diameter_px is None
            else {"nucleus_diameter_px": float(nucleus_diameter_px)}
        )
        source_runner_id = (
            runner_source_model_id(runner) if runner is not None else runner_id
        )
        started_at = float(self._elapsed_timer())
        self.nucleus_log_context = RunLogContext(
            target="nucleus",
            runner_id=source_runner_id,
            profile_id=profile_id,
            device=device_label,
            merge_policy=self.nucleus_merge_policy,
            start_elapsed_seconds=started_at,
        )
        worker = _NucleusRunWorker(
            runner=runner,
            runner_id=runner_id,
            nucleus_image=nucleus_image,
            pixel_size_um=pixel_size_um,
            elapsed_timer=self._elapsed_timer,
            started_at=started_at,
            extra_env=extra_env or None,
            runner_kwargs=runner_kwargs,
        )
        worker.moveToThread(thread)
        log_run_begin(
            self._state,
            target="nucleus",
            merge_policy=self.nucleus_merge_policy,
            runner_id=source_runner_id,
            profile_id=profile_id,
            device=device_label,
            input_shapes=(tuple(nucleus_image.shape),),
        )
        thread.started.connect(worker.run)
        worker.succeeded.connect(on_succeeded)
        worker.failed.connect(on_failed)
        worker.finished.connect(thread.quit, Qt.DirectConnection)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(self._settle_nucleus)
        thread.finished.connect(thread.deleteLater)
        self.nucleus_thread = thread
        self.nucleus_worker = worker
        self.show_nucleus_cancel_button()
        self._clear_nucleus_failure_panel()
        self._refresh_nucleus_replace_button()
        self._refresh_cilium_button()
        self._refresh_cilium_replace_button()
        self._nucleus_run_progress.setVisible(True)
        thread.start()

    def start_cilium(
        self,
        *,
        runner: object | None,
        runner_id: str | None,
        extra_env: Mapping[str, str] | None,
        nucleus_image: np.ndarray,
        cilium_image: np.ndarray,
        pixel_size_um: float,
        cilium_filter_overrides: Mapping[str, object] | None,
        cilium_length_bounds: CiliumLengthBounds,
        object_count_hint: int | None = None,
        nucleus_instances: np.ndarray | None = None,
        device_label: str | None,
        context: CiliumRunContext,
        on_succeeded: Callable[..., None],
        on_failed: Callable[..., None],
    ) -> None:
        thread = QThread(self._parent)
        self.cilium_context = context
        source_runner_id = (
            runner_source_model_id(runner) if runner is not None else runner_id
        )
        profile_id = None
        if extra_env is not None:
            profile_id = extra_env.get(CILIUM_PROFILE_ID_ENV_VAR)
        started_at = float(self._elapsed_timer())
        self.cilium_log_context = RunLogContext(
            target="cilium",
            runner_id=source_runner_id,
            profile_id=profile_id,
            device=device_label,
            merge_policy=self.cilium_merge_policy,
            start_elapsed_seconds=started_at,
        )
        worker = _CiliumRunWorker(
            runner=runner,
            runner_id=runner_id,
            extra_env=extra_env,
            nucleus_image=nucleus_image,
            cilium_image=cilium_image,
            pixel_size_um=pixel_size_um,
            cilium_filter_overrides=cilium_filter_overrides,
            cilium_length_bounds=cilium_length_bounds,
            object_count_hint=object_count_hint,
            nucleus_instances=nucleus_instances,
            elapsed_timer=self._elapsed_timer,
            started_at=started_at,
        )
        worker.moveToThread(thread)
        log_run_begin(
            self._state,
            target="cilium",
            merge_policy=self.cilium_merge_policy,
            runner_id=source_runner_id,
            profile_id=profile_id,
            device=device_label,
            input_shapes=(tuple(nucleus_image.shape), tuple(cilium_image.shape)),
        )
        thread.started.connect(worker.run)
        worker.succeeded.connect(on_succeeded)
        worker.failed.connect(on_failed)
        worker.finished.connect(thread.quit, Qt.DirectConnection)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(self._settle_cilium)
        thread.finished.connect(thread.deleteLater)
        self.cilium_thread = thread
        self.cilium_worker = worker
        self.show_cilium_cancel_button()
        self._clear_cilium_failure_panel()
        self._refresh_cilium_replace_button()
        self._cilium_run_progress.setVisible(True)
        thread.start()

    def clear_nucleus(self) -> None:
        self.nucleus_thread = None
        self.nucleus_worker = None
        self.nucleus_context = None
        self.nucleus_log_context = None
        self.nucleus_merge_policy = "auto"
        self._refresh_nucleus_button()
        self._refresh_nucleus_replace_button()
        self._refresh_cilium_button()

    def clear_cilium(self) -> None:
        self.cilium_thread = None
        self.cilium_worker = None
        self.cilium_context = None
        self.cilium_log_context = None
        self.cilium_merge_policy = "auto"
        self._refresh_cilium_button()
        self._refresh_cilium_replace_button()

    def finish_nucleus_run(self) -> None:
        """Settle every nucleus-run teardown step in one event-loop turn.

        Invoked on the GUI thread by the section's ``thread.finished`` slot.
        Clearing the thread reference, hiding the progress bar, restoring
        the run button, and chaining a pending cilium run run together in
        one slot so an observer waiting for ``nucleus_thread`` to clear
        never resumes on a half-settled UI (the progress bar still shown,
        the run button still hidden). Because the section connects this after
        the run-applied handler, ``nucleus_thread is None`` coincides with
        the exited worker thread, the applied prediction, and the fully restored idle state. The
        run-button restore still follows the thread-reference clear, which
        it relies on.
        """

        self.clear_nucleus()
        self.hide_nucleus_progress()
        self.show_nucleus_run_button()
        self._chain_pending_cilium()

    def finish_cilium_run(self) -> None:
        """Settle every cilium-run teardown step in one event-loop turn.

        Invoked on the GUI thread by the section's ``thread.finished`` slot;
        the cilium counterpart to :meth:`finish_nucleus_run`. Clears the
        thread reference, hides the progress bar, and restores the run
        button in one slot so a waiter on ``cilium_thread`` never observes a
        half-settled UI.
        """

        self.clear_cilium()
        self.hide_cilium_progress()
        self.show_cilium_run_button()

    def hide_nucleus_progress(self) -> None:
        self._nucleus_run_progress.setVisible(False)

    def hide_cilium_progress(self) -> None:
        self._cilium_run_progress.setVisible(False)

    def nucleus_is_running(self) -> bool:
        return self.nucleus_thread is not None

    def cilium_is_running(self) -> bool:
        return self.cilium_thread is not None

    def elapsed_for_log_context(self, context: RunLogContext | None) -> float | None:
        if context is None:
            return None
        return max(0.0, float(self._elapsed_timer()) - context.start_elapsed_seconds)

    def active_threads(self) -> tuple[QThread | None, QThread | None]:
        return (self.nucleus_thread, self.cilium_thread)

    def cancel_all(self) -> None:
        worker = self.nucleus_worker
        if worker is not None:
            log_run_cancel_requested(self._state, target="nucleus", source="all")
            worker.cancel()
        worker = self.cilium_worker
        if worker is not None:
            log_run_cancel_requested(self._state, target="cilium", source="all")
            worker.cancel()

    def show_nucleus_cancel_button(self) -> None:
        self._run_nucleus_button.setVisible(False)
        self._run_nucleus_button.setEnabled(False)
        self._run_nucleus_button.setToolTip("Nuclei are being found.")
        self._apply_cancel_button_state(
            self._cancel_nucleus_button,
            present_nucleus_cancel_action(visible=True, cancelling=False),
        )

    def show_nucleus_run_button(self) -> None:
        self._apply_cancel_button_state(
            self._cancel_nucleus_button,
            present_nucleus_cancel_action(visible=False, cancelling=False),
        )
        self._run_nucleus_button.setVisible(True)

    def show_cilium_cancel_button(self) -> None:
        self._run_cilium_button.setVisible(False)
        self._run_cilium_button.setEnabled(False)
        self._run_cilium_button.setToolTip("Cilia are being found.")
        self._apply_cancel_button_state(
            self._cancel_cilium_button,
            present_cilium_cancel_action(visible=True, cancelling=False),
        )

    def show_cilium_run_button(self) -> None:
        self._apply_cancel_button_state(
            self._cancel_cilium_button,
            present_cilium_cancel_action(visible=False, cancelling=False),
        )
        self._run_cilium_button.setVisible(True)

    def cancel_nucleus_from_button(self) -> None:
        worker = self.nucleus_worker
        if worker is None:
            return
        log_run_cancel_requested(self._state, target="nucleus", source="button")
        self._apply_cancel_button_state(
            self._cancel_nucleus_button,
            present_nucleus_cancel_action(visible=True, cancelling=True),
        )
        worker.cancel()

    def cancel_cilium_from_button(self) -> None:
        worker = self.cilium_worker
        if worker is None:
            return
        log_run_cancel_requested(self._state, target="cilium", source="button")
        self._apply_cancel_button_state(
            self._cancel_cilium_button,
            present_cilium_cancel_action(visible=True, cancelling=True),
        )
        worker.cancel()
