"""Widget lifecycle coordination for the napari dock widget."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qtpy.compat import isalive
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QMainWindow,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_geometry import CILIASCOPE_DOCK_MIN_WIDTH_PX
from ciliascope_napari.shared.chrome.qt_utils import dock_widget_for, main_window_for
from ciliascope_napari.shared.viewer.viewer_registry import (
    get_per_sample_widget,
    qt_canvas_widget_for,
    unregister_per_sample_widget,
)
from ciliascope_napari.shell.shutdown_guard import ApplicationShutdownGuard

_ANNOTATOR_DOCK_DEFAULT_WIDTH_PX = 480
_ANNOTATOR_DOCK_MAX_START_WIDTH_PX = 900

# Worker QThreads that did not exit within the close-event grace are
# moved here so napari's widget teardown does not destroy a still-
# running QThread (Qt aborts the process under
# "QThread: Destroyed while thread is still running"). Each orphan
# removes itself from the set when its ``finished`` signal fires.
_ORPHANED_INFERENCE_THREADS: set = set()


def _release_orphaned_thread(thread) -> None:
    """Drop the strong reference to ``thread`` once it has finished."""

    _ORPHANED_INFERENCE_THREADS.discard(thread)


@dataclass(frozen=True)
class DockGeometryPort:
    widget: QWidget
    persist_width_timer: QTimer
    stop_widget_owned_timers: Callable[[], None]
    global_pan_filter: Any
    application_shutdown_guard: Callable[[], ApplicationShutdownGuard | None]


@dataclass(frozen=True)
class WorkerRunPort:
    flush_cohort_persistence: Callable[[], bool]
    prepare_sample_change: Callable[[str], bool]
    set_status_source: Callable[[str, str], None]
    get_train_tab: Callable[[], Any]
    run_section: Any
    basal_body_section: Any
    smart_add_coordinator: Any
    active_measurement_thread: Callable[[], Any]
    active_export_thread: Callable[[], Any]
    folder_run_is_running: Callable[[], bool]
    cancel_folder_run: Callable[[], None]
    active_folder_run_thread: Callable[[], Any]
    shutdown_thumbnails: Callable[[], None]
    # Told whether a close in which the person agreed to leave masks out of
    # the folder went ahead (the pending write is then let go) or was
    # refused (it stays, with its refusal line).
    close_went_ahead: Callable[[], None] = lambda: None
    close_refused: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class ViewerLayerEventsPort:
    viewer: Any
    layer_lifecycle_coord: Any
    layer_removed_callback_sections: tuple[Any, ...]
    # Undoes the viewer connections the debug instrumentation made, when it
    # was installed; safe to call when it was not.
    uninstall_debug_instrumentation: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class OverlayCleanupPort:
    selection_overlay: Any
    sample_loader_section: Any
    nucleus_object_editor: Any
    nucleus_object_overlay: Any
    cilium_overlap_overlay: Any


@dataclass(frozen=True)
class PreferenceStorePort:
    load_user_preferences: Callable[[], Any]
    update_and_save_preferences: Callable[..., Any]


# The footer while a model run on the open image is stopped so the dock can close.
STOPPING_BEFORE_CLOSING = "Stopping before closing…"

class WidgetLifecycleCoordinator:
    """Owns close, dock-width, viewer-detach, and pan-filter lifecycle."""

    def __init__(
        self,
        *,
        dock_geometry: DockGeometryPort,
        worker_runs: WorkerRunPort,
        viewer_layer_events: ViewerLayerEventsPort,
        overlay_cleanup: OverlayCleanupPort,
        preferences: PreferenceStorePort,
    ) -> None:
        self._dock = dock_geometry
        self._workers = worker_runs
        self._viewer_events = viewer_layer_events
        self._overlays = overlay_cleanup
        self._preferences = preferences
        # Total wall-clock budget for cancelled inference workers to
        # finish during ``closeEvent``. Five seconds is well above the
        # observed cancellation latency (cooperative tile boundary plus
        # subprocess teardown).
        self.inference_close_grace_seconds: float = 5.0
        # Dock-width persistence starts only after the dock has been shown
        # or given its startup width, so resizes from the layout passes
        # before that do not overwrite the saved preference.
        self.dock_width_persistence_ready = False
        self._last_observed_dock_width_px: int | None = None
        # The canvas the pan filter is installed on, kept so the filter is
        # removed from the same widget it was installed on.
        self._global_pan_filter_canvas: Any | None = None
        # The dock this widget sits in, once napari has put it in one. A
        # widget taken out of that dock without being closed lets go of the
        # viewer then, since nothing else would.
        self._host_dock: QDockWidget | None = None
        # Set once the widget has let go of the viewer's events and overlays.
        self._released_from_viewer = False
        # napari's own removal of the host dock, to run once a close asked
        # for from the dock's close button has gone through.
        self._remove_host_dock_after_close: Callable[[], None] | None = None

    @property
    def persist_width_timer(self) -> QTimer:
        return self._dock.persist_width_timer

    @property
    def global_pan_filter(self) -> Any:
        return self._dock.global_pan_filter

    def detach_from_viewer(self) -> None:
        viewer = self._viewer_events.viewer
        events = getattr(getattr(viewer, "layers", None), "events", None)
        if events is not None:
            layer_lifecycle = self._viewer_events.layer_lifecycle_coord
            disconnects = (
                ("inserted", layer_lifecycle.on_layer_inserted),
                ("removed", layer_lifecycle.on_layer_removed),
                ("removing", layer_lifecycle.guard_sample_layer_removed),
            )
            for event_name, callback in disconnects:
                emitter = getattr(events, event_name, None)
                if emitter is None:
                    continue
                try:
                    emitter.disconnect(callback)
                except Exception:
                    pass
            removed = getattr(events, "removed", None)
            if removed is not None:
                for section in self._viewer_events.layer_removed_callback_sections:
                    callback = getattr(section, "_on_layer_removed", None)
                    if callback is None:
                        continue
                    try:
                        removed.disconnect(callback)
                    except Exception:
                        pass
        if get_per_sample_widget(viewer) is self._dock.widget:
            unregister_per_sample_widget(viewer)

    def resolve_canvas_widget(self):
        return qt_canvas_widget_for(self._viewer_events.viewer)

    def install_global_pan_filter(self) -> None:
        canvas_widget = self.resolve_canvas_widget()
        if canvas_widget is None:
            return
        if not hasattr(canvas_widget, "installEventFilter"):
            return
        canvas_widget.installEventFilter(self._dock.global_pan_filter)
        # Keep the filter's Qt parent on the canvas so closing the viewer
        # without handle_close cannot leave a reference back to the dock.
        try:
            self._dock.global_pan_filter.setParent(canvas_widget)
        except (AttributeError, TypeError):
            pass
        self._dock.global_pan_filter.activate()
        self._global_pan_filter_canvas = canvas_widget

    def remove_global_pan_filter(self) -> None:
        canvas_widget = self._global_pan_filter_canvas
        if canvas_widget is None:
            return
        if hasattr(canvas_widget, "removeEventFilter"):
            canvas_widget.removeEventFilter(self._dock.global_pan_filter)
        try:
            self._dock.global_pan_filter.setParent(None)
        except (AttributeError, TypeError):
            pass
        self._dock.global_pan_filter.deactivate()
        self._global_pan_filter_canvas = None

    def route_dock_close_button(self, dock: QDockWidget) -> None:
        """Send the host dock's close button through this widget's own close.

        napari's close button calls the host dock's ``destroyOnClose``, which
        takes the widget out of the window without closing it: the question
        about unsaved edits, the wait for running work and the release of the
        viewer would all be skipped, and the widget would stay subscribed to
        the viewer's layer events while hidden. Here the button closes this
        widget first, and napari removes the dock only once that close went
        through; a refused close leaves the dock where it is.
        """

        remove = getattr(dock, "destroyOnClose", None)
        if not callable(remove) or getattr(dock, "_ciliascope_close_routed", False):
            return

        def close_then_remove() -> None:
            self.close_from_dock_button(dock, remove)

        dock.destroyOnClose = close_then_remove
        dock._ciliascope_close_routed = True

    def close_from_dock_button(
        self,
        dock: QDockWidget,
        remove: Callable[[], None],
    ) -> None:
        def remove_if_still_hosted() -> None:
            if not isalive(dock) or self.dock_widget() is not dock:
                return
            remove()

        self._remove_host_dock_after_close = remove_if_still_hosted
        self._dock.widget.close()

    def handle_close(self, event) -> None:
        held = self._close_or_refuse(event)
        remove_host_dock = self._remove_host_dock_after_close
        if event.isAccepted():
            self._remove_host_dock_after_close = None
            if remove_host_dock is not None:
                # Removed after the close event returns: napari reparents
                # this widget while taking the dock away.
                QTimer.singleShot(0, remove_host_dock)
        elif not held:
            # Refused: the dock stays. A close held back while work finishes
            # is closed again later, and the dock is removed then.
            self._remove_host_dock_after_close = None

    def held_close_cancelled(self) -> None:
        """Forget a close-button removal once the close it waited on is cancelled.

        A close held back for running work keeps the request to remove the
        host dock until the guard closes the dock again. When the person
        cancels that wait instead, the dock stays, and a later close that did
        not come from the close button must not take the dock away.
        """

        self._remove_host_dock_after_close = None

    def release_from_viewer(self) -> None:
        """Let go of the viewer's events, overlays and canvas filter, once."""

        if self._released_from_viewer:
            return
        self._released_from_viewer = True
        # Drop selection-overlay subscriptions so dangling napari signal
        # handlers do not survive widget teardown.
        self._overlays.nucleus_object_editor.clear()
        self._overlays.nucleus_object_overlay.clear()
        self._overlays.cilium_overlap_overlay.clear()
        self._overlays.selection_overlay.clear()
        self.remove_global_pan_filter()
        self.detach_from_viewer()
        self._viewer_events.uninstall_debug_instrumentation()

    def _close_or_refuse(self, event) -> bool:
        """Close, or refuse with ``event.ignore()``; True when held back to close later."""

        # Timers are stopped explicitly throughout this method because
        # ``processEvents`` does not drain ``DeferredDelete``: after
        # ``close()`` and ``deleteLater()`` a still-queued QTimer can fire on
        # a torn-down widget. The selection animation stops even when the
        # close is refused below; the next selection event restarts it.
        self._overlays.selection_overlay.stop_animation()
        if self._workers.folder_run_is_running():
            # Closing stops a folder run, so the user is asked first. A run
            # whose worker has finished and whose thread is only still
            # winding down has nothing left to stop and is not asked about.
            # Until the answer nothing is stopped, saved or torn down, and
            # cancelling leaves the run running and the dock open. Choosing
            # to stop closes the dock again, and that close passes here.
            shutdown_guard = self._dock.application_shutdown_guard()
            if shutdown_guard is not None and shutdown_guard.hold_dock_close_for_folder_run():
                event.ignore()
                return True
        if not self._workers.flush_cohort_persistence():
            # The cohort package is the folder workflow's durable truth. Land
            # it before the separate recovery-checkpoint prompt can discard or
            # restore live layers while resolving the close request.
            event.ignore()
            return False
        if not self._workers.prepare_sample_change("close the widget"):
            self._workers.close_refused()
            event.ignore()
            return False
        train_tab = self._workers.get_train_tab()
        if train_tab is not None and train_tab.is_running():
            job_id = train_tab.active_job_id() or "a model"
            self._workers.set_status_source(
                "lifecycle_guard",
                f"Training still running: {job_id}",
            )
            self._workers.close_refused()
            event.ignore()
            return False
        measurement_thread = self._workers.active_measurement_thread()
        # The annotation export writes files off the UI thread; teardown
        # must not proceed while the archive is mid-write.
        export_thread = self._workers.active_export_thread()
        folder_run_thread, folder_run_running = self._live_folder_run()
        inference_like_running = (
            self._workers.run_section.is_cilium_running()
            or self._workers.run_section.is_nucleus_running()
            or self._workers.basal_body_section.is_basal_body_running()
            or self._workers.smart_add_coordinator.active_smart_add_thread() is not None
            or folder_run_running
        )
        if (
            inference_like_running
            or measurement_thread is not None
            or export_thread is not None
        ):
            # Closing the dock is a strong signal that the user wants to
            # quit, and refusing the close would leave the window stuck until
            # the run finished on its own. Cancel what can be cancelled, wait
            # briefly for the worker threads to exit, then proceed with
            # teardown whether or not they did. The live
            # measurement runs a single blocking call in the core with no
            # cancellation checkpoint, so it cannot be cancelled cooperatively;
            # the wait-and-orphan path below is what keeps its thread from
            # being destroyed mid-run.
            self._workers.set_status_source(
                "lifecycle_guard",
                "Stopping the work on every image before closing."
                if folder_run_running
                else STOPPING_BEFORE_CLOSING
                if inference_like_running
                else "Finishing measurement before closing."
                if measurement_thread is not None
                else "Finishing the export before closing.",
            )
            self._workers.run_section.cancel_all_runs()
            self._workers.basal_body_section.cancel_basal_body_run()
            self._workers.smart_add_coordinator.cancel_smart_add_run()
            if folder_run_running:
                self._workers.cancel_folder_run()
            # Processing events can deliver finished signals and clear the
            # sections' references. Keep every thread we need to wait on,
            # including in-process measurement and basal-body workers.
            threads = tuple(
                t
                for t in (
                    *self._workers.run_section.active_run_threads(),
                    self._workers.basal_body_section.active_basal_body_thread(),
                    self._workers.smart_add_coordinator.active_smart_add_thread(),
                    measurement_thread,
                    export_thread,
                    folder_run_thread if folder_run_running else None,
                )
                if t is not None
            )
            # Drain pending paint events so the cancellation banner is
            # visible during the wait below; otherwise the ``setText``
            # repaint sits in the queue while the GUI thread blocks in
            # ``thread.wait()`` and the user never sees what they are
            # waiting on.
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            self.wait_for_inference_workers(threads)
        shutdown_guard = self._dock.application_shutdown_guard()
        if shutdown_guard is not None and shutdown_guard.intercept_dock_close(event):
            # The guard waits for the writes and then closes the dock again,
            # or cancels the close; it reports which.
            return True
        self._workers.close_went_ahead()
        # ImageList is a child widget, and Qt does not promise that its
        # closeEvent runs when the dock's parent tree is destroyed. Stop queued
        # work and prevent a running thumbnail job from delivering into the
        # child before any widget teardown begins.
        self._workers.shutdown_thumbnails()
        # Release the warm inference workers' VRAM now rather than letting
        # them idle out on the thirty-minute reaper after the dock is gone.
        # Idle workers only: a worker still serving a request is owned by
        # the cancel-and-wait path above, and the import is deferred so a
        # dock that never ran inference does not load the worker machinery
        # at close time.
        from ciliascope.runtime.persistent.worker import (
            evict_idle_default_workers,
        )

        evict_idle_default_workers()
        # Don't persist the close-time width: napari resizes the dock
        # to its layout-restore default during teardown before this
        # event fires, and reading ``self.width()`` here captures that
        # post-teardown value, overwriting the user's real preference.
        # Stop the debounce timer too so a teardown-driven resize does
        # not fire it with the same wrong value.
        self._dock.persist_width_timer.stop()
        # Widget-owned debounce timers close over the widget; the autosave
        # timer would otherwise save a snapshot from a torn-down coordinator.
        self._dock.stop_widget_owned_timers()
        self._overlays.sample_loader_section.persist_annotator_preference()
        self.release_from_viewer()
        QWidget.closeEvent(self._dock.widget, event)
        return False

    def _live_folder_run(self) -> tuple[Any, bool]:
        """The folder run's worker thread, and whether a folder run is still at work.

        The worker can emit ``finished`` a moment before its QThread exits,
        so the retained thread is looked at independently of the
        controller's busy flag: a close in that interval still joins the
        live QThread.
        """

        folder_run_thread = self._workers.active_folder_run_thread()
        try:
            is_running = (
                None
                if folder_run_thread is None
                else getattr(folder_run_thread, "isRunning", None)
            )
            folder_thread_running = bool(is_running()) if callable(is_running) else False
        except RuntimeError:
            folder_run_thread = None
            folder_thread_running = False
        return folder_run_thread, bool(
            self._workers.folder_run_is_running() or folder_thread_running
        )

    def wait_for_inference_workers(self, threads: tuple) -> None:
        """Block the GUI thread until cancelled run workers exit or grace expires.

        Cancelled workers run in parallel: setting both cancel events
        first means each worker is racing toward its own ``finished``
        emission while we wait. The waits are then issued serially
        across the budget, so by the time the second wait is reached,
        wall-clock time has already passed during the first wait, and
        the second worker's run loop has been exiting in parallel
        through that same window, so the serial schedule composes
        correctly even though no per-thread minimum slice is reserved.
        A worker that consumes the whole budget without exiting leaves
        zero remaining for the next thread; that is the correct
        accounting (only one wall clock exists) and it is the failure
        mode the orphan-on-timeout path below handles.

        ``QThread.quit`` is invoked directly from the GUI thread before
        the wait so the quit event lands in the worker thread's own
        event queue. This remains defensive even though the normal
        worker-finished connection uses a direct quit: close handling
        may be racing a worker that has not reached its ``finished``
        emission yet.
        """

        waitable_threads = tuple(
            thread
            for thread in threads
            if all(
                callable(getattr(thread, method_name, None))
                for method_name in ("quit", "wait", "isRunning")
            )
        )
        if not waitable_threads:
            return
        for thread in waitable_threads:
            thread.quit()
        deadline_seconds = max(
            0.0,
            float(self.inference_close_grace_seconds),
        )
        started_at = time.monotonic()
        for thread in waitable_threads:
            elapsed = time.monotonic() - started_at
            remaining_seconds = max(0.0, deadline_seconds - elapsed)
            thread.wait(int(remaining_seconds * 1000))
        for thread in waitable_threads:
            if not thread.isRunning():
                continue
            # A thread still running at timeout must outlive its Qt parent.
            # Connect before detaching, then recheck after adding it to the
            # set in case it finished before the connection or insertion.
            # Releasing the same thread twice is harmless.
            thread.finished.connect(lambda captured=thread: _release_orphaned_thread(captured))
            thread.setParent(None)
            _ORPHANED_INFERENCE_THREADS.add(thread)
            if not thread.isRunning():
                _release_orphaned_thread(thread)

    def handle_resize(self, event) -> None:
        QWidget.resizeEvent(self._dock.widget, event)
        if not self.dock_width_persistence_ready or not self._dock.widget.isVisible():
            return
        width = self.current_dock_width_px()
        if width is None or width == self._last_observed_dock_width_px:
            return
        self._last_observed_dock_width_px = width
        # Each resize restarts the single-shot timer so the file is
        # written once after the user stops dragging, not on every
        # intermediate pixel.
        self._dock.persist_width_timer.start()

    def handle_show(self, event) -> None:
        QWidget.showEvent(self._dock.widget, event)
        QTimer.singleShot(0, self.reset_width_persistence_baseline)

    def persist_dock_width(self) -> None:
        # Skip if the widget is being torn down: Qt resizes the dock
        # to the minimum (or to its sizeHint) during napari shutdown,
        # and the timer can fire one tick after the widget is hidden
        # before ``closeEvent`` stops it. Without this guard, a clean
        # close overwrites the user's real width with the teardown
        # minimum.
        if not self._dock.widget.isVisible():
            return
        width = self.current_dock_width_px()
        if width is None:
            return
        if width <= CILIASCOPE_DOCK_MIN_WIDTH_PX:
            return
        prefs = self._preferences.load_user_preferences()
        if prefs.annotator_panel_width_px == width:
            self._last_observed_dock_width_px = width
            return
        try:
            self._preferences.update_and_save_preferences(annotator_panel_width_px=int(width))
            self._last_observed_dock_width_px = width
        except OSError:
            # Closing must always succeed; preference persistence is
            # best-effort and a write failure (read-only home, missing
            # parent dir on a sandboxed launch) should not block the
            # close.
            pass

    def current_dock_width_px(self) -> int | None:
        dock = self.dock_widget()
        width = dock.width() if dock is not None else self._dock.widget.width()
        if width <= 0:
            return None
        return int(width)

    def reset_width_persistence_baseline(self) -> None:
        self._dock.persist_width_timer.stop()
        self._last_observed_dock_width_px = self.current_dock_width_px()
        self.dock_width_persistence_ready = True

    def after_event(self, event) -> None:
        # ``CiliaScopeWidget.event`` calls ``super().event`` before delegating
        # here. Re-entering through ``QWidget.event(self._dock.widget, event)``
        # would route back through the Python override under PySide6/Shiboken,
        # producing unbounded recursive dispatch once accumulated zombie
        # widget trees broadcast style-change events across the process.
        if event.type() == QEvent.ParentChange:
            dock = self.dock_widget()
            if dock is not None:
                self._host_dock = dock
                self.route_dock_close_button(dock)
            elif self._host_dock is not None and self._dock.widget.parentWidget() is None:
                # Taken out of its dock without a close (napari's
                # ``remove_dock_widget`` or any other removal): nothing will
                # close this widget now, so it lets go of the viewer here.
                self._host_dock = None
                self.release_from_viewer()
            shutdown_guard = self._dock.application_shutdown_guard()
            if shutdown_guard is not None:
                shutdown_guard.attach(self._dock.widget)
            QTimer.singleShot(0, self.deferred_apply_startup_dock_width)
            QTimer.singleShot(0, self.deferred_apply_dock_features)

    def deferred_apply_startup_dock_width(self) -> None:
        try:
            self.apply_startup_dock_width()
        except RuntimeError:
            return

    def deferred_apply_dock_features(self) -> None:
        try:
            self.apply_dock_features()
        except RuntimeError:
            return

    def apply_dock_features(self) -> None:
        """Re-enable native QDockWidget chrome on the host dock.

        Drag-out title bar, close button, and floating window come from Qt's
        own dock features, so no in-panel float or reset button is needed. The
        flags are OR-ed into the dock's existing feature set rather than
        assigned, so anything napari has set (vertical title bar, custom close
        behaviour) survives.
        """
        dock = self.dock_widget()
        if dock is None:
            return
        dock.setFeatures(
            dock.features()
            | QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )

    def apply_startup_dock_width(self) -> None:
        dock = self.dock_widget()
        if dock is None:
            return
        width = self.startup_dock_width_px()
        self._dock.widget.setMinimumWidth(CILIASCOPE_DOCK_MIN_WIDTH_PX)
        dock.setMinimumWidth(CILIASCOPE_DOCK_MIN_WIDTH_PX)
        # ``QDockWidget.resize`` is a no-op while the dock is attached
        # to a ``QMainWindow``: the main window's dock layout owns the
        # geometry of every docked widget. The supported API is
        # ``QMainWindow.resizeDocks([dock], [width], Qt.Horizontal)``.
        # Fall back to ``dock.resize`` only when the dock is floating
        # (no main-window ancestor), since ``resizeDocks`` is a no-op
        # in that case.
        main_window = self.main_window_for(dock)
        if main_window is not None:
            main_window.resizeDocks([dock], [int(width)], Qt.Horizontal)
        else:
            dock.resize(width, max(dock.height(), self._dock.widget.height()))
        QTimer.singleShot(0, self.reset_width_persistence_baseline)

    @staticmethod
    def main_window_for(dock: QDockWidget) -> QMainWindow | None:
        return main_window_for(dock)

    def startup_dock_width_px(self) -> int:
        saved_width = self._preferences.load_user_preferences().annotator_panel_width_px
        if saved_width is not None and saved_width >= CILIASCOPE_DOCK_MIN_WIDTH_PX:
            return min(int(saved_width), _ANNOTATOR_DOCK_MAX_START_WIDTH_PX)
        computed = max(
            self._dock.widget.sizeHint().width(),
            _ANNOTATOR_DOCK_DEFAULT_WIDTH_PX,
        )
        return min(int(computed), _ANNOTATOR_DOCK_MAX_START_WIDTH_PX)

    def dock_widget(self) -> QDockWidget | None:
        return dock_widget_for(self._dock.widget)
