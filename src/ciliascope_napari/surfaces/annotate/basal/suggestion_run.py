"""Off-thread basal-body suggestion run lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from qtpy.QtCore import QObject, Qt, QThread
from qtpy.QtWidgets import QPushButton

from ciliascope.contracts.basal_body_recipes import BasalBodyRecipe
from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope.inference.postprocess.basal_body_suggestion import (
    BasalBodySuggestionApplication,
    apply_basal_body_suggestions,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.annotate.basal.suggestion_worker import BasalBodyWorker


@dataclass
class SuggestionSummary:
    considered: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    protected: int = 0
    no_pericentrin_signal: int = 0
    no_local_pericentrin_signal: int = 0
    outside_distance_cap: int = 0
    flat_local_pericentrin_signal: int = 0
    no_thresholded_pericentrin: int = 0
    no_nearby_pericentrin_component: int = 0
    pericentrin_component_too_small: int = 0
    pericentrin_component_too_large: int = 0
    no_candidate: int = 0


def merge_application_summary(
    summary: object,
    application: BasalBodySuggestionApplication,
) -> None:
    for field in (
        "added",
        "updated",
        "removed",
        "no_pericentrin_signal",
        "no_local_pericentrin_signal",
        "outside_distance_cap",
        "flat_local_pericentrin_signal",
        "no_thresholded_pericentrin",
        "no_nearby_pericentrin_component",
        "pericentrin_component_too_small",
        "pericentrin_component_too_large",
        "no_candidate",
    ):
        setattr(
            summary,
            field,
            int(getattr(summary, field, 0)) + getattr(application, field),
        )


def format_suggestion_status(summary: SuggestionSummary) -> str:
    parts: list[str] = []
    suggested = summary.added + summary.updated
    if suggested:
        parts.append(f"{suggested} suggested")
    if summary.protected:
        parts.append(f"{summary.protected} confirmed")
    if summary.removed:
        parts.append(f"{summary.removed} removed")
    if not parts:
        return "No basal-body suggestions."
    return "Basal bodies: " + ", ".join(parts) + "."


def processed_suggestion_count(summary: SuggestionSummary) -> int:
    return (
        summary.added
        + summary.updated
        + summary.removed
        + summary.no_pericentrin_signal
        + summary.no_local_pericentrin_signal
        + summary.outside_distance_cap
        + summary.flat_local_pericentrin_signal
        + summary.no_thresholded_pericentrin
        + summary.no_nearby_pericentrin_component
        + summary.pericentrin_component_too_small
        + summary.pericentrin_component_too_large
        + summary.no_candidate
    )


def format_cancelled_suggestion_status(
    summary: SuggestionSummary,
) -> str:
    runnable = max(0, summary.considered - summary.protected)
    processed = processed_suggestion_count(summary)
    cilium_word = "cilium" if runnable == 1 else "cilia"
    return (
        "Basal-body suggestion cancelled: "
        f"{processed}/{runnable} {cilium_word} processed, "
        f"{summary.protected} protected, partial suggestions kept for review."
    )


class SignalLike(Protocol):
    def emit(self) -> None: ...


@dataclass(frozen=True)
class BasalSuggestionRunPorts:
    parent: QObject
    set_status_text: Callable[[str], None]
    suggest_button: QPushButton
    state: AnnotationState
    recipe_id: str
    clock: Callable[[], str]
    suggestion_blocker: Callable[[], str | None]
    basal_body_image_layer: Callable[[], object | None]
    basal_body_recipe: Callable[[], BasalBodyRecipe | None]
    max_distance_um: Callable[[], float]
    dilation_radius_px: Callable[[], int]
    refresh_controls: Callable[[], None]
    refresh_status: Callable[[], None]
    refresh_points_layer: Callable[[], None]
    record_run_annotation_change: Callable[[int, BasalBodyAnnotation | None], None]
    clear_run_snapshot: Callable[[], None]
    mark_pass_complete: Callable[[], None]
    annotation_changed: SignalLike


class BasalSuggestionRunController(QObject):
    """Manage one basal-body suggestion worker at a time.

    Subclasses :class:`QObject` so the worker-thread signals below connect
    to this controller's slots across the thread boundary: the controller
    is constructed on the GUI thread, so a queued connection delivers each
    slot back onto the GUI thread. A plain Python receiver has no thread
    affinity, which forces a direct connection that runs the slots (and
    the widget refreshes they trigger) on the worker thread, corrupting
    Qt's widget state.
    """

    def __init__(self, ports: BasalSuggestionRunPorts) -> None:
        super().__init__()
        self._ports = ports
        self._run_thread: QThread | None = None
        self._run_worker: object | None = None
        self._run_summary: SuggestionSummary | None = None
        self._run_inference_hash: str | None = None
        self._run_now: str | None = None
        self._run_mask_layer: object | None = None
        self._run_max_distance_um: float | None = None
        self._run_dilation_radius_px: int | None = None
        self._run_cancel_requested = False
        self._run_abandon_results = False
        self._run_failed = False
        self._run_sample_id: str | None = None
        self._run_source_paths: tuple[Path, ...] | None = None

    def suggest_basal_bodies(self) -> None:
        """Dispatch the centrosome-channel suggestion off the GUI thread."""
        ports = self._ports
        if self._run_thread is not None:
            return
        issue = ports.suggestion_blocker()
        if issue is not None:
            ports.set_status_text(issue)
            ports.refresh_controls()
            return
        centrosome_layer = ports.basal_body_image_layer()
        assert centrosome_layer is not None  # gated above
        recipe = ports.basal_body_recipe()
        assert recipe is not None  # gated above
        cilium_mask_layer = ports.state.layers.mask_layer
        assert cilium_mask_layer is not None  # gated above
        pixel_size = ports.state.pixel_size.value
        assert pixel_size is not None and pixel_size > 0.0  # gated above
        max_distance_um = float(ports.max_distance_um())
        dilation_radius_px = int(ports.dilation_radius_px())
        assert max_distance_um > 0.0 and dilation_radius_px > 0  # gated above

        cilium_mask = cilium_mask_layer.data
        centrosome_image = centrosome_layer.data
        protected_cilium_ids = {
            int(cilium_id)
            for cilium_id, existing in ports.state.basal_body.annotations.items()
            if existing.status != "predicted"
        }
        now = ports.clock()

        self._run_summary = None
        self._run_inference_hash = None
        self._run_now = now
        self._run_mask_layer = cilium_mask_layer
        self._run_max_distance_um = max_distance_um
        self._run_dilation_radius_px = dilation_radius_px
        self._run_cancel_requested = False
        self._run_abandon_results = False
        self._run_failed = False
        # The teardown that clears this run fires on a later event-loop turn,
        # as do the worker's result slots. Record which sample the run belongs
        # to so that neither a late slot nor the teardown writes onto (or
        # repaints) a sample the annotator has since switched to. The source
        # paths are recorded alongside the sample id because the id is
        # optional: a raw image with no derivable identifier carries
        # ``sample_id is None``, and two such images would be indistinguishable
        # by id alone, so the per-channel source paths disambiguate them.
        self._run_sample_id = ports.state.identity.sample_id
        self._run_source_paths = ports.state.identity.source_paths

        thread = QThread(ports.parent)
        worker = BasalBodyWorker(
            protected_cilium_ids=protected_cilium_ids,
            centrosome_channel=centrosome_image,
            cilium_mask=cilium_mask,
            max_distance_um=max_distance_um,
            dilation_radius_px=dilation_radius_px,
            pixel_size_um=float(pixel_size),
            recipe=recipe,
            recipe_id=ports.recipe_id,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # The worker emits these from its own thread; deliver every slot
        # that touches widgets back onto the GUI thread via an explicit
        # queued connection so no widget is mutated off the GUI thread.
        worker.prepared.connect(self.on_prepared, Qt.QueuedConnection)
        worker.cilium_completed.connect(self.on_cilium_completed, Qt.QueuedConnection)
        worker.progressed.connect(self.on_progressed, Qt.QueuedConnection)
        worker.failed.connect(self.on_failed, Qt.QueuedConnection)
        worker.finished.connect(self.on_finished, Qt.QueuedConnection)
        worker.finished.connect(thread.quit)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self.clear_run_worker, Qt.QueuedConnection)

        self._run_thread = thread
        self._run_worker = worker
        ports.suggest_button.setEnabled(False)
        ports.set_status_text("Preparing basal-body suggestions…")
        thread.start()

    def _run_outlived_its_sample(self) -> bool:
        """True once the active sample is no longer the run's sample.

        The worker's result slots arrive on later event-loop turns, so a
        sample switch can land between two of them. ``state.basal_body``
        then belongs to the new sample; any slot that fired late must be
        inert so a run cannot write its predictions (or repaint its
        status) onto the sample the annotator switched to. The run's
        identity is recorded at run start for exactly this check; consulting
        it at the slot makes the guarantee independent of whether the caller
        also passed ``discard_results``.

        Both the sample id and the source paths are compared. The sample id
        alone is insufficient: it is optionally ``None`` for a raw image with
        no derivable identifier, so an id-only check keyed on
        ``id is not None`` would silently never fire for such a run, and two
        no-id images would compare equal. The source paths, recorded at run
        start, distinguish them.

        The question is only meaningful while a run is active. ``_run_now`` is
        set at run start and cleared at teardown, so it stands in for "a run
        is active": with no active run there is nothing to outlive, which also
        keeps the recorded identity (``None`` until a run starts) from reading
        as a spurious mismatch against a loaded sample.
        """

        if self._run_now is None:
            return False
        identity = self._ports.state.identity
        return (
            self._run_sample_id != identity.sample_id
            or self._run_source_paths != identity.source_paths
        )

    def on_prepared(
        self,
        considered: int,
        runnable_total: int,
        protected: int,
        inference_hash: str,
    ) -> None:
        if (
            self._run_abandon_results
            or self._run_cancel_requested
            or self._run_outlived_its_sample()
        ):
            return
        self._run_summary = SuggestionSummary(
            considered=int(considered),
            protected=int(protected),
        )
        self._run_inference_hash = inference_hash
        if considered == 0:
            self._ports.set_status_text(
                "No cilia yet; find or draw cilia first."
            )
            return
        if runnable_total == 0:
            self._ports.set_status_text("Basal-body suggestions prepared.")
            return
        self._ports.set_status_text(
            f"Suggesting basal bodies: 0/{runnable_total}…"
        )

    def on_progressed(self, completed: int, total: int) -> None:
        if self._run_abandon_results or self._run_outlived_its_sample():
            return
        self._ports.set_status_text(
            f"Suggesting basal bodies: {completed}/{total}…"
        )

    def on_cilium_completed(self, result: object) -> None:
        """Apply one worker result to ``state.basal_body``."""
        ports = self._ports
        summary = self._run_summary
        inference_hash = self._run_inference_hash
        now = self._run_now
        if (
            self._run_cancel_requested
            or self._run_abandon_results
            or self._run_outlived_its_sample()
            or summary is None
            or inference_hash is None
            or now is None
        ):
            return
        application = apply_basal_body_suggestions(
            basal_body_annotations=ports.state.basal_body.annotations,
            results=(result,),
            recipe_id=ports.recipe_id,
        )
        merge_application_summary(summary, application)
        if not application.changes:
            return
        ports.state.basal_body.replace_annotations(application.basal_body_annotations)
        for change in application.changes:
            ports.record_run_annotation_change(change.cilium_id, change.previous)

    def on_finished(self) -> None:
        ports = self._ports
        if self._run_abandon_results or self._run_outlived_its_sample():
            return
        summary = self._run_summary
        max_distance_um = self._run_max_distance_um
        dilation_radius_px = self._run_dilation_radius_px
        if self._run_failed:
            return
        if summary is None or max_distance_um is None or dilation_radius_px is None:
            if self._run_cancel_requested:
                ports.set_status_text(
                    "Basal-body suggestion cancelled before any cilia were processed."
                )
            return
        ports.refresh_points_layer()
        # Mark the pass complete before refreshing controls so the bulk
        # "Mark remaining not visible" gate sees the updated flag in this
        # same refresh rather than waiting for a later one.
        if self._run_cancel_requested:
            ports.set_status_text(format_cancelled_suggestion_status(summary))
        elif summary.considered == 0:
            ports.set_status_text(
                "No cilia yet; find or draw cilia first."
            )
            ports.mark_pass_complete()
        else:
            ports.set_status_text(format_suggestion_status(summary))
            ports.mark_pass_complete()
        ports.refresh_controls()
        ports.annotation_changed.emit()

    def on_failed(self, message: str) -> None:
        if self._run_abandon_results or self._run_outlived_its_sample():
            return
        self._run_failed = True
        self._ports.set_status_text(f"Basal-body suggestion failed: {message}")

    def clear_run_worker(self) -> None:
        should_refresh_status = self._run_abandon_results
        # Evaluate the sample guard before the run identity is cleared below.
        sample_changed = self._run_outlived_its_sample()
        self._run_thread = None
        self._run_worker = None
        self._run_inference_hash = None
        self._run_now = None
        self._run_summary = None
        self._run_mask_layer = None
        self._run_max_distance_um = None
        self._run_dilation_radius_px = None
        self._run_cancel_requested = False
        self._run_abandon_results = False
        self._run_sample_id = None
        self._run_source_paths = None
        self._ports.clear_run_snapshot()
        self._run_failed = False
        if sample_changed:
            # The run outlived its sample; the new sample's controls were already
            # refreshed by the load path, so this teardown must not repaint them.
            return
        if should_refresh_status:
            self._ports.refresh_status()
        else:
            self._ports.refresh_controls()

    def cancel_run(self, *, discard_results: bool = False) -> None:
        worker = self._run_worker
        if worker is not None:
            self._run_cancel_requested = True
            self._run_abandon_results = self._run_abandon_results or discard_results
            if discard_results:
                self._ports.set_status_text(
                    "Finishing cancelled basal-body suggestion before continuing."
                )
            else:
                self._ports.set_status_text("Cancelling basal-body suggestions…")
            worker.cancel()

    def is_running(self) -> bool:
        return self._run_thread is not None

    def active_thread(self) -> QThread | None:
        return self._run_thread

    def set_active_thread(self, value: QThread | None) -> None:
        self._run_thread = value

    @property
    def active_worker(self) -> object | None:
        return self._run_worker

    @active_worker.setter
    def active_worker(self, value: object | None) -> None:
        self._run_worker = value

    @property
    def summary(self) -> SuggestionSummary | object | None:
        return self._run_summary

    @summary.setter
    def summary(self, value: SuggestionSummary | object | None) -> None:
        self._run_summary = value

    @property
    def inference_hash(self) -> str | None:
        return self._run_inference_hash

    @inference_hash.setter
    def inference_hash(self, value: str | None) -> None:
        self._run_inference_hash = value

    @property
    def run_now(self) -> str | None:
        return self._run_now

    @run_now.setter
    def run_now(self, value: str | None) -> None:
        self._run_now = value

    @property
    def mask_layer(self) -> object | None:
        return self._run_mask_layer

    @mask_layer.setter
    def mask_layer(self, value: object | None) -> None:
        self._run_mask_layer = value

    @property
    def max_distance_um(self) -> float | None:
        return self._run_max_distance_um

    @max_distance_um.setter
    def max_distance_um(self, value: float | None) -> None:
        self._run_max_distance_um = value

    @property
    def dilation_radius_px(self) -> int | None:
        return self._run_dilation_radius_px

    @dilation_radius_px.setter
    def dilation_radius_px(self, value: int | None) -> None:
        self._run_dilation_radius_px = value

    @property
    def cancel_requested(self) -> bool:
        return self._run_cancel_requested

    @cancel_requested.setter
    def cancel_requested(self, value: bool) -> None:
        self._run_cancel_requested = bool(value)

    @property
    def abandon_results(self) -> bool:
        return self._run_abandon_results

    @abandon_results.setter
    def abandon_results(self, value: bool) -> None:
        self._run_abandon_results = bool(value)

    @property
    def failed(self) -> bool:
        return self._run_failed

    @failed.setter
    def failed(self, value: bool) -> None:
        self._run_failed = bool(value)


__all__ = [
    "BasalSuggestionRunPorts",
    "BasalSuggestionRunController",
    "SuggestionSummary",
    "format_cancelled_suggestion_status",
    "format_suggestion_status",
    "merge_application_summary",
    "processed_suggestion_count",
]
