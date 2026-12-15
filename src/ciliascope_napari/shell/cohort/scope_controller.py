"""Drive scoped cohort predict/measure without blocking navigation.

"Predict this field" is the live single-field path and stays where it is. This
controller owns the *background* scopes -- predict or measure the remaining or
all fields -- by running the headless :func:`predict_batch` / :func:`measure_folder`
over the cohort's one output directory on a worker thread. Remaining fills
missing types and refreshes stale model output; all requests another prediction while
retaining the guard against overwriting hand corrections.

Progress and completion are reported through the shared status footer so the
run is visible while the user keeps navigating. A background scope refuses to
start while a live inference is running, keeping the "a live run blocks its own
field, a background run does not block navigation" separation intact.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import yaml
from qtpy.QtCore import QObject, QThread, Signal, Slot

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.errors import CiliaScopeError
from ciliascope.cohort.measured_cohort_ledger import (
    invalidate_measurement_runs_for_experiment,
)
from ciliascope.batch.measure import fields_ready_to_measure
from ciliascope.batch.model_pairing import ModelPairing
from ciliascope.batch.predict import PairingLookups, predict_batch
from ciliascope.state.registries.filter_params import (
    NucleusFilterParams,
    NucleusInferenceParams,
)
from ciliascope.batch.records import run_record_is_straight_through
from ciliascope.batch.field_plan import packed_channel_binding_issue
from ciliascope.io.field_settings import FieldSettings
from ciliascope.cohort import scope as cohort_scope
from ciliascope.cohort.folder_measurement import FolderMeasurement, measure_folder
from ciliascope.io.source.folder_survey import discover_tiff_folders
from ciliascope.measurement.output_files import measurement_output_directory_issue
from ciliascope_napari.shared.debug.workflow_log import (
    log_folder_measure_end,
    log_folder_measure_field_failed,
    log_folder_predict_end,
)
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure, user_facing_failure
from ciliascope_napari.shell.image_list import row_labels
from ciliascope_napari.shell.cohort.batch_scope_worker import (
    CohortBatchScopeWorker,
)

PROGRESS_SOURCE = "inference_progress"
COMPLETION_SOURCE = "training_event"
# A failed folder run renders at the warning tier with the footer's click
# affordance, like a failed live run, not as a neutral completion line.
FAILURE_SOURCE = "runtime_error"
# Said while the folder's image files are still being read after it opened:
# which images a folder run would leave out is not known until they are.
_PIXEL_SIZES_BEING_READ = (
    "Wait until the pixel size of every image in the run has been read."
)


class CohortScopeController(QObject):
    """Owns the background predict/measure scope worker for the loaded cohort."""

    # Emitted True when a background scope starts and False when it finishes, so
    # the composed dock re-runs the availability gates behind Find in all
    # images and Measure all: both are unavailable while a scope runs, and
    # their tooltips say why.
    busy_changed = Signal(bool)
    # A run over the folder: (verb, sample ids in run order) when it starts,
    # one FieldProgress per driver report while it runs, and a bare signal
    # when the worker is done. The run status panel draws its rows from these.
    run_started = Signal(str, object, object)
    run_event = Signal(object)
    run_finished = Signal()
    # The run stopped on an error, with the cause; emitted before run_finished.
    run_failed = Signal(str)
    # The directory a folder measure just wrote its tables into.
    folder_measured = Signal(object)
    # The driver's exact terminal classification for a folder measurement.
    folder_measurement_terminal = Signal(str)
    # Emitted after a changed prediction removes this cohort's stale runs from
    # the workspace ledger, so Compare refreshes without a reopen.
    measurements_invalidated = Signal()
    prediction_scope_changed = Signal()
    """The selected prediction settings changed which image rows need finding."""

    def __init__(
        self,
        *,
        owner: QObject | None = None,
        session_provider: Callable[[], object | None],
        pairing_provider: Callable[[], object],
        pairing_key_provider: Callable[[], object] | None = None,
        pairing_readiness_provider: Callable[[], object] | None = None,
        annotator_provider: Callable[[], str],
        plugin_version: str | None,
        status: object,
        is_inference_running: Callable[[], bool],
        run_async: Callable[[CohortBatchScopeWorker], None] | None = None,
        allow_multiple_cilia_per_nucleus: Callable[[], bool] = lambda: False,
        packed_channel_bindings_provider: (
            Callable[[], Mapping[int, str]] | None
        ) = None,
        packed_cilium_model_plane_provider: Callable[[], int | None] | None = None,
        image_channel_decisions_provider: (
            Callable[[], Mapping[str, FieldSettings]] | None
        ) = None,
        cilium_runner_kwargs_provider: (
            Callable[[], Mapping[str, object]] | None
        ) = None,
        cilium_length_bounds_provider: (
            Callable[[], CiliumLengthBounds] | None
        ) = None,
        nucleus_settings_provider: (
            Callable[[], tuple[NucleusFilterParams, NucleusInferenceParams]] | None
        ) = None,
        is_live_measurement_running: Callable[[], bool] = lambda: False,
        prepare_measurement_dispatch: Callable[[], bool] = lambda: True,
        pixel_size_decisions_provider: (
            Callable[[], Mapping[str, float]] | None
        ) = None,
        no_session_reason: Callable[[], str | None] = lambda: None,
        open_image_pixel_size_requirement: Callable[[], str | None] = lambda: None,
        open_image_channel_requirement: Callable[[], str | None] = lambda: None,
    ) -> None:
        super().__init__(owner)
        self._owner = owner
        # The step that would let the open image's masks be stored
        # ("Set the pixel size") while they
        # exist on the canvas and cannot be written for want of a pixel
        # size; None otherwise.
        self._open_image_pixel_size_requirement = open_image_pixel_size_requirement
        self._open_image_channel_requirement = open_image_channel_requirement
        self._session_provider = session_provider
        # Why a folder that is open has no session, when there is a cause the
        # person can act on (its record in the workspace is one CiliaML
        # wrote); None when no folder is open at all.
        self._no_session_reason = no_session_reason
        self._pairing_provider = pairing_provider
        self._pairing_key_provider = pairing_key_provider
        self._preview_pairing_key = None
        self._preview_pairing = None
        self._reported_prediction_scope = None
        self._prediction_scope_error = None
        self._pairing_readiness_provider = (
            pairing_readiness_provider or pairing_provider
        )
        self._annotator_provider = annotator_provider
        # The object type the link tool resolves under; the batch must
        # apply the same rule or a batch-linked field and a hand-linked
        # field in one cohort would disagree on their parentage.
        self._allow_multiple_cilia_per_nucleus = allow_multiple_cilia_per_nucleus
        self._packed_channel_bindings_provider = (
            packed_channel_bindings_provider or (lambda: {})
        )
        # The source plane those bindings name as the one the cilium model
        # reads, ``None`` when none is named.
        self._packed_cilium_model_plane_provider = (
            packed_cilium_model_plane_provider or (lambda: None)
        )
        self._image_channel_decisions_provider = image_channel_decisions_provider or (lambda: {})
        self._cilium_runner_kwargs_provider = (
            cilium_runner_kwargs_provider or (lambda: {})
        )
        # The cilium length span Find objects shows; a folder run holds its
        # cilia to it as a run on the open image does.
        self._cilium_length_bounds_provider = (
            cilium_length_bounds_provider or CiliumLengthBounds
        )
        # The nucleus settings Find objects shows: the size filter the
        # predicted nuclei pass before cilia are linked to them, and the
        # diameter the nucleus model is given. A folder run applies them as
        # a run on the open image does.
        self._nucleus_settings_provider = nucleus_settings_provider or (
            lambda: (NucleusFilterParams(), NucleusInferenceParams())
        )
        # The pixel-size decisions made in Load images, by image (a value
        # entered by hand and kept, a source chosen in a conflict); a folder
        # prediction takes those images as decided.
        self._pixel_size_decisions_provider = (
            pixel_size_decisions_provider or (lambda: {})
        )
        self._plugin_version = plugin_version
        self._status = status
        self._is_inference_running = is_inference_running
        self._is_live_measurement_running = is_live_measurement_running
        self._prepare_measurement_dispatch = prepare_measurement_dispatch
        self._run_async = run_async or self._run_on_thread
        self._thread: QThread | None = None
        self._worker: CohortBatchScopeWorker | None = None
        # Each worker stays referenced until its thread has exited, so it is
        # never deleted while it still belongs to a running thread.
        self._thread_workers: dict[QThread, CohortBatchScopeWorker] = {}
        self.last_measure_run_dir: Path | None = None
        self._succeeded = False
        self._after_success: Callable[[], None] | None = None
        self._after_success_skipped: str | None = None
        self._success_callback: Callable[[object], str | None] | None = None
        self._failure_callback: Callable[[str], None] | None = None
        self._field_event_callback: Callable[[object], None] | None = None
        self._done_label = ""
        self._suppressed_run_sample_ids: set[str] = set()
        # A button refresh counts before checking availability. That next
        # availability check consumes the count; a new count replaces it.
        self._counted_prediction_scope: tuple[str, int] | None = None
        self._preview_lookups: PairingLookups | None = None

    # -- availability -------------------------------------------------------

    def is_busy(self) -> bool:
        return self._worker is not None

    def predict_availability(
        self, *, scope: str = "all"
    ) -> tuple[bool, str | None]:
        """Whether a background predict can start, and why not if it cannot."""

        cohort_scope.validate_scope(scope)
        session = self._session_provider()
        if session is None:
            return False, (
                self._no_session_reason()
                or "Start or load a run to find objects in every image."
            )
        if getattr(session.survey, "opened_files", False):
            return False, "Start a run on the image folder to find objects in every image."
        channel_requirement = self._open_image_channel_requirement()
        if channel_requirement is not None:
            return False, channel_requirement
        if cohort_scope.is_packed_cohort(session) and (
            getattr(session, "preflight_pending", False)
            or getattr(session, "preflight", None) is None
        ):
            issue = packed_channel_binding_issue(
                self._packed_channel_bindings_provider(),
                cilium_model_channel=self._packed_cilium_model_plane_provider(),
            )
            if issue is not None:
                return False, issue
        if (
            not getattr(session, "preflight_pending", False)
            and getattr(session, "preflight_refusal_text", None) is not None
        ):
            return False, session.preflight_refusal_text
        if self._is_inference_running():
            return False, "A prediction is already running; wait for it to finish."
        if self.is_busy():
            return False, "Wait until finding or measuring in every image is done."
        if not (self._annotator_provider() or "").strip():
            return False, "Set an annotator before finding objects in every image."
        try:
            self._pairing_readiness_provider()
        except Exception as err:
            # A refusal written for the person ("choose a cilium model and a
            # nucleus model ...") is the whole reason.
            return False, refusal_or_failure("Checking the chosen models", err)
        if scope == "remaining":
            counted = self._counted_prediction_scope
            self._counted_prediction_scope = None
            count = counted[1] if counted is not None and counted[0] == scope else self.predict_scope_count(scope)
            if self._prediction_scope_error is not None:
                return False, self._prediction_scope_error
            if count == 0:
                return False, "All images in this run already have complete predictions."
        # Last: waiting for the folder's files to be read is reported only
        # when nothing else stands in the way.
        if getattr(session, "preflight_pending", False):
            return False, _PIXEL_SIZES_BEING_READ
        return True, None

    def predict_scope_count(self, scope: str) -> int:
        """Count the fields a prediction action will present as its work."""

        cohort_scope.validate_scope(scope)
        session = self._session_provider()
        if session is None:
            return 0
        # An image the folder plan leaves out (a missing channel or pixel
        # size) is reported as skipped, not found, so it is not counted.
        excluded = session.excluded_sample_ids()
        statuses = session.store.statuses() if scope == "all" else self.prediction_statuses()
        count = sum(
            1
            for status in cohort_scope.prediction_statuses_for_scope(
                statuses, scope
            )
            if status.sample_id not in excluded
        )
        if scope == 'remaining':
            self._counted_prediction_scope = (scope, count)
        return count


    def prediction_statuses(self, *, pairing=None) -> tuple:
        """Read folder rows against the selected models, channels and object settings."""
        session = self._session_provider()
        self._prediction_scope_error = None
        if session is None:
            return ()
        if session.preflight is None or session.preflight_pending:
            return session.store.statuses()
        try:
            if pairing is None:
                key = self._pairing_key_provider() if self._pairing_key_provider is not None else None
                if key is not None and key == self._preview_pairing_key:
                    pairing = self._preview_pairing
                else:
                    pairing = self._pairing_provider()
                    self._preview_pairing_key = key
                    self._preview_pairing = pairing
            else:
                self._preview_pairing = pairing
                self._preview_pairing_key = (
                    self._pairing_key_provider() if self._pairing_key_provider is not None else None
                )
            nucleus_filter, nucleus_inference = self._nucleus_settings_provider()
            # The cilium model's own facts are read once per model pair, not
            # on every refresh of the image list.
            lookups = self._preview_lookups
            if isinstance(pairing, ModelPairing) and (lookups is None or lookups.pairing != pairing):
                lookups = self._preview_lookups = PairingLookups(pairing)
            statuses = cohort_scope.prediction_statuses_for_run(
                session, pairing, lookups=lookups,
                cilium_runner_kwargs=dict(self._cilium_runner_kwargs_provider()),
                nucleus_filter=nucleus_filter, nucleus_inference=nucleus_inference,
                cilium_length_bounds=self._cilium_length_bounds_provider(),
                annotator=self._annotator_provider(),
                allow_multiple_cilia_per_nucleus=bool(self._allow_multiple_cilia_per_nucleus()),
            )
            scope = tuple(
                (status.sample_id, cohort_scope.prediction_targets_for_status(status))
                for status in statuses
            )
            if scope != self._reported_prediction_scope:
                self._reported_prediction_scope = scope
                self.prediction_scope_changed.emit()
            return statuses
        except (OSError, ValueError, yaml.YAMLError, CiliaScopeError) as error:
            # Availability reports invalid model selections and inputs; until
            # those are usable, rows describe the saved annotations alone.
            session.store.set_prediction_context({})
            self._prediction_scope_error = refusal_or_failure("Checking prediction settings", error)
            return session.store.statuses()

    def offer_statuses(self, statuses) -> None:
        """Lend the caller's fresh field scan to the next availability check,
        so the gate does not repeat a scan the caller just paid for."""

        self._offered_statuses = tuple(statuses)

    def measure_availability(self) -> tuple[bool, str | None]:
        """Whether a background measure can start, and why not if it cannot."""

        statuses = getattr(self, "_offered_statuses", None)
        self._offered_statuses = None
        session = self._session_provider()
        if session is None:
            return False, (
                self._no_session_reason() or "Start or load a run to measure every image."
            )
        if getattr(session.survey, "opened_files", False):
            # A handful of opened channel files shares the working store of
            # the folder they sit in; measuring "every image" from here would
            # replace that folder's recorded measurement. Measure this image
            # from Measure, or open the folder itself.
            return False, "Start a run on the image folder to measure every image."
        if self.is_busy():
            return False, "Wait until finding or measuring in every image is done."
        if self._is_live_measurement_running():
            return False, "Wait for the current image measurement to finish."
        if not (self._annotator_provider() or "").strip():
            return False, "Set an annotator before measuring the run."
        output_dir = getattr(session, "output_dir", None)
        if output_dir is not None and run_record_is_straight_through(output_dir):
            return False, (
                "Objects in this run were found and measured in one pass; "
                "find objects again to measure it with another profile."
            )
        if not fields_ready_to_measure(session.store, statuses=statuses):
            requirement = self._open_image_pixel_size_requirement()
            if requirement is not None:
                # Masks were drawn, so "draw masks" is not what is missing:
                # they are not in the folder because the image has no pixel
                # size to store them with.
                return False, f"{requirement} on the Load images tab before measuring the run."
            return False, (
                "Draw masks or use Find objects in at least one image before "
                "measuring the run."
            )
        # Last: waiting for the folder's files to be read is reported only
        # when nothing else stands in the way.
        if getattr(session, "preflight_pending", False):
            return False, _PIXEL_SIZES_BEING_READ
        return True, None

    # -- actions ------------------------------------------------------------

    def predict(
        self,
        *,
        scope: str,
        then_measure: bool = False,
        profile_path: str | Path | None = None,
        minimum_nucleus_diameter_um: float | None = None,
        confluence_area: str | None = None,
        excluded_edges: tuple[str, ...] | None = None,
        minimum_cilium_length_um: float | None = None,
        result_dir: str | Path | None = None,
    ) -> None:
        """Predict a scope, and when ``then_measure`` chain a measure after it.

        ``then_measure`` is the run-now timing: the same scope is measured once
        the prediction completes. The default is defer -- predicting leaves the
        packages for review and never measures on its own.
        """

        cohort_scope.validate_scope(scope)
        if then_measure:
            output_issue = measurement_output_directory_issue(
                None if result_dir is None else Path(result_dir)
            )
            if output_issue is not None:
                self._status.set_source(COMPLETION_SOURCE, output_issue)
                return
        ok, reason = self.predict_availability(scope=scope)
        if not ok:
            self._status.set_source(COMPLETION_SOURCE, reason)
            return
        session = self._session_provider()
        pairing = self._pairing_provider()
        annotator = self._annotator_provider()
        allow_multiple = bool(self._allow_multiple_cilia_per_nucleus())
        cilium_runner_kwargs = dict(self._cilium_runner_kwargs_provider())
        try:
            cilium_length_bounds = self._cilium_length_bounds_provider()
        except ValueError:
            self._status.set_source(
                COMPLETION_SOURCE,
                "Set a max cilium length above the min cilium length in Find "
                "objects to find objects in all images.",
            )
            return
        nucleus_filter, nucleus_inference = self._nucleus_settings_provider()
        packed_channel_bindings = (
            dict(self._packed_channel_bindings_provider())
            if cohort_scope.uses_declared_plane_bindings(session)
            else None
        )
        packed_cilium_model_channel = (
            self._packed_cilium_model_plane_provider()
            if packed_channel_bindings is not None
            else None
        )
        image_channel_decisions = dict(self._image_channel_decisions_provider())
        folders = list(discover_tiff_folders(session.source_folder))
        # The run's images were grouped by this convention when the folder
        # opened; detecting again could refuse a folder whose names two
        # conventions read, or miss one the person defined.
        convention = session.naming_convention
        output_dir = session.output_dir
        cohort_root = session.source_folder
        cohort_name = session.name
        try:
            experiment_id = session.metadata_store.read().experiment_id
        except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
            self._status.set_source(
                COMPLETION_SOURCE,
                user_facing_failure("Reading the experiment metadata", error),
            )
            return
        pixel_size_decisions = dict(self._pixel_size_decisions_provider())
        statuses = self.prediction_statuses(pairing=pairing)
        work_statuses = cohort_scope.prediction_statuses_for_scope(statuses, scope)
        skip_sample_ids = cohort_scope.prediction_skip_sample_ids(statuses, scope)

        def job(
            progress: Callable[[str], None],
            should_cancel: Callable[[], bool],
            progress_events: Callable[[object], None] | None = None,
        ):
            return predict_batch(
                folders,
                output_dir=output_dir,
                pairing=pairing,
                annotator=annotator,
                plugin_version=self._plugin_version,
                cohort_name=cohort_name,
                cohort_root=cohort_root,
                convention=convention,
                packed_channel_bindings=packed_channel_bindings,
                packed_cilium_model_channel=packed_cilium_model_channel,
                image_channel_decisions=image_channel_decisions,
                progress=progress,
                progress_events=progress_events,
                should_cancel=should_cancel,
                allow_multiple_cilia_per_nucleus=allow_multiple,
                skip_sample_ids=skip_sample_ids,
                overwrite_existing=scope == "all",
                cilium_runner_kwargs=cilium_runner_kwargs,
                cilium_length_bounds=cilium_length_bounds,
                pixel_size_decisions=pixel_size_decisions,
                nucleus_filter=nucleus_filter,
                nucleus_inference=nucleus_inference,
            )

        after: Callable[[], None] | None = None
        if then_measure and profile_path is not None:

            def measure_after_prediction() -> None:
                self.measure(
                    scope=scope,
                    profile_path=profile_path,
                    minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
                    confluence_area=confluence_area,
                    excluded_edges=excluded_edges,
                    minimum_cilium_length_um=minimum_cilium_length_um,
                    result_dir=Path(result_dir),
                )

            after = measure_after_prediction

        def finalize_prediction(summary) -> str | None:
            terminal_status = getattr(summary, "terminal_status", None)
            if terminal_status is not None:
                log_folder_predict_end(
                    terminal_status=terminal_status,
                    run_dir=summary.output_dir,
                    predicted=len(summary.predicted),
                    reused=len(summary.reused),
                    failed=len(summary.failed),
                    skipped=len(summary.skipped),
                )
            if getattr(summary, "predicted", ()):
                removed = invalidate_measurement_runs_for_experiment(
                    session.workspace_root,
                    experiment_id,
                )
                if removed:
                    self.measurements_invalidated.emit()
            return cohort_scope.prediction_failure_message(summary)

        def invalidate_after_predicted_field(event) -> None:
            # Each completed prediction makes the old cohort measurement stale
            # immediately. Do not wait for the overall summary: the user can
            # keep using Compare while this run continues, and a later field
            # can still fail after earlier packages were already replaced.
            if getattr(event, "outcome", None) != "predicted":
                return
            removed = invalidate_measurement_runs_for_experiment(
                session.workspace_root,
                experiment_id,
            )
            if removed:
                self.measurements_invalidated.emit()

        self._start(
            job,
            running_label="Finding objects in every image",
            done_label="Prediction",
            verb="Finding objects",
            sample_ids=[status.sample_id for status in work_statuses],
            labels=row_labels(work_statuses),
            suppressed_sample_ids=skip_sample_ids,
            after_success=after,
            after_success_skipped=None if after is None else "nothing was measured",
            on_success=finalize_prediction,
            on_failure=lambda text: log_folder_predict_end(
                terminal_status="failed", run_dir=output_dir, error=text
            ),
            on_field_event=invalidate_after_predicted_field,
        )

    def measure(
        self,
        *,
        scope: str,
        profile_path: str | Path,
        result_dir: str | Path,
        minimum_nucleus_diameter_um: float | None = None,
        confluence_area: str | None = None,
        excluded_edges: tuple[str, ...] | None = None,
        minimum_cilium_length_um: float | None = None,
    ) -> None:
        """Measure a scope with ``profile_path``.

        ``minimum_nucleus_diameter_um`` is the Measure section's stated
        floor, supplied when the profile states none of its own, and
        ``confluence_area`` its confluence choice and ``excluded_edges`` the
        image edges whose touching objects it leaves out; the batch writes the
        stated profile beside its run record. The run itself, from making
        ``result_dir`` ready to registering the settled run for Compare, is
        :func:`~ciliascope.cohort.folder_measurement.measure_folder` on the
        worker thread; this method gates it and reports what it settled as.
        """

        cohort_scope.validate_scope(scope)
        ok, reason = self.measure_availability()
        if not ok:
            self._status.set_source(COMPLETION_SOURCE, reason)
            return
        session = self._session_provider()
        run_dir = Path(result_dir)
        # A folder that cannot take the run is refused before anything is
        # written for it.
        output_issue = measurement_output_directory_issue(run_dir)
        if output_issue is not None:
            self._status.set_source(FAILURE_SOURCE, output_issue)
            return
        # Every folder-measure entry point crosses this boundary, including
        # Measure all and Find-then-Measure. Persist any queued live edit
        # before the controller snapshots the package roster, and before the
        # run directory is made, so a measure that cannot start leaves no
        # empty run directory behind. The dispatch says why when it refuses.
        if not self._prepare_measurement_dispatch():
            return
        output_dir = session.output_dir
        workspace_root = session.workspace_root
        profile = Path(profile_path)
        # The run roster is the whole folder. The availability gate above
        # requires at least one package, while measure_batch names every
        # package-less field as skipped so a partial folder never masquerades
        # as a one-image run.
        statuses = tuple(session.store.statuses())
        roster = [(status.sample_id, status.source_folder) for status in statuses]
        experiment_store_dir = session.metadata_store.root
        annotator = self._annotator_provider()
        cohort_name = session.name
        self.last_measure_run_dir = run_dir

        def job(
            progress: Callable[[str], None],
            should_cancel: Callable[[], bool],
            progress_events: Callable[[object], None] | None = None,
        ):
            return measure_folder(
                output_dir,
                workspace_root=workspace_root,
                profile_path=profile,
                progress=progress,
                progress_events=progress_events,
                should_cancel=should_cancel,
                minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
                confluence_area=confluence_area,
                excluded_edges=excluded_edges,
                minimum_cilium_length_um=minimum_cilium_length_um,
                fields=roster,
                annotator=annotator,
                cohort_name=cohort_name,
                tables_dir=run_dir,
                experiment_store_dir=experiment_store_dir,
            )

        def finish_measurement(measurement: FolderMeasurement) -> str | None:
            summary = measurement.summary
            terminal_status = cohort_scope.measurement_terminal_status(summary)
            # The session log is what a bug report is read from, so every
            # field that failed is named there with its reason before the
            # run is classified, and the end line names the run directory
            # the bundle reads the run record from.
            for outcome in getattr(summary, "failed", ()):
                log_folder_measure_field_failed(
                    sample_id=str(getattr(outcome, "sample_id", "")),
                    error_code=getattr(outcome, "error_code", None),
                    message=getattr(outcome, "error_message", None),
                )
            log_folder_measure_end(
                terminal_status=terminal_status,
                run_dir=run_dir,
                measured=len(getattr(summary, "measured", ())),
                reused=len(getattr(summary, "reused", ())),
                failed=len(getattr(summary, "failed", ())),
                skipped=len(getattr(summary, "skipped", ())),
            )
            self.folder_measurement_terminal.emit(terminal_status)
            self.folder_measured.emit(run_dir)
            if measurement.registration_error is not None:
                return user_facing_failure(
                    "The measurement finished, but listing it for Compare",
                    measurement.registration_error,
                )
            return cohort_scope.measurement_problem_message(terminal_status, summary)

        def finish_failed_measurement(message: str) -> None:
            terminal_status = (
                cohort_scope.recorded_measurement_terminal_status(run_dir) or "failed"
            )
            log_folder_measure_end(
                terminal_status=terminal_status,
                run_dir=run_dir,
                error=message,
            )
            self.folder_measurement_terminal.emit(terminal_status)
            self.folder_measured.emit(run_dir)

        self._start(
            job,
            running_label="Measuring the run",
            done_label="Measurement",
            verb="Measuring",
            sample_ids=[sample_id for sample_id, _folder in roster],
            labels=row_labels(statuses),
            on_success=finish_measurement,
            on_failure=finish_failed_measurement,
        )

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()

    def active_thread(self) -> QThread | None:
        """Return the live folder worker thread for dock-close coordination."""

        return self._thread

    # -- worker lifecycle ---------------------------------------------------

    def _start(
        self,
        job: Callable[..., object],
        *,
        running_label: str,
        done_label: str,
        verb: str,
        sample_ids: list[str],
        labels: dict[str, str],
        after_success: Callable[[], None] | None = None,
        after_success_skipped: str | None = None,
        on_success: Callable[[object], str | None] | None = None,
        on_failure: Callable[[str], None] | None = None,
        on_field_event: Callable[[object], None] | None = None,
        suppressed_sample_ids: list[str] | tuple[str, ...] = (),
    ) -> None:
        worker = CohortBatchScopeWorker(job)
        self._worker = worker
        self._succeeded = False
        self._after_success = after_success
        # What the footer adds when this run fails and the step chained
        # after it ("nothing was measured") therefore does not start.
        self._after_success_skipped = after_success_skipped
        self._success_callback = on_success
        self._failure_callback = on_failure
        self._field_event_callback = on_field_event
        self._suppressed_run_sample_ids = set(suppressed_sample_ids)
        self._done_label = done_label
        # Signal-to-signal keeps the receiver context, so a worker that
        # outlives the controller drops the connection instead of emitting
        # into a destroyed object.
        worker.field_event.connect(self._on_worker_field_event)
        worker.finished.connect(self.run_finished)
        self.run_started.emit(verb, list(sample_ids), dict(labels))

        # Bound QObject slots carry receiver context. Qt disconnects them when
        # this controller is deleted, unlike Python closures that keep running
        # after dock teardown and then emit into dead C++ signal objects.
        worker.progressed.connect(self._on_worker_progressed)
        worker.succeeded.connect(self._on_worker_succeeded)
        # ``_on_worker_failed`` translates the ferried exception and re-emits
        # ``run_failed`` with the rendered text.
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_finished)
        # A settled folder run is stored in the higher-priority completion
        # source. Clear it before publishing this run's progress or the footer
        # keeps rendering the previous "complete" message for the entire run.
        self._status.clear_source(COMPLETION_SOURCE)
        self._status.clear_source(FAILURE_SOURCE)
        self._status.set_source(PROGRESS_SOURCE, f"{running_label}…")
        self.busy_changed.emit(True)
        self._run_async(worker)

    @Slot(str)
    def _on_worker_progressed(self, message: str) -> None:
        self._status.set_source(PROGRESS_SOURCE, message)

    @Slot(object)
    def _on_worker_field_event(self, event: object) -> None:
        callback = self._field_event_callback
        if callback is not None:
            callback(event)
        if (
            getattr(event, 'phase', None) == 'reused'
            and getattr(event, "sample_id", None) in self._suppressed_run_sample_ids
        ):
            return
        self.run_event.emit(event)

    @Slot(object)
    def _on_worker_succeeded(self, result: object) -> None:
        # Commit the run's side effect before announcing completion, so a
        # reader reacting to the completion message sees the recorded run.
        callback = self._success_callback
        completion_problem = None
        if callback is not None:
            completion_problem = callback(result)
        if completion_problem:
            self._succeeded = False
            self.run_failed.emit(completion_problem)
            self._status.set_source(FAILURE_SOURCE, completion_problem)
            return
        if getattr(result, "cancelled", False):
            # A folder run returns its partial summary normally when a
            # cooperative stop is observed. That is a settled run, not a
            # success: in particular Find+Measure must not launch Measure after
            # the user (or application shutdown) cancelled Find.
            self._succeeded = False
            self._status.set_source(COMPLETION_SOURCE, f"{self._done_label} cancelled.")
            return
        # A failed run is not followed by the step chained after it:
        # Find then Measure has nothing found to measure.
        status = getattr(result, "terminal_status", "complete")
        word = status if status in ("partial", "failed") else "complete"
        self._succeeded = word != "failed"
        skipped = self._after_success_skipped
        if word == "failed" and skipped:
            self._status.set_source(COMPLETION_SOURCE, f"{self._done_label} failed, so {skipped}.")
            return
        if isinstance(result, FolderMeasurement):
            no_masks = cohort_scope.measurement_no_masks_count(status, result.summary)
            if no_masks:
                noun = "image" if no_masks == 1 else "images"
                self._status.set_source(
                    COMPLETION_SOURCE,
                    f"Measurement finished; {no_masks} {noun} had no masks to measure.",
                )
                return
        finished = "partly finished" if word == "partial" else word
        self._status.set_source(COMPLETION_SOURCE, f"{self._done_label} {finished}.")

    @Slot(object)
    def _on_worker_failed(self, error: BaseException) -> None:
        text = refusal_or_failure(self._done_label, error)
        callback = self._failure_callback
        if callback is not None:
            callback(text)
        self._status.set_source(FAILURE_SOURCE, text)
        self.run_failed.emit(text)

    def _run_on_thread(self, worker: CohortBatchScopeWorker) -> None:
        thread = QThread(self._owner)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would delete it a second time, on the worker thread, and
        # the two deletions race and crash the process.
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        self._thread_workers[thread] = worker
        self._thread = thread
        thread.start()

    def _on_worker_finished(self) -> None:
        self._status.clear_source(PROGRESS_SOURCE)
        self._worker = None
        after = self._after_success
        succeeded = self._succeeded
        self._after_success = None
        self._after_success_skipped = None
        self._success_callback = None
        self._failure_callback = None
        self._field_event_callback = None
        self._suppressed_run_sample_ids.clear()
        self._done_label = ""
        self._succeeded = False
        if succeeded and after is not None:
            # A chained measure starts its own run and re-emits busy_changed;
            # only announce not-busy when nothing followed this run.
            after()
        if not self.is_busy():
            self.busy_changed.emit(False)

    @Slot()
    def _on_thread_finished(self) -> None:
        self._thread_workers.pop(self.sender(), None)
        if self.sender() is self._thread:
            self._thread = None


__all__ = [
    "CohortScopeController",
    "PROGRESS_SOURCE",
    "COMPLETION_SOURCE",
    "FAILURE_SOURCE",
]
