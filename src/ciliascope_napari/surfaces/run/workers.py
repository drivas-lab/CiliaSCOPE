"""QObject workers that run nucleus and cilium inference off the GUI thread.

The workers are plain QObject subclasses that own no Qt widgets and depend
only on the inference contract layer and Qt signals, so the run section
holds none of the thread-worker machinery.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Mapping

import numpy as np
from qtpy.QtCore import QObject, Signal, Slot

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.hashing import hash_sample_array
from ciliascope.runtime.runner_metadata import runner_device_label, runner_source_model_id
from ciliascope.inference.conditioned_cascade_result import ConditionedCascadeResult
from ciliascope.runtime import run_inference_on_arrays_async
from ciliascope.runtime.runner_contract import (
    InferenceRunnerSpec,
    get_inference_runner,
)
from ciliascope.runtime.safety_policy import (
    InferenceFailureReport,
    classify_inference_failure,
)
from ciliascope.runtime.inference_dispatch import SupervisedInferenceHandle
from ciliascope.runtime.results import SupervisedInferenceResult
from ciliascope_napari.shared.copy.failure_text import (
    plain_failure_reason,
    user_facing_failure,
)


def _harness_error_report(
    *,
    runner_label: str,
    exc: BaseException,
    failure_kind: str = "harness_error",
    user_message: str | None = None,
) -> InferenceFailureReport:
    """Wrap a parent-side exception in a structured failure report.

    Parent and child failures share the same signal. Show the caller's
    message or a plain-language explanation, keeping the exception type
    and text available in Show details.
    """

    detail = f"{type(exc).__name__}: {exc}"
    return InferenceFailureReport(
        failure_kind=failure_kind,
        user_message=user_facing_failure(runner_label, exc) if user_message is None else user_message,
        detail_message=detail,
        exception_type=type(exc).__name__,
    )


# ------------------------------------------------------------------
# Worker classes
# ------------------------------------------------------------------

class _NucleusRunWorker(QObject):
    """Run one nucleus-model inference call away from the Qt event loop.

    A runner ID selects supervised, cancellable inference in a child
    process. A supplied runner object executes directly on this thread.
    """

    # The prediction, the image shape, the model id, the device, the seconds
    # taken, the run's warnings, and the stray nucleus pieces the harness
    # dropped from the prediction.
    succeeded = Signal(object, object, str, str, float, object, int)
    failed = Signal(InferenceFailureReport, str)
    finished = Signal()

    def __init__(
        self,
        *,
        runner: object | None = None,
        runner_id: str | None = None,
        spec: InferenceRunnerSpec | None = None,
        nucleus_image: np.ndarray,
        pixel_size_um: float,
        elapsed_timer: Callable[[], float],
        started_at: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        runner_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        if (runner is None) == (runner_id is None):
            raise ValueError(
                "_NucleusRunWorker requires exactly one of runner or runner_id"
            )
        self._runner = runner
        self._runner_id = runner_id
        self._spec = spec
        self._nucleus_image = nucleus_image
        self._pixel_size_um = float(pixel_size_um)
        self._elapsed_timer = elapsed_timer
        self._started_at = started_at
        self._extra_env = dict(extra_env) if extra_env else None
        self._runner_kwargs = dict(runner_kwargs) if runner_kwargs else None
        self._cancel_event = threading.Event()
        self._handle: SupervisedInferenceHandle | None = None

    def cancel(self) -> None:
        """Request cancellation of supervised inference from the GUI thread.

        An in-process runner neither polls the event nor suppresses its
        result when the event is set.
        """

        self._cancel_event.set()
        handle = self._handle
        if handle is not None:
            handle.cancel()

    @Slot()
    def run(self) -> None:
        try:
            self._nucleus_image = np.asarray(self._nucleus_image).copy()
            started_at = (
                self._elapsed_timer()
                if self._started_at is None
                else self._started_at
            )
            if self._runner_id is not None:
                self._run_supervised(started_at)
            else:
                self._run_legacy(started_at)
        except Exception as err:
            self.failed.emit(
                _harness_error_report(runner_label="Nucleus run", exc=err),
                "",
            )
        finally:
            self.finished.emit()

    def _run_legacy(self, started_at: float) -> None:
        runner = self._runner
        assert runner is not None
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                prediction = runner.run(
                    self._nucleus_image,
                    pixel_size_um=self._pixel_size_um,
                    **(self._runner_kwargs or {}),
                )
        except ImportError as err:
            report = _harness_error_report(
                runner_label="Nucleus run",
                exc=err,
                failure_kind="dependency_missing",
                user_message=f"Nucleus run unavailable: {plain_failure_reason(err)}.",
            )
            self.failed.emit(report, "")
            return
        except Exception as err:
            self.failed.emit(
                _harness_error_report(runner_label="Nucleus run", exc=err),
                "",
            )
            return
        source_model_id = runner_source_model_id(runner)
        warning_messages = tuple(str(item.message) for item in captured)
        warning_messages += tuple(
            str(message) for message in getattr(runner, "last_warning_messages", ())
        )
        self.succeeded.emit(
            np.asarray(prediction),
            tuple(self._nucleus_image.shape),
            source_model_id,
            runner_device_label(runner),
            max(0.0, self._elapsed_timer() - started_at),
            warning_messages,
            0,
        )

    def _run_supervised(self, started_at: float) -> None:
        runner_id = self._runner_id
        assert runner_id is not None
        if self._cancel_event.is_set():
            self._emit_cancelled(runner_label="Nucleus run", run_dir="")
            return
        self._handle = run_inference_on_arrays_async(
            runner_id=runner_id,
            images=(self._nucleus_image,),
            pixel_size_um=self._pixel_size_um,
            spec=self._spec,
            extra_env=self._extra_env,
            runner_kwargs=self._runner_kwargs,
        )
        if self._cancel_event.is_set():
            self._handle.cancel()
        result = self._handle.wait()
        if self._cancel_event.is_set() and result.failure_report is None:
            # The user cancelled after the child had already produced a
            # successful result; honor the cancel intent rather than
            # silently applying a prediction the user no longer wants.
            run_dir = "" if result.run_dir is None else str(result.run_dir)
            self._emit_cancelled(runner_label="Nucleus run", run_dir=run_dir)
            return
        self._emit_supervised_result(
            result, started_at=started_at, runner_label="Nucleus run"
        )

    def _emit_supervised_result(
        self,
        result: SupervisedInferenceResult,
        *,
        started_at: float,
        runner_label: str,
    ) -> None:
        del runner_label
        run_dir = "" if result.run_dir is None else str(result.run_dir)
        if result.failure_report is not None:
            self.failed.emit(result.failure_report, run_dir)
            return
        elapsed = max(0.0, self._elapsed_timer() - started_at)
        prediction = result.prediction
        assert prediction is not None  # invariant: success → prediction populated
        self.succeeded.emit(
            np.asarray(prediction),
            tuple(self._nucleus_image.shape),
            result.source_model_id or "",
            result.device_info.label,
            elapsed,
            tuple(result.warning_messages),
            int(result.nucleus_stray_pieces_dropped),
        )

    def _emit_cancelled(self, *, runner_label: str, run_dir: str) -> None:
        report = classify_inference_failure(
            runner_label=runner_label,
            process_status="cancelled",
            timed_out=False,
            exit_code=0,
            elapsed_seconds=0.0,
            child_payload=None,
            parent_message="user_cancelled",
        )
        self.failed.emit(report, run_dir)


class _CiliumRunWorker(QObject):
    """Run one cilium inference call away from the Qt event loop.

    See :class:`_NucleusRunWorker` for the runner-vs-runner_id contract.
    """

    succeeded = Signal(object, object, str, str, float, object, object, object)
    failed = Signal(InferenceFailureReport, str)
    finished = Signal()

    def __init__(
        self,
        *,
        runner: object | None = None,
        runner_id: str | None = None,
        spec: InferenceRunnerSpec | None = None,
        nucleus_image: np.ndarray,
        cilium_image: np.ndarray,
        pixel_size_um: float,
        elapsed_timer: Callable[[], float],
        started_at: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        cilium_filter_overrides: Mapping[str, object] | None = None,
        cilium_length_bounds: CiliumLengthBounds,
        object_count_hint: int | None = None,
        nucleus_instances: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if (runner is None) == (runner_id is None):
            raise ValueError(
                "_CiliumRunWorker requires exactly one of runner or runner_id"
            )
        self._cilium_length_bounds = cilium_length_bounds
        self._runner = runner
        self._runner_id = runner_id
        self._spec = spec
        self._nucleus_image = nucleus_image
        self._cilium_image = cilium_image
        self._nucleus_instances = (
            None if nucleus_instances is None else np.asarray(nucleus_instances).copy()
        )
        self._pixel_size_um = float(pixel_size_um)
        self._elapsed_timer = elapsed_timer
        self._started_at = started_at
        self._extra_env = dict(extra_env) if extra_env else None
        self._cilium_filter_overrides = dict(cilium_filter_overrides or {})
        self._object_count_hint = object_count_hint
        self._cancel_event = threading.Event()
        self._handle: SupervisedInferenceHandle | None = None

    def cancel(self) -> None:
        self._cancel_event.set()
        handle = self._handle
        if handle is not None:
            handle.cancel()

    @Slot()
    def run(self) -> None:
        try:
            self._nucleus_image = np.asarray(self._nucleus_image).copy()
            self._cilium_image = np.asarray(self._cilium_image).copy()
            input_fingerprints = (
                hash_sample_array(self._nucleus_image),
                hash_sample_array(self._cilium_image),
            )
            started_at = (
                self._elapsed_timer()
                if self._started_at is None
                else self._started_at
            )
            if self._runner_id is not None:
                self._run_supervised(started_at, input_fingerprints)
            else:
                self._run_legacy(started_at, input_fingerprints)
        except Exception as err:
            self.failed.emit(
                _harness_error_report(runner_label="Cilium run", exc=err),
                "",
            )
        finally:
            self.finished.emit()

    def _run_legacy(
        self,
        started_at: float,
        input_fingerprints: tuple[str, str],
    ) -> None:
        # The in-process runner is reached only through the cilium runner
        # factory a test hands the Run section; the dock never supplies one,
        # and every cilium run in the application goes through the
        # supervised harness. This path applies no cilium length span.
        runner = self._runner
        assert runner is not None
        run_kwargs: dict[str, object] = {"pixel_size_um": self._pixel_size_um}
        run_kwargs.update(self._cilium_filter_overrides)
        if self._nucleus_instances is not None:
            run_kwargs["nucleus_instances"] = self._nucleus_instances
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                prediction = runner.run(
                    self._nucleus_image,
                    self._cilium_image,
                    **run_kwargs,
                )
        except Exception as err:
            self.failed.emit(
                _harness_error_report(runner_label="Cilium run", exc=err),
                "",
            )
            return
        warning_messages = tuple(str(item.message) for item in captured)
        warning_messages += tuple(
            str(message) for message in getattr(runner, "last_warning_messages", ())
        )
        elapsed_seconds = max(0.0, self._elapsed_timer() - started_at)
        source_model_id = runner_source_model_id(runner)
        self.succeeded.emit(
            np.asarray(prediction),
            tuple(self._nucleus_image.shape),
            source_model_id,
            runner_device_label(runner),
            elapsed_seconds,
            warning_messages,
            input_fingerprints,
            {},
        )

    def _run_supervised(
        self,
        started_at: float,
        input_fingerprints: tuple[str, str],
    ) -> None:
        runner_id = self._runner_id
        assert runner_id is not None
        spec = self._spec if self._spec is not None else get_inference_runner(runner_id)
        if self._cancel_event.is_set():
            self._emit_cancelled(runner_label="Cilium run", run_dir="")
            return
        if self._nucleus_instances is not None:
            import tempfile
            from pathlib import Path
            import tifffile

            with tempfile.TemporaryDirectory(
                prefix="ciliascope-prior-mask-"
            ) as prior_tmp_dir:
                prior_mask_path = Path(prior_tmp_dir) / "nucleus_instances.tif"
                mask_arr = np.asarray(self._nucleus_instances)
                tifffile.imwrite(
                    str(prior_mask_path),
                    mask_arr.astype(
                        np.uint16 if int(mask_arr.max(initial=0)) <= 65535 else np.int32
                    ),
                )
                effective_kwargs = dict(self._cilium_filter_overrides)
                effective_kwargs["nucleus_instances_path"] = str(prior_mask_path)
                self._handle = run_inference_on_arrays_async(
                    runner_id=runner_id,
                    images=(self._nucleus_image, self._cilium_image),
                    pixel_size_um=self._pixel_size_um,
                    spec=spec,
                    extra_env=self._extra_env,
                    runner_kwargs=effective_kwargs,
                    object_count_hint=self._object_count_hint,
                    cilium_length_bounds=self._cilium_length_bounds,
                )
                if self._cancel_event.is_set():
                    self._handle.cancel()
                result = self._handle.wait()
        else:
            self._handle = run_inference_on_arrays_async(
                runner_id=runner_id,
                images=(self._nucleus_image, self._cilium_image),
                pixel_size_um=self._pixel_size_um,
                spec=spec,
                extra_env=self._extra_env,
                runner_kwargs=self._cilium_filter_overrides,
                object_count_hint=self._object_count_hint,
                cilium_length_bounds=self._cilium_length_bounds,
            )
            if self._cancel_event.is_set():
                self._handle.cancel()
            result = self._handle.wait()
        if self._cancel_event.is_set() and result.failure_report is None:
            run_dir = "" if result.run_dir is None else str(result.run_dir)
            self._emit_cancelled(runner_label="Cilium run", run_dir=run_dir)
            return
        run_dir = "" if result.run_dir is None else str(result.run_dir)
        if result.failure_report is not None:
            self.failed.emit(result.failure_report, run_dir)
            return
        elapsed = max(0.0, self._elapsed_timer() - started_at)
        prediction = result.prediction
        assert prediction is not None
        result_metadata = _cilium_result_metadata(result)
        self.succeeded.emit(
            np.asarray(prediction),
            tuple(self._nucleus_image.shape),
            result.source_model_id or "",
            result.device_info.label,
            elapsed,
            tuple(result.warning_messages),
            input_fingerprints,
            result_metadata,
        )

    def _emit_cancelled(self, *, runner_label: str, run_dir: str) -> None:
        report = classify_inference_failure(
            runner_label=runner_label,
            process_status="cancelled",
            timed_out=False,
            exit_code=0,
            elapsed_seconds=0.0,
            child_payload=None,
            parent_message="user_cancelled",
        )
        self.failed.emit(report, run_dir)


def _conditioned_result_metadata(
    cascade: ConditionedCascadeResult | None,
) -> dict[str, object]:
    """Flatten the core's cascade result into the run signal's payload.

    The headless core parses the child's YAML sidecar and owns the schema;
    this function only reshapes the parsed result into the mapping the run
    coordinator's slot consumes.

    The cascade's parent assignments and the distances it ranks
    claimants by are forwarded: the run coordinator carries them onto the
    nuclei Find's size filter keeps, as a folder run does
    (:func:`ciliascope.linking.cascade_links.cascade_parent_links_for_masks`).
    Its base coordinates are not; headless callers read
    ``SupervisedInferenceResult.cascade`` directly.
    """

    if cascade is None:
        return {}
    return {
        "phase_durations_s": dict(cascade.phase_durations_s),
        "object_counts": dict(cascade.object_counts),
        "provenance": {
            "nucleus_model_id": cascade.provenance.nucleus_model_id,
            "nucleus_prior_source_model_id": (
                cascade.provenance.nucleus_prior_source_model_id
            ),
            "cilium_artifact_fingerprint": (
                cascade.provenance.cilium_artifact_fingerprint
            ),
            "training_commit": cascade.provenance.training_commit,
            "prior_source": cascade.provenance.prior_source,
        },
        "nucleus_instances": np.asarray(cascade.nucleus_instances),
        "nucleus_stray_pieces_dropped": int(
            getattr(cascade, "nucleus_stray_pieces_dropped", 0)
        ),
        "parent_assignments": dict(cascade.parent_assignments),
        "centroid_distances_px": dict(cascade.centroid_distances_px()),
    }


def _cilium_result_metadata(result: SupervisedInferenceResult) -> dict[str, object]:
    """The run signal's payload for one cilium run, whichever family ran.

    ``cilium_length_bounds`` is forwarded for every cilium family, not
    only the cascade, so the status line can say how many detections the
    length bounds removed. Without it a user watching objects disappear
    between one run and the next has no way to see that a rule removed
    them. The key is absent when the run carries no bounds record, which
    the status line reads as nothing to say rather than as a pass that
    dropped nothing.
    """

    metadata = _conditioned_result_metadata(result.cascade)
    if result.cilium_length_bounds is not None:
        metadata["cilium_length_bounds"] = result.cilium_length_bounds
    # A network whose base head was trained returns each cilium's base point;
    # the run coordinator places them on the Basal tab as predicted records.
    # The conditioned cascade's own base coordinates stay off the payload (see
    # above); these come from a different contract, the pack's declaration
    # that its base head was supervised.
    if result.base_side is not None:
        metadata["base_side"] = result.base_side
    return metadata
