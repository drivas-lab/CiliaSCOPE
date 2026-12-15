"""Parent-side supervised inference dispatch over one-shot and persistent child workers.

Resolves runner specs, selects devices, gates runs with memory preflight, executes in
a warm persistent worker or one-shot child, and finalizes every successful result
through inference post-processing before returning ``SupervisedInferenceResult``.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import threading
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.validators import require_positive_float
from ciliascope.io.formats.ome_tiff import write_ome_tiff
from ciliascope.io.yaml_files import write_yaml
from ciliascope.runtime.child_env import (
    INFERENCE_DEVICE_ENV_VAR,
    INFERENCE_LOG_DIR_ENV_VAR,
    INFERENCE_REGISTRATION_MODULES_ENV_VAR,
)
from ciliascope.runtime.child_process_worker import RUNNER_KWARGS_RESERVED_KEYS
from ciliascope.runtime.cpu_containment import CPU_CONTAINMENT_ENV_VAR
from ciliascope.runtime.devices import DeviceSelectionError, probe_device_for_runner
from ciliascope.runtime.persistent.worker import (
    PersistentInferenceRequest,
    derive_worker_model_key,
    dispatch_persistent_inference,
)
from ciliascope.runtime.process import (
    _KILL_GRACE_SECONDS,
    _TERMINATE_GRACE_SECONDS,
    _new_run_dir,
    _safe_token,
    child_env_for_inference,
    cpu_rate_percent_from_env,
    run_supervised_process,
    wrap_with_cpu_quota,
)
from ciliascope.runtime.results import (
    SupervisedInferenceError,
    SupervisedInferenceResult,
    _complete_inference_result,
    _parent_message_from_supervised_error,
    _path_write_state,
    annotate_supervised_inference_failure,
)
from ciliascope.runtime.runner_contract import (
    InferenceEstimateContext,
    InferenceRunnerSpec,
    get_inference_runner,
    runner_display_name,
    runner_unavailable_reasons,
    spec_accepts_input_arity,
    spec_input_arity_error,
)
from ciliascope.runtime.runtime_safety import MAX_INFERENCE_RUN_SECONDS
from ciliascope.runtime.safety_policy import (
    DeviceInfo,
    PreflightDecision,
    classify_inference_failure,
    preflight,
)


def _finalize_result(
    result: SupervisedInferenceResult,
    *,
    pixel_size_um: float,
    cilium_length_bounds: CiliumLengthBounds,
) -> SupervisedInferenceResult:
    """Lazily run ``finalize_supervised_result`` on a finished child result once
    (sidecars, cilium length bounds, one-piece nuclei).
    """

    from ciliascope.inference.postprocess.supervised_result import finalize_supervised_result

    return finalize_supervised_result(
        result, pixel_size_um=pixel_size_um, cilium_length_bounds=cilium_length_bounds
    )


def run_supervised_inference(
    *,
    runner_id: str,
    images: tuple[np.ndarray, ...],
    pixel_size_um: float,
    log_root: str | Path | None = None,
    python_executable: str | Path | None = None,
    spec: InferenceRunnerSpec | None = None,
    cancel_event: threading.Event | None = None,
    extra_env: Mapping[str, str] | None = None,
    runner_kwargs: Mapping[str, object] | None = None,
    object_count_hint: int | None = None,
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> SupervisedInferenceResult:
    """Supply equal-shaped planes in runner order (nucleus then cilium for paired
    inputs) at the given µm/px. Persistent runners retry a refused memory check once
    if an idle worker can be evicted. Reserved environment keys raise on the one-shot
    path and produce a failure report on the persistent path.
    """

    pixel_size = require_positive_float(pixel_size_um, "pixel_size_um")
    runner_kwargs_payload = _validated_runner_kwargs(runner_kwargs)
    raw_images = tuple(images)
    if not raw_images:
        raise ValueError("run_supervised_inference requires at least one image")
    spec_value = spec if spec is not None else get_inference_runner(runner_id)
    if not spec_accepts_input_arity(spec_value, len(raw_images)):
        raise ValueError(
            spec_input_arity_error(runner_id, spec_value, len(raw_images), noun="image(s)")
        )
    return _run_supervised_inference_core(
        runner_id=runner_id,
        spec_value=spec_value,
        inputs=_ArrayInferenceInputs(images=raw_images),
        pixel_size=pixel_size,
        runner_kwargs_payload=runner_kwargs_payload,
        estimate_context=InferenceEstimateContext(
            pixel_size_um=pixel_size,
            extra_env=dict(extra_env or {}),
            runner_kwargs=dict(runner_kwargs_payload),
            object_count_hint=object_count_hint,
        ),
        log_root=log_root,
        python_executable=python_executable,
        extra_env=extra_env,
        cancel_event=cancel_event,
        cilium_length_bounds=cilium_length_bounds,
    )


def run_supervised_inference_from_paths(
    *,
    runner_id: str,
    image_paths: tuple[str | Path, ...],
    pixel_size_um: float,
    input_channels: tuple[int | None, ...] | None = None,
    output_labels_path: str | Path | None = None,
    log_root: str | Path | None = None,
    python_executable: str | Path | None = None,
    spec: InferenceRunnerSpec | None = None,
    extra_env: Mapping[str, str] | None = None,
    runner_kwargs: Mapping[str, object] | None = None,
    object_count_hint: int | None = None,
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> SupervisedInferenceResult:
    """Read TIFF headers for preflight and decode pixels in a non-cancellable child. The
    one-shot path requires either all channel indices or none. A label output must
    differ from every input path.
    """

    pixel_size = require_positive_float(pixel_size_um, "pixel_size_um")
    runner_kwargs_payload = _validated_runner_kwargs(runner_kwargs)
    paths = tuple(Path(path) for path in image_paths)
    if not paths:
        raise ValueError("run_supervised_inference_from_paths requires at least one image")
    channels = (
        tuple(None for _path in paths)
        if input_channels is None
        else tuple(input_channels)
    )
    if len(channels) != len(paths):
        raise ValueError("input_channels must match image_paths length")

    spec_value = spec if spec is not None else get_inference_runner(runner_id)
    if not spec_accepts_input_arity(spec_value, len(paths)):
        raise ValueError(
            spec_input_arity_error(runner_id, spec_value, len(paths), noun="image path(s)")
        )
    return _run_supervised_inference_core(
        runner_id=runner_id,
        spec_value=spec_value,
        inputs=_PathInferenceInputs(
            paths=paths,
            channels=channels,
            output_labels_path=(
                None if output_labels_path is None else Path(output_labels_path)
            ),
        ),
        pixel_size=pixel_size,
        runner_kwargs_payload=runner_kwargs_payload,
        estimate_context=InferenceEstimateContext(
            pixel_size_um=pixel_size,
            extra_env=dict(extra_env or {}),
            runner_kwargs=dict(runner_kwargs_payload),
            object_count_hint=object_count_hint,
        ),
        log_root=log_root,
        python_executable=python_executable,
        extra_env=extra_env,
        cancel_event=None,
        cilium_length_bounds=cilium_length_bounds,
    )


@dataclass(frozen=True)
class _ArrayInferenceInputs:
    """Images held in memory; the harness writes them into the run directory."""

    images: tuple[object, ...]


@dataclass(frozen=True)
class _PathInferenceInputs:
    """On-disk input descriptor: TIFF ``paths``, per-input ``channels`` (``None`` for
    single-plane), and optional ``output_labels_path``.
    """

    paths: tuple[Path, ...]
    channels: tuple[int | None, ...]
    output_labels_path: Path | None


def _refused_before_launch(
    *,
    runner_id: str,
    device_info: DeviceInfo,
    decision: PreflightDecision,
    parent_message: str,
) -> SupervisedInferenceResult:
    """A run that was refused before any child process started."""

    report = classify_inference_failure(
        runner_label=runner_display_name(runner_id),
        process_status="not_started",
        timed_out=False,
        exit_code=0,
        elapsed_seconds=0.0,
        child_payload=None,
        parent_message=parent_message,
    )
    return SupervisedInferenceResult(
        runner_id=runner_id,
        device_info=device_info,
        preflight=decision,
        prediction=None,
        source_model_id=None,
        elapsed_seconds=0.0,
        failure_report=report,
        run_dir=None,
        summary_path=None,
        output_labels_path=None,
    )


def _child_env_with_caller_overlay(
    device_info: DeviceInfo,
    extra_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Layer caller ``extra_env`` onto ``child_env_for_inference(device_info)``,
    rejecting harness-owned device, registration, and containment keys.
    """

    env = child_env_for_inference(device_info)
    if extra_env:
        reserved_keys = {
            INFERENCE_DEVICE_ENV_VAR,
            INFERENCE_REGISTRATION_MODULES_ENV_VAR,
            CPU_CONTAINMENT_ENV_VAR,
        }
        for key, value in extra_env.items():
            key_text = str(key)
            if key_text in reserved_keys:
                raise ValueError(
                    f"extra_env key {key_text!r} collides with a harness-"
                    "owned environment variable; harness policy must not "
                    "be overridden through extra_env"
                )
            env[key_text] = str(value)
    return env


def _run_supervised_inference_core(
    *,
    runner_id: str,
    spec_value: InferenceRunnerSpec,
    inputs: _ArrayInferenceInputs | _PathInferenceInputs,
    pixel_size: float,
    runner_kwargs_payload: dict[str, object],
    estimate_context: InferenceEstimateContext,
    log_root: str | Path | None,
    python_executable: str | Path | None,
    extra_env: Mapping[str, str] | None,
    cancel_event: threading.Event | None,
    cilium_length_bounds: CiliumLengthBounds,
) -> SupervisedInferenceResult:
    """Shared preflight, dispatch, and finalization pipeline for array- and path-based
    supervised inference.
    """

    unavailable_reasons = runner_unavailable_reasons(spec_value)
    if unavailable_reasons:
        message = " ".join(unavailable_reasons)
        return _refused_before_launch(
            runner_id=runner_id,
            device_info=DeviceInfo(kind="cpu", label="unavailable"),
            decision=PreflightDecision(
                kind="refuse",
                estimate_bytes=0,
                available_bytes=0,
                user_message=message,
            ),
            parent_message=f"preflight_refused: {message}",
        )
    try:
        device_info = probe_device_for_runner(spec_value)
    except DeviceSelectionError as exc:
        return _refused_before_launch(
            runner_id=runner_id,
            device_info=DeviceInfo(kind="cpu", label="unavailable"),
            decision=PreflightDecision(
                kind="refuse",
                estimate_bytes=0,
                available_bytes=0,
                user_message=str(exc),
            ),
            parent_message=str(exc),
        )

    # The memory estimate reads a context naming the device the run will use.
    estimate_context = replace(estimate_context, device_kind=device_info.kind)

    # Shape and dtype drive preflight. In-memory inputs that expose both are
    # not materialized until preflight has accepted the run; on-disk inputs
    # are only ever read for their TIFF headers here.
    image_arrays: tuple[np.ndarray, ...] | None = None
    if isinstance(inputs, _PathInferenceInputs):
        facts = tuple(
            _tiff_input_facts(path, channel=channel)
            for path, channel in zip(inputs.paths, inputs.channels, strict=True)
        )
    else:
        lazy_facts = tuple(_array_input_facts(image) for image in inputs.images)
        if all(fact is not None for fact in lazy_facts):
            facts = tuple(fact for fact in lazy_facts if fact is not None)
        else:
            image_arrays = tuple(np.asarray(image) for image in inputs.images)
            facts = tuple(
                (tuple(int(dim) for dim in array.shape), np.dtype(array.dtype))
                for array in image_arrays
            )
    expected_shape = facts[0][0]
    primary_dtype = facts[0][1]
    for index, (shape, _dtype) in enumerate(facts[1:], start=1):
        if shape != expected_shape:
            raise ValueError(
                f"input {index} has shape {shape}; expected "
                f"{expected_shape} to match the first input"
            )
    image_shapes = tuple(shape for shape, _dtype in facts)

    def _preflight() -> PreflightDecision:
        return preflight(
            image_shapes=image_shapes,
            dtype=primary_dtype,
            device=device_info,
            estimate_peak_memory=lambda shapes, dtype: spec_value.estimate_peak_memory(
                shapes, dtype, context=estimate_context
            ),
        )

    decision = _preflight()
    # A refusal for a persistent-worker runner often means an idle warm
    # worker holds weights that would fit if released. Evict the least
    # recently used idle worker once and ask again.
    if decision.kind == "refuse" and spec_value.supports_persistent_worker:
        from ciliascope.runtime.persistent.worker import (
            get_default_manager,
        )

        if get_default_manager().evict_lru_idle() is not None:
            decision = _preflight()
    if decision.kind == "refuse":
        return _refused_before_launch(
            runner_id=runner_id,
            device_info=device_info,
            decision=decision,
            parent_message=(
                f"preflight_refused: estimate={decision.estimate_bytes} bytes, "
                f"available={decision.available_bytes} bytes"
            ),
        )

    if isinstance(inputs, _ArrayInferenceInputs) and image_arrays is None:
        image_arrays = tuple(np.asarray(image) for image in inputs.images)
        for index, array in enumerate(image_arrays):
            if tuple(array.shape) != image_shapes[index]:
                raise ValueError(
                    f"input {index} has shape {tuple(array.shape)} after "
                    f"materialization; expected {image_shapes[index]}"
                )

    resolved_log_root = _default_log_root() if log_root is None else Path(log_root)

    if spec_value.supports_persistent_worker:
        if isinstance(inputs, _ArrayInferenceInputs):
            return _route_through_persistent_manager(
                runner_id=runner_id,
                spec=spec_value,
                images=image_arrays,
                image_paths=None,
                image_channels=None,
                pixel_size_um=pixel_size,
                device_info=device_info,
                preflight_decision=decision,
                request_kwargs=runner_kwargs_payload,
                extra_env=extra_env,
                log_root=resolved_log_root,
                cancel_event=cancel_event,
                expected_shape=expected_shape,
                cilium_length_bounds=cilium_length_bounds,
            )
        # The paths and per-input channel selectors travel through the
        # request protocol; the child decodes pixels itself, so the parent
        # never holds full pixel arrays. The manager writes labels into a
        # per-request run directory, copied to ``output_labels_path`` when
        # the caller named one.
        response = _route_through_persistent_manager(
            runner_id=runner_id,
            spec=spec_value,
            images=None,
            image_paths=tuple(path.resolve() for path in inputs.paths),
            image_channels=inputs.channels,
            pixel_size_um=pixel_size,
            device_info=device_info,
            preflight_decision=decision,
            request_kwargs=runner_kwargs_payload,
            extra_env=extra_env,
            log_root=resolved_log_root,
            cancel_event=cancel_event,
            expected_shape=expected_shape,
            cilium_length_bounds=cilium_length_bounds,
        )
        if (
            inputs.output_labels_path is not None
            and response.failure_report is None
            and response.output_labels_path is not None
        ):
            destination = inputs.output_labels_path
            if any(_paths_refer_to_same_file(path, destination) for path in inputs.paths):
                raise ValueError("output_labels_path must not point at an input image")
            try:
                shutil.copyfile(response.output_labels_path, destination)
            except OSError as exc:
                # The child wrote its labels, but copying them to the
                # caller's path failed (disk full, permission). That lands
                # as a failure report like every other failure mode rather
                # than as an escaping OSError.
                report = classify_inference_failure(
                    runner_label=runner_display_name(runner_id),
                    process_status="failed",
                    timed_out=False,
                    exit_code=0,
                    elapsed_seconds=response.elapsed_seconds,
                    child_payload=None,
                    parent_message=(
                        "could not copy persistent worker labels to "
                        f"output_labels_path: {exc}"
                    ),
                )
                return SupervisedInferenceResult(
                    runner_id=runner_id,
                    device_info=device_info,
                    preflight=decision,
                    prediction=None,
                    source_model_id=None,
                    elapsed_seconds=response.elapsed_seconds,
                    failure_report=report,
                    run_dir=response.run_dir,
                    summary_path=response.summary_path,
                    output_labels_path=None,
                )
            # The prediction and cascade are carried across rather than
            # re-read: the routing call above already applied the cilium
            # detection bounds to them, and re-reading the sidecar here
            # would hand back detections the bound removed.
            response = replace(response, output_labels_path=destination)
        return response

    if isinstance(inputs, _PathInferenceInputs):
        input_paths = inputs.paths
        input_channels = inputs.channels
        if any(channel is not None for channel in input_channels) and any(
            channel is None for channel in input_channels
        ):
            raise ValueError("input_channels cannot mix None with channel indexes")
    run_dir = _new_run_dir(resolved_log_root, f"inference-{_safe_token(runner_id)}")
    child_result_path = run_dir / "child_result.yaml"
    if isinstance(inputs, _PathInferenceInputs):
        output_path = (
            run_dir / "labels.ome.tif"
            if inputs.output_labels_path is None
            else inputs.output_labels_path
        )
        if any(_paths_refer_to_same_file(path, output_path) for path in input_paths):
            raise ValueError("output_labels_path must not point at an input image")
    else:
        assert image_arrays is not None
        input_paths = tuple(
            run_dir / f"input_image_{idx}.ome.tif" for idx in range(len(image_arrays))
        )
        input_channels = tuple(None for _path in input_paths)
        output_path = run_dir / "labels.ome.tif"
    output_state_before_launch = _path_write_state(output_path)
    runner_kwargs_path: Path | None = None
    if runner_kwargs_payload:
        runner_kwargs_path = run_dir / "runner_kwargs.yaml"
        write_yaml(runner_kwargs_path, runner_kwargs_payload)
    if isinstance(inputs, _ArrayInferenceInputs):
        assert image_arrays is not None
        for path, array in zip(input_paths, image_arrays, strict=True):
            write_ome_tiff(path, array, pixel_size_um=pixel_size)
    command = [
        str(sys.executable if python_executable is None else python_executable),
        "-m",
        "ciliascope.runtime.child_process_worker",
        "--kind",
        "inference",
        "--runner-id",
        runner_id,
        "--output-labels",
        str(output_path),
        "--pixel-size-um",
        repr(pixel_size),
        "--result-yaml",
        str(child_result_path),
    ]
    for path in input_paths:
        command.extend(["--input-image", str(path)])
    for channel in input_channels:
        if channel is not None:
            command.extend(["--input-channel", str(int(channel))])
    if runner_kwargs_path is not None:
        command.extend(["--runner-kwargs-yaml", str(runner_kwargs_path)])
    env = _child_env_with_caller_overlay(device_info, extra_env)
    cpu_rate_percent, cgroup_wrap_record = cpu_rate_percent_from_env(env)
    command, cgroup_wrap_record = wrap_with_cpu_quota(
        command,
        cpu_rate_percent=cpu_rate_percent,
        unit_name_token=f"inference-{_safe_token(runner_id)}",
        base_record=cgroup_wrap_record,
    )
    cancel_state = {"cancelled": False}
    try:
        process_result = run_supervised_process(
            command,
            timeout_seconds=MAX_INFERENCE_RUN_SECONDS,
            log_root=run_dir,
            run_name=run_dir.name,
            run_dir=run_dir,
            env=env,
            cancel_event=cancel_event,
            cancel_state=cancel_state,
            extra_summary_fields={
                "preflight": {
                    "kind": decision.kind,
                    "estimate_bytes": decision.estimate_bytes,
                    "available_bytes": decision.available_bytes,
                    "user_message": decision.user_message,
                },
                "device": {"kind": device_info.kind, "label": device_info.label},
                "cgroup_quota_wrap": cgroup_wrap_record,
                "input_paths": [str(path) for path in input_paths],
                "input_channels": [
                    None if channel is None else int(channel)
                    for channel in input_channels
                ],
                "runner_kwargs_path": (
                    None if runner_kwargs_path is None else str(runner_kwargs_path)
                ),
            },
        )
    except SupervisedInferenceError as exc:
        parent_message: str | None
        if cancel_state.get("cancelled"):
            parent_message = "user_cancelled"
        else:
            parent_message = _parent_message_from_supervised_error(exc)
        report = annotate_supervised_inference_failure(
            exc.result,
            child_result_path=child_result_path,
            runner_label=runner_display_name(runner_id),
            parent_message=parent_message,
        )
        return SupervisedInferenceResult(
            runner_id=runner_id,
            device_info=device_info,
            preflight=decision,
            prediction=None,
            source_model_id=None,
            elapsed_seconds=exc.result.elapsed_seconds,
            failure_report=report,
            run_dir=run_dir,
            summary_path=exc.result.summary_path,
            output_labels_path=None,
        )

    try:
        child_result = _complete_inference_result(
            process_result,
            child_result_path=child_result_path,
            output_labels_path=output_path,
            output_state_before_launch=output_state_before_launch,
            expected_shape=expected_shape,
            expected_kind="inference",
            expected_runner_id=runner_id,
        )
    except SupervisedInferenceError as exc:
        report = annotate_supervised_inference_failure(
            exc.result,
            child_result_path=child_result_path,
            runner_label=runner_display_name(runner_id),
            parent_message=_parent_message_from_supervised_error(exc),
        )
        return SupervisedInferenceResult(
            runner_id=runner_id,
            device_info=device_info,
            preflight=decision,
            prediction=None,
            source_model_id=None,
            elapsed_seconds=exc.result.elapsed_seconds,
            failure_report=report,
            run_dir=run_dir,
            summary_path=exc.result.summary_path,
            output_labels_path=None,
        )
    return _finalize_result(
        SupervisedInferenceResult(
            runner_id=runner_id,
            device_info=device_info,
            preflight=decision,
            prediction=child_result.labels,
            source_model_id=child_result.source_model_id,
            elapsed_seconds=child_result.elapsed_seconds,
            failure_report=None,
            run_dir=child_result.run_dir,
            summary_path=child_result.summary_path,
            output_labels_path=child_result.output_labels_path,
            result_sidecar_path=child_result.result_sidecar_path,
            warning_messages=tuple(child_result.warning_messages),
        ),
        pixel_size_um=pixel_size,
        cilium_length_bounds=cilium_length_bounds,
    )


def _route_through_persistent_manager(
    *,
    runner_id: str,
    spec: InferenceRunnerSpec,
    images: tuple[np.ndarray, ...] | None,
    image_paths: tuple[Path, ...] | None,
    image_channels: tuple[int | None, ...] | None,
    pixel_size_um: float,
    device_info: DeviceInfo,
    preflight_decision: PreflightDecision,
    request_kwargs: Mapping[str, Any],
    extra_env: Mapping[str, str] | None,
    log_root: Path,
    cancel_event: threading.Event | None,
    cilium_length_bounds: CiliumLengthBounds,
    expected_shape: tuple[int, ...] | None = None,
) -> SupervisedInferenceResult:
    """Dispatch a preflight-approved array or path request through the persistent worker
    manager under ``MAX_INFERENCE_RUN_SECONDS`` and finalize the result.
    """

    worker_model_key = derive_worker_model_key(
        spec=spec, extra_env=extra_env, request_kwargs=request_kwargs
    )
    manager_request = PersistentInferenceRequest(
        runner_id=runner_id,
        worker_model_key=worker_model_key,
        spec=spec,
        images=images,
        image_paths=image_paths,
        image_channels=image_channels,
        pixel_size_um=pixel_size_um,
        device_info=device_info,
        request_kwargs=dict(request_kwargs),
        extra_env=dict(extra_env) if extra_env else None,
        log_root=log_root,
        timeout_seconds=MAX_INFERENCE_RUN_SECONDS,
        cancel_event=cancel_event,
        expected_shape=expected_shape,
    )
    response = dispatch_persistent_inference(manager_request)
    return _finalize_result(
        SupervisedInferenceResult(
            runner_id=runner_id,
            device_info=device_info,
            preflight=preflight_decision,
            prediction=response.prediction,
            source_model_id=response.source_model_id,
            elapsed_seconds=response.elapsed_seconds,
            failure_report=response.failure_report,
            run_dir=response.run_dir,
            summary_path=response.summary_path,
            output_labels_path=response.output_labels_path,
            result_sidecar_path=response.result_sidecar_path,
            warning_messages=response.warning_messages,
            worker_cold_start=response.worker_cold_start,
        ),
        pixel_size_um=pixel_size_um,
        cilium_length_bounds=cilium_length_bounds,
    )


def _tiff_input_facts(path: Path, *, channel: int | None) -> tuple[tuple[int, ...], np.dtype]:
    from ciliascope.io.source.image_planes import ImagePlaneSource, image_plane_facts

    return image_plane_facts(ImagePlaneSource(path, channel))


def _array_input_facts(image: object) -> tuple[tuple[int, ...], np.dtype] | None:
    raw_shape = getattr(image, "shape", None)
    raw_dtype = getattr(image, "dtype", None)
    if raw_shape is None or raw_dtype is None:
        return None
    try:
        shape = tuple(int(dim) for dim in raw_shape)
        dtype = np.dtype(raw_dtype)
    except (TypeError, ValueError):
        return None
    return shape, dtype


def _paths_refer_to_same_file(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except OSError:
        return False


_ACTIVE_INFERENCE_HANDLES: weakref.WeakSet[SupervisedInferenceHandle] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _atexit_cancel_active_handles() -> None:
    """``atexit`` hook that cancels all active async inference handles and waits up to 5
    s total for cleanup.
    """

    for handle in list(_ACTIVE_INFERENCE_HANDLES):
        try:
            handle.cancel()
        except Exception:
            continue
    deadline = time.monotonic() + 5.0
    for handle in list(_ACTIVE_INFERENCE_HANDLES):
        remaining = max(0.0, deadline - time.monotonic())
        try:
            handle.wait(timeout=remaining)
        except Exception:
            continue


class SupervisedInferenceHandle:
    """Cancellable handle for ``run_supervised_inference_async``, registered for
    ``atexit`` cancellation.
    """

    def __init__(self, thread: threading.Thread, cancel_event: threading.Event,
                 result_box: dict[str, SupervisedInferenceResult | BaseException]) -> None:
        self._thread = thread
        self._cancel_event = cancel_event
        self._result_box = result_box
        _ACTIVE_INFERENCE_HANDLES.add(self)

    def cancel(self) -> None:
        """Ask the run to stop; a run still in flight ends with a cancelled failure report."""
        self._cancel_event.set()

    def wait(self, *, timeout: float | None = None) -> SupervisedInferenceResult:
        """Block up to ``timeout`` seconds for the run and return its
        ``SupervisedInferenceResult``, re-raising worker exceptions.

        On timeout, sets cancellation and waits ``_TERMINATE_GRACE_SECONDS +
        _KILL_GRACE_SECONDS`` before raising ``TimeoutError`` if the worker thread is
        still alive.
        """
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            # The worker thread is still running. Drive the cancel path so
            # no child process leaks: setting the event makes the next
            # cancel poll of the one-shot or persistent route stop the
            # child and return a cancelled result. Then re-join briefly to
            # collect that result; if the child still does not close, raise
            # so the caller can decide what to do.
            self._cancel_event.set()
            self._thread.join(timeout=_KILL_GRACE_SECONDS + _TERMINATE_GRACE_SECONDS)
            if self._thread.is_alive():
                raise TimeoutError("supervised inference did not complete in time")
        if "error" in self._result_box:
            raise cast(BaseException, self._result_box["error"])
        return cast(SupervisedInferenceResult, self._result_box["result"])


def run_supervised_inference_async(
    *,
    runner_id: str,
    images: tuple[np.ndarray, ...],
    pixel_size_um: float,
    log_root: str | Path | None = None,
    python_executable: str | Path | None = None,
    spec: InferenceRunnerSpec | None = None,
    extra_env: Mapping[str, str] | None = None,
    runner_kwargs: Mapping[str, object] | None = None,
    object_count_hint: int | None = None,
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> SupervisedInferenceHandle:
    """Launch ``run_supervised_inference`` on a daemon thread and return a cancellable
    ``SupervisedInferenceHandle``. Registers a single ``atexit`` hook on first call
    to cancel in-flight handles before interpreter exit. Exceptions raised by the run
    propagate from ``handle.wait()``.
    """

    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_cancel_active_handles)
        _ATEXIT_REGISTERED = True

    cancel_event = threading.Event()
    result_box: dict[str, SupervisedInferenceResult | BaseException] = {}

    def _worker() -> None:
        try:
            result_box["result"] = run_supervised_inference(
                runner_id=runner_id,
                images=images,
                pixel_size_um=pixel_size_um,
                log_root=log_root,
                python_executable=python_executable,
                spec=spec,
                cancel_event=cancel_event,
                extra_env=extra_env,
                runner_kwargs=runner_kwargs,
                object_count_hint=object_count_hint,
                cilium_length_bounds=cilium_length_bounds,
            )
        except Exception as exc:
            result_box["error"] = exc

    thread = threading.Thread(
        target=_worker, name=f"supervised-inference-{runner_id}", daemon=True
    )
    thread.start()
    return SupervisedInferenceHandle(thread, cancel_event, result_box)


def _default_log_root() -> Path:
    configured = os.environ.get(INFERENCE_LOG_DIR_ENV_VAR)
    if configured:
        return Path(configured)
    return Path.home() / ".ciliascope" / "inference_runs"


def _validated_runner_kwargs(
    runner_kwargs: Mapping[str, object] | None,
) -> dict[str, object]:
    payload = dict(runner_kwargs or {})
    for key in payload:
        key_text = str(key)
        if key_text in RUNNER_KWARGS_RESERVED_KEYS:
            raise ValueError(
                f"runner_kwargs key {key_text!r} collides with a harness-owned "
                "runner argument"
            )
    return payload


__all__ = [
    "SupervisedInferenceHandle",
    "run_supervised_inference",
    "run_supervised_inference_async",
    "run_supervised_inference_from_paths",
]
