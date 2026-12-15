"""Result and error records for supervised child processes and inference runs.

Validates finished one-shot child outputs via ``accept_child_success`` and writes
classified failure reports (including cgroup-wrapper failures) into ``summary.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.runtime.child_result import ChildResultRejected, accept_child_success
from ciliascope.runtime.runner_contract import runner_display_name
from ciliascope.runtime.safety_policy import (
    DeviceInfo,
    InferenceFailureReport,
    PreflightDecision,
    classify_inference_failure,
)

if TYPE_CHECKING:
    from ciliascope.inference.base_side_result import PredictedBaseSide
    from ciliascope.inference.conditioned_cascade_result import ConditionedCascadeResult


@dataclass(frozen=True)
class SupervisedProcessResult:
    """Parent-side record of one supervised process: ``status``
    (``"succeeded"``/``"failed"``/``"timeout"``/``"cancelled"``), ``exit_code``,
    log/summary paths, timeout/cleanup flags, ``elapsed_seconds`` (s), and
    ``command``.
    """

    status: str
    exit_code: int
    stdout_log_path: Path
    stderr_log_path: Path
    summary_path: Path
    timed_out: bool
    terminated: bool
    killed: bool
    elapsed_seconds: float
    command: tuple[str, ...]
    still_running_after_cleanup: bool = False


@dataclass(frozen=True)
class ChildInferenceResult:
    """Completed child inference result read back by the parent process."""

    labels: np.ndarray
    source_model_id: str
    device_label: str
    warning_messages: tuple[str, ...]
    elapsed_seconds: float
    stdout_log_path: Path
    stderr_log_path: Path
    summary_path: Path
    child_result_path: Path
    output_labels_path: Path
    run_dir: Path
    result_sidecar_path: Path | None = None


class SupervisedInferenceError(RuntimeError):
    """A supervised inference child failed, timed out, or returned bad output."""

    def __init__(self, message: str, *, result: SupervisedProcessResult) -> None:
        super().__init__(f"{message} See {result.summary_path}.")
        self.result = result


@dataclass(frozen=True)
class SupervisedInferenceResult:
    """Outcome of one supervised inference run carrying ``preflight`` plus either
    ``prediction`` or ``failure_report``.

    ``run_dir`` and ``summary_path`` are ``None`` when refused before launch. Carries
    parsed ``cascade`` or ``base_side`` sidecar payloads,
    ``nucleus_stray_pieces_dropped``, ``cilium_length_bounds``, and
    ``worker_cold_start`` (``None`` for one-shot runs).
    """

    runner_id: str
    device_info: DeviceInfo
    preflight: PreflightDecision
    prediction: np.ndarray | None
    source_model_id: str | None
    elapsed_seconds: float
    failure_report: InferenceFailureReport | None
    run_dir: Path | None
    summary_path: Path | None
    output_labels_path: Path | None
    result_sidecar_path: Path | None = None
    warning_messages: tuple[str, ...] = ()
    cascade: ConditionedCascadeResult | None = None
    base_side: PredictedBaseSide | None = None
    """The predicted base point of each cilium, from a network whose base head
    was trained; ``None`` for every other run. Keyed by the labels in
    ``prediction``, and renumbered with them by the detection bounds."""
    nucleus_stray_pieces_dropped: int = 0
    """How many stray pieces of nucleus labels this run's labelling lost.

    A piece far smaller than the nucleus whose label it shares is removed
    from a nucleus runner's labels before they are returned; its pixels
    are not in ``prediction``. A caller that reports the run says how
    many were removed. Zero for a cilium run.
    """
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    """What the cilium detection bounds removed from this run's labelling.

    Populated for every run whose runner declares that it segments cilia,
    cascade or not, so a caller building a package records the bound the
    field was predicted under. ``None`` for a nucleus run, and for a cilium
    run by a runner that declares no object, which is the absence of a
    record, not a pass that dropped nothing.
    """
    worker_cold_start: bool | None = None
    """Whether this run paid a persistent worker's spawn and model load.

    ``True`` when the dispatch spawned the warm worker (first request to
    a model key, or first after an eviction), ``False`` when a warm
    worker served it, and ``None`` for runs that never went through the
    persistent path, since the one-shot harness pays a fresh spawn every
    time, so a boolean there would state nothing.
    """


def _path_write_state(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def annotate_supervised_inference_failure(
    result: SupervisedProcessResult,
    *,
    child_result_path: Path | None = None,
    runner_label: str,
    parent_message: str | None = None,
) -> InferenceFailureReport:
    """Classify a failed supervised run and merge the report, status, and child
    provenance fields into ``summary.yaml``.

    Detects ``systemd-run`` CPU-quota wrapper failures when ``parent_message`` is
    ``None`` and no child result was written.
    """

    child_payload: dict[str, Any] | None = None
    if child_result_path is not None and child_result_path.exists():
        try:
            loaded = read_yaml(child_result_path)
        except Exception:
            loaded = None
        if isinstance(loaded, dict):
            child_payload = loaded
    try:
        summary_payload = read_yaml(result.summary_path)
    except Exception:
        summary_payload = _process_payload(result)
    if not isinstance(summary_payload, dict):
        summary_payload = _process_payload(result)
    if parent_message is None:
        parent_message = _parent_cgroup_wrapper_failure_message(
            result,
            summary_payload=summary_payload,
            child_payload=child_payload,
            child_result_path=child_result_path,
        )
    stderr_excerpt = _read_stderr_excerpt(result.stderr_log_path)
    report = classify_inference_failure(
        runner_label=runner_label,
        process_status=result.status,
        timed_out=result.timed_out,
        exit_code=result.exit_code,
        elapsed_seconds=result.elapsed_seconds,
        child_payload=child_payload,
        parent_message=parent_message,
        stderr_excerpt=stderr_excerpt,
        stderr_log_path=str(result.stderr_log_path),
    )
    summary_payload.update(report.to_summary_fields())
    if result.status == "succeeded":
        summary_payload["status"] = "failed"
    else:
        summary_payload["status"] = result.status
    if child_result_path is not None:
        summary_payload["child_result_path"] = str(child_result_path)
    _copy_child_provenance_fields(summary_payload, child_payload)
    write_yaml(result.summary_path, summary_payload)
    return report


def _complete_inference_result(
    process_result: SupervisedProcessResult,
    *,
    child_result_path: Path,
    output_labels_path: Path,
    output_state_before_launch: tuple[int, int] | None = None,
    expected_shape: tuple[int, ...],
    expected_kind: str,
    expected_runner_id: str,
) -> ChildInferenceResult:
    """Validate a one-shot child's ``child_result.yaml`` and labels OME-TIFF via
    ``accept_child_success``, update ``summary.yaml``, and return
    ``ChildInferenceResult``.

    Rejects unchanged ``output_labels_path`` (matching
    ``output_state_before_launch``) as stale and raises ``SupervisedInferenceError``
    after writing a classified failure summary.
    """

    runner_label = runner_display_name(expected_runner_id)

    def reject(parent_message: str) -> NoReturn:
        _raise_classified_inference_error(
            process_result,
            child_result_path=child_result_path,
            runner_label=runner_label,
            parent_message=parent_message,
        )

    if not child_result_path.exists():
        reject("supervised child did not write its result YAML")
    try:
        child_payload = read_yaml(child_result_path)
    except Exception as exc:
        reject(f"supervised child result YAML was invalid: {exc}")
    if child_payload.get("status") != "succeeded":
        reject("supervised child reported failed inference")
    if (
        output_state_before_launch is not None
        and _path_write_state(output_labels_path) == output_state_before_launch
    ):
        reject("supervised child did not rewrite output_labels_path")
    try:
        accepted = accept_child_success(
            child_payload,
            child_result_path=child_result_path,
            output_labels_path=output_labels_path,
            expected_kind=expected_kind,
            expected_runner_id=expected_runner_id,
            expected_shape=expected_shape,
        )
    except ChildResultRejected as exc:
        reject(str(exc))
    result = ChildInferenceResult(
        labels=accepted.labels,
        source_model_id=accepted.source_model_id,
        device_label=accepted.device_label,
        warning_messages=accepted.warning_messages,
        elapsed_seconds=accepted.elapsed_seconds,
        stdout_log_path=process_result.stdout_log_path,
        stderr_log_path=process_result.stderr_log_path,
        summary_path=process_result.summary_path,
        child_result_path=child_result_path,
        output_labels_path=output_labels_path,
        run_dir=process_result.summary_path.parent,
        result_sidecar_path=accepted.result_sidecar_path,
    )
    try:
        existing_summary = read_yaml(process_result.summary_path)
    except Exception:
        existing_summary = _process_payload(process_result)
    if not isinstance(existing_summary, dict):
        existing_summary = _process_payload(process_result)
    summary_payload = dict(existing_summary)
    summary_payload.update(_process_payload(process_result))
    summary_payload.update(
        {
            "kind": expected_kind,
            "runner_id": expected_runner_id,
            "source_model_id": accepted.source_model_id,
            "device_label": accepted.device_label,
            "warning_messages": list(accepted.warning_messages),
            "child_result_path": str(child_result_path),
            "output_labels_path": str(output_labels_path),
            "child_elapsed_seconds": accepted.elapsed_seconds,
        }
    )
    if accepted.result_sidecar_path is not None:
        summary_payload["result_sidecar_path"] = str(accepted.result_sidecar_path)
    _copy_child_provenance_fields(summary_payload, child_payload)
    write_yaml(process_result.summary_path, summary_payload)
    return result


def _raise_classified_inference_error(
    process_result: SupervisedProcessResult,
    *,
    child_result_path: Path,
    runner_label: str,
    parent_message: str,
) -> NoReturn:
    report = annotate_supervised_inference_failure(
        process_result,
        child_result_path=child_result_path,
        runner_label=runner_label,
        parent_message=parent_message,
    )
    raise SupervisedInferenceError(
        report.user_message,
        result=process_result,
    )


def _parent_message_from_supervised_error(exc: SupervisedInferenceError) -> str | None:
    cause = exc.__cause__
    if cause is not None:
        return _exception_summary(cause)
    try:
        summary_payload = read_yaml(exc.result.summary_path)
    except Exception:
        return None
    if not isinstance(summary_payload, dict):
        return None
    detail = summary_payload.get("detail_message")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return None


def _parent_cgroup_wrapper_failure_message(
    result: SupervisedProcessResult,
    *,
    summary_payload: dict[str, Any],
    child_payload: dict[str, Any] | None,
    child_result_path: Path | None,
) -> str | None:
    if child_payload is not None:
        return None
    if child_result_path is not None and child_result_path.exists():
        return None
    wrap = summary_payload.get("cgroup_quota_wrap")
    if not isinstance(wrap, dict) or wrap.get("applied") is not True:
        return None
    command = summary_payload.get("command")
    command_parts = (
        tuple(str(part) for part in command)
        if isinstance(command, (list, tuple))
        else result.command
    )
    if not command_parts or Path(command_parts[0]).name != "systemd-run":
        return None
    stderr = ""
    try:
        stderr = result.stderr_log_path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    message = (
        "CPU containment cgroup wrapper failed before the child wrote its "
        "result YAML"
    )
    if stderr:
        return f"{message}: {stderr}"
    return message


def _exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    if message:
        return f"{type(exc).__name__}: {message}"
    return type(exc).__name__


_STDERR_EXCERPT_BYTES = 8192


def _read_stderr_excerpt(stderr_log_path: Path) -> str | None:
    try:
        with open(stderr_log_path, "rb") as handle:
            data = handle.read(_STDERR_EXCERPT_BYTES)
    except OSError:
        return None
    if not data:
        return None
    return data.decode("utf-8", errors="replace")


def _process_payload(result: SupervisedProcessResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "terminated": result.terminated,
        "killed": result.killed,
        "still_running_after_cleanup": result.still_running_after_cleanup,
        "elapsed_seconds": result.elapsed_seconds,
        "stdout_log_path": str(result.stdout_log_path),
        "stderr_log_path": str(result.stderr_log_path),
        "summary_path": str(result.summary_path),
        "command": list(result.command),
    }


def _copy_child_provenance_fields(
    parent_payload: dict[str, Any],
    child_payload: dict[str, Any] | None,
) -> None:
    if child_payload is None:
        return
    cpu_containment = child_payload.get("cpu_containment")
    if isinstance(cpu_containment, dict):
        parent_payload["cpu_containment"] = cpu_containment
    for field_name in (
        "training_commit_sha",
        "training_data_manifest_sha256",
    ):
        value = child_payload.get(field_name)
        if isinstance(value, str) and value.strip():
            parent_payload[field_name] = value.strip()
    inference_runtime = child_payload.get("inference_runtime")
    if (
        isinstance(inference_runtime, dict)
        and inference_runtime
        and all(
            isinstance(key, str) and isinstance(value, str) and value
            for key, value in inference_runtime.items()
        )
    ):
        parent_payload["inference_runtime"] = dict(inference_runtime)


__all__ = [
    "ChildInferenceResult",
    "SupervisedInferenceError",
    "SupervisedInferenceResult",
    "SupervisedProcessResult",
    "annotate_supervised_inference_failure",
]
