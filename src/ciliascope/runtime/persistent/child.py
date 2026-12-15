"""Long-lived supervised inference child process (``python -m
ciliascope.runtime.persistent.child``).

Applies CPU containment, verifies supervision proof, starts the heartbeat monitor,
caches one runner per ``(runner_id, worker_model_key)``, and reads request-directory
paths from stdin until EOF, writing labels and ``child_result.yaml`` per request.
"""

from __future__ import annotations

import os
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.runtime.persistent.protocol import (
    CANCEL_FILE_NAME,
    CHILD_RESULT_FILE_NAME,
    LABELS_FILE_NAME,
    REQUEST_FILE_NAME,
)
from ciliascope.runtime.cpu_containment import (
    ContainmentVerificationError,
    cap_torch_threads_from_env,
)
from ciliascope.runtime.runner_metadata import runner_source_model_id
from ciliascope.runtime.cellpose_stage_diagnostics import (
    CELLPOSE_STAGE_STATUS_FILE_NAME,
    CELLPOSE_STAGE_STATUS_PATH_ENV_VAR,
    record_cellpose_stage,
    runner_uses_cellpose_stage_status,
)
from ciliascope.runtime.child_process_worker import (
    RUNNER_KWARGS_RESERVED_KEYS,
    _import_registration_modules,
    _read_input_image,
    apply_containment_from_env,
    env_requests_accelerator,
    resolve_inference_device,
)
from ciliascope.runtime.child_result import runner_lineage_fields, write_inference_outputs
from ciliascope.runtime.runtime_safety import (
    has_supervised_parent_proof,
    mark_persistent_supervised_child_context,
)

# A child serves one ``(runner_id, worker_model_key)`` pair, so this holds at
# most one runner. Keying on the pair means a request naming a different
# model builds a new runner rather than reusing the wrong one.
_RUNNER_CACHE: dict[tuple[str, str], object] = {}


__all__ = [
    "CANCEL_FILE_NAME",
    "CHILD_RESULT_FILE_NAME",
    "LABELS_FILE_NAME",
    "REQUEST_FILE_NAME",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    """Persistent child entry point. Returns 0 on graceful EOF."""

    del argv
    if sys.platform.startswith("win"):
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    containment_record = apply_containment_from_env()
    if (
        containment_record is not None
        and containment_record.get("verified") is False
    ):
        sys.stderr.write(
            "persistent inference child aborting: CPU containment requested "
            "by parent did not apply or verify\n"
        )
        return 1

    if containment_record is None and not env_requests_accelerator():
        sys.stderr.write(
            "persistent inference child requires CPU containment from parent\n"
        )
        return 1

    if not has_supervised_parent_proof(consume=False):
        sys.stderr.write(
            "persistent inference child requires a parent-minted supervision "
            "proof\n"
        )
        return 1

    try:
        mark_persistent_supervised_child_context(containment_record)
    except RuntimeError as exc:
        sys.stderr.write(f"persistent inference child startup failed: {exc}\n")
        return 1

    if containment_record is not None:
        # Size PyTorch's intra-op and inter-op pools from the containment
        # spec before any runner is built; a later torch.set_num_threads
        # would otherwise replace the OpenMP cap, and the inter-op pool has
        # no environment variable.
        try:
            cap_torch_threads_from_env()
        except ContainmentVerificationError as exc:
            sys.stderr.write(f"persistent inference child aborting: {exc}\n")
            return 1

    _import_registration_modules()

    return _request_loop(containment_record)


def _request_loop(containment_record: dict[str, Any] | None) -> int:
    """Read request-directory paths line by line from stdin until EOF or interrupt,
    returning 0.
    """

    while True:
        try:
            raw_line = sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            return 0
        if not raw_line:
            return 0
        run_dir_text = raw_line.strip()
        if not run_dir_text:
            continue
        run_dir = Path(run_dir_text)
        try:
            _process_one_request(run_dir, containment_record)
        except Exception:
            traceback.print_exc(file=sys.stderr)


def _process_one_request(
    run_dir: Path,
    containment_record: dict[str, Any] | None,
) -> None:
    request_path = run_dir / REQUEST_FILE_NAME
    if not request_path.is_file():
        sys.stderr.write(
            f"persistent inference child: missing request at {request_path}\n"
        )
        return

    started = time.monotonic()
    request: Mapping[str, Any]
    try:
        loaded = read_yaml(request_path)
    except Exception as exc:
        _write_failure(
            run_dir,
            runner_id=None,
            request=None,
            elapsed_seconds=max(0.0, time.monotonic() - started),
            exception=exc,
            containment_record=containment_record,
            message=f"could not read {REQUEST_FILE_NAME}: {exc}",
        )
        return
    if not isinstance(loaded, dict):
        _write_failure(
            run_dir,
            runner_id=None,
            request=None,
            elapsed_seconds=max(0.0, time.monotonic() - started),
            exception=ValueError("request.yaml must contain a YAML mapping"),
            containment_record=containment_record,
            message="request.yaml must contain a YAML mapping",
        )
        return
    request = loaded

    runner_id = str(request.get("runner_id", "")).strip()
    worker_model_key = str(request.get("worker_model_key", "")).strip()
    if not runner_id or not worker_model_key:
        _write_failure(
            run_dir,
            runner_id=runner_id or None,
            request=request,
            elapsed_seconds=max(0.0, time.monotonic() - started),
            exception=ValueError("request.yaml missing runner_id or worker_model_key"),
            containment_record=containment_record,
            message="request.yaml missing runner_id or worker_model_key",
        )
        return
    _configure_stage_status_for_request(run_dir, runner_id)
    record_cellpose_stage(
        "child_started",
        detail={"runner_id": runner_id, "worker_model_key": worker_model_key},
    )

    cancel_relative = request.get("cancel_path")
    cancel_path: Path | None = None
    if isinstance(cancel_relative, str) and cancel_relative.strip():
        cancel_path = run_dir / cancel_relative.strip()

    try:
        from ciliascope.runtime.runner_contract import (
            get_inference_runner,
            runner_unavailable_reasons,
            spec_accepts_input_arity,
            spec_input_arity_error,
        )

        spec = get_inference_runner(runner_id)
        unavailable_reasons = runner_unavailable_reasons(spec)
        if unavailable_reasons:
            raise RuntimeError(" ".join(unavailable_reasons))
        if not spec.supports_persistent_worker:
            raise RuntimeError(
                f"runner {runner_id!r} does not declare "
                "supports_persistent_worker; route through the one-shot "
                "harness instead"
            )

        cache_key = (runner_id, worker_model_key)
        runner = _RUNNER_CACHE.get(cache_key)
        if runner is None:
            record_cellpose_stage("runner_construct_begin")
            runner = spec.factory()
            _RUNNER_CACHE[cache_key] = runner
            record_cellpose_stage("runner_construct_end")
        else:
            record_cellpose_stage("runner_reuse")

        pixel_size_um = float(request.get("pixel_size_um"))
        request_kwargs = request.get("request_kwargs") or {}
        if not isinstance(request_kwargs, dict):
            raise ValueError("request_kwargs must be a YAML mapping")
        reserved = sorted(
            str(key)
            for key in request_kwargs
            if str(key) in RUNNER_KWARGS_RESERVED_KEYS
        )
        if reserved:
            raise ValueError(
                "request_kwargs contains harness-owned runner argument(s): "
                + ", ".join(reserved)
            )

        input_paths = _resolved_image_paths(run_dir, request)
        input_channels = _resolved_input_channels(request, len(input_paths))
        if not spec_accepts_input_arity(spec, len(input_paths)):
            raise ValueError(
                spec_input_arity_error(runner_id, spec, len(input_paths), noun="input image(s)")
            )
        images = tuple(
            _read_input_image(path, channel=channel)
            for path, channel in zip(input_paths, input_channels, strict=True)
        )

        run_kwargs: dict[str, Any] = {"pixel_size_um": pixel_size_um}
        run_kwargs.update(request_kwargs)
        if spec.supports_cooperative_cancel and cancel_path is not None:
            run_kwargs["cancel_check"] = _build_cancel_check(cancel_path)

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                record_cellpose_stage("runner_run_begin")
                labels = runner.run(*images, **run_kwargs)
                record_cellpose_stage("runner_run_end")
            except _CooperativeCancellation:
                _write_cancelled(
                    run_dir,
                    runner_id=runner_id,
                    request=request,
                    elapsed_seconds=max(0.0, time.monotonic() - started),
                    containment_record=containment_record,
                )
                return

        warning_messages = tuple(str(item.message) for item in captured)
        _write_success(
            run_dir,
            request=request,
            runner=runner,
            spec_runner_id=runner_id,
            labels=labels,
            pixel_size_um=pixel_size_um,
            warning_messages=warning_messages,
            elapsed_seconds=max(0.0, time.monotonic() - started),
            containment_record=containment_record,
        )
    except Exception as exc:
        _write_failure(
            run_dir,
            runner_id=runner_id,
            request=request,
            elapsed_seconds=max(0.0, time.monotonic() - started),
            exception=exc,
            containment_record=containment_record,
        )


# ---------------------------------------------------------------------------
# Cancel wiring
# ---------------------------------------------------------------------------


class _CooperativeCancellation(BaseException):
    """Internal escape used when a runner observes the cancel sentinel."""


def _build_cancel_check(cancel_path: Path) -> Callable[[], bool]:
    def _check() -> bool:
        if cancel_path.exists():
            raise _CooperativeCancellation()
        return False

    return _check


def _configure_stage_status_for_request(run_dir: Path, runner_id: str) -> None:
    if runner_uses_cellpose_stage_status(runner_id):
        os.environ[CELLPOSE_STAGE_STATUS_PATH_ENV_VAR] = str(
            run_dir / CELLPOSE_STAGE_STATUS_FILE_NAME
        )
    else:
        os.environ.pop(CELLPOSE_STAGE_STATUS_PATH_ENV_VAR, None)


# ---------------------------------------------------------------------------
# Result writers
# ---------------------------------------------------------------------------


def _write_success(
    run_dir: Path,
    *,
    request: Mapping[str, Any],
    runner: object,
    spec_runner_id: str,
    labels: object,
    pixel_size_um: float,
    warning_messages: tuple[str, ...],
    elapsed_seconds: float,
    containment_record: dict[str, Any] | None,
) -> None:
    output_text = request.get("output_labels_path")
    if not isinstance(output_text, str) or not output_text.strip():
        raise ValueError("request.yaml must include output_labels_path")
    output_fields = write_inference_outputs(
        labels,
        output_labels=run_dir / output_text.strip(),
        pixel_size_um=pixel_size_um,
        source="persistent inference",
        stage=(
            record_cellpose_stage
            if runner_uses_cellpose_stage_status(spec_runner_id)
            else None
        ),
    )
    payload: dict[str, Any] = {
        "status": "succeeded",
        "kind": "inference",
        "runner_id": spec_runner_id,
        "request_id": request.get("request_id"),
        "worker_model_key": request.get("worker_model_key"),
        "source_model_id": runner_source_model_id(runner),
        "device_label": resolve_inference_device(),
        "warning_messages": list(warning_messages),
        "elapsed_seconds": elapsed_seconds,
        "output_labels_path": output_fields["output_labels_path"],
    }
    if containment_record is not None:
        payload["cpu_containment"] = containment_record
    payload.update(runner_lineage_fields(runner))
    if "result_sidecar_path" in output_fields:
        payload["result_sidecar_path"] = output_fields["result_sidecar_path"]
    _write_result_yaml(_resolved_result_path(run_dir, request), payload)


def _write_failure(
    run_dir: Path,
    *,
    runner_id: str | None,
    request: Mapping[str, Any] | None,
    elapsed_seconds: float,
    exception: BaseException,
    containment_record: dict[str, Any] | None,
    message: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "status": "failed",
        "kind": "inference",
        "runner_id": runner_id or "",
        "elapsed_seconds": elapsed_seconds,
        "exception_type": type(exception).__name__,
        "message": message if message is not None else str(exception),
        "traceback": "".join(
            traceback.format_exception(type(exception), exception, exception.__traceback__)
        ),
    }
    if request is not None:
        payload["request_id"] = request.get("request_id")
        payload["worker_model_key"] = request.get("worker_model_key")
    if containment_record is not None:
        payload["cpu_containment"] = containment_record
    _write_result_yaml(
        _resolved_result_path(run_dir, request),
        payload,
    )


def _write_cancelled(
    run_dir: Path,
    *,
    runner_id: str,
    request: Mapping[str, Any],
    elapsed_seconds: float,
    containment_record: dict[str, Any] | None,
) -> None:
    payload: dict[str, Any] = {
        "status": "cancelled",
        "kind": "inference",
        "runner_id": runner_id,
        "request_id": request.get("request_id"),
        "worker_model_key": request.get("worker_model_key"),
        "elapsed_seconds": elapsed_seconds,
    }
    if containment_record is not None:
        payload["cpu_containment"] = containment_record
    _write_result_yaml(_resolved_result_path(run_dir, request), payload)


def _resolved_result_path(
    run_dir: Path,
    request: Mapping[str, Any] | None,
) -> Path:
    if request is not None:
        text = request.get("result_yaml_path")
        if isinstance(text, str) and text.strip():
            return run_dir / text.strip()
    return run_dir / CHILD_RESULT_FILE_NAME


def _resolved_image_paths(
    run_dir: Path,
    request: Mapping[str, Any],
) -> tuple[Path, ...]:
    raw = request.get("input_image_paths")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("request.yaml must list at least one input_image_paths entry")
    # Absolute entries name the caller's own image files; relative entries
    # name OME-TIFFs the parent wrote into the request directory from
    # in-memory arrays.
    absolute = bool(request.get("input_image_paths_are_absolute", False))
    paths: list[Path] = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("input_image_paths entries must be non-empty strings")
        candidate = Path(entry.strip())
        if absolute:
            if not candidate.is_absolute():
                raise ValueError(
                    "input_image_paths must be absolute when "
                    "input_image_paths_are_absolute is set"
                )
            paths.append(candidate)
        else:
            paths.append(run_dir / candidate)
    return tuple(paths)


def _resolved_input_channels(
    request: Mapping[str, Any],
    expected_count: int,
) -> tuple[int | None, ...]:
    raw = request.get("input_channels")
    if raw is None:
        return tuple(None for _ in range(expected_count))
    if not isinstance(raw, (list, tuple)):
        raise ValueError("input_channels must be a list when provided")
    if len(raw) != expected_count:
        raise ValueError("input_channels must match input_image_paths length")
    channels: list[int | None] = []
    for entry in raw:
        if entry is None:
            channels.append(None)
        else:
            channels.append(int(entry))
    return tuple(channels)


def _write_result_yaml(target: Path, payload: dict[str, Any]) -> None:
    """Write a result record; ``write_yaml`` replaces the file atomically."""

    target.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(target, payload)


if __name__ == "__main__":
    raise SystemExit(main())
