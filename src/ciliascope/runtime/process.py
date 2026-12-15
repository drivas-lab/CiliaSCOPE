"""Supervised child-process launcher with silence-budget timeouts, cancellation,
process-tree cleanup, and optional Linux ``systemd-run`` CPU quotas.

Always writes ``stdout.txt``, ``stderr.txt``, and ``summary.yaml`` into the run
directory.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.io.atomic import atomic_write_text
from ciliascope.io.yaml_files import write_yaml
from ciliascope.runtime.child_env import (
    INFERENCE_DEVICE_ENV_VAR,
    child_env_with_current_source_root,
    strip_model_selection_env,
)
from ciliascope.runtime.cpu_containment import (
    CPU_CONTAINMENT_ENV_VAR,
    spec_by_name,
    user_systemd_session_available,
)
from ciliascope.runtime.identifier_tokens import safe_token
from ciliascope.runtime.process_tree import (
    popen_process_tree_kwargs,
    terminate_process_tree,
)
from ciliascope.runtime.results import (
    SupervisedInferenceError,
    SupervisedProcessResult,
    _exception_summary,
    _process_payload,
)
from ciliascope.runtime.safety_policy import DeviceInfo
from ciliascope.runtime.supervision_proof import install_supervision_proof

TIMEOUT_EXIT_CODE = 3
LAUNCH_FAILURE_EXIT_CODE = 127
_TERMINATE_GRACE_SECONDS = 10.0
_KILL_GRACE_SECONDS = 5.0


def child_env_for_inference(
    device: DeviceInfo,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Pin the child device and strip inherited model choices before applying overrides.
    On CPU, default to desktop_friendly only when containment is unset. Remove the
    inherited CPU setting for accelerators.
    """

    env = child_env_with_current_source_root(os.environ.copy())
    env[INFERENCE_DEVICE_ENV_VAR] = device.label
    if device.kind == "cpu":
        if CPU_CONTAINMENT_ENV_VAR not in env:
            env[CPU_CONTAINMENT_ENV_VAR] = "desktop_friendly"
    else:
        env.pop(CPU_CONTAINMENT_ENV_VAR, None)
    strip_model_selection_env(env)
    if extra_env:
        for key, value in extra_env.items():
            env[key] = value
    return env


# How much of a failed child's stderr its error message carries.
_STDERR_TAIL_LINES = 20
# Linux poll() takes its timeout as a signed 32-bit count of milliseconds, so a
# single wait cannot exceed about 24.8 days; longer budgets wait in slices.
_LONGEST_SINGLE_WAIT_SECONDS = 24 * 3600.0


def _communicate_within(process: subprocess.Popen, timeout: float) -> tuple[Any, Any]:
    """``process.communicate`` with a timeout of any length; output is kept across slices."""

    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            return process.communicate(timeout=max(0.0, min(remaining, _LONGEST_SINGLE_WAIT_SECONDS)))
        except subprocess.TimeoutExpired:
            if remaining <= _LONGEST_SINGLE_WAIT_SECONDS:
                raise


def run_supervised_process(
    command: list[str] | tuple[str, ...],
    *,
    timeout_seconds: float,
    log_root: str | Path,
    run_name: str,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    run_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
    cancel_state: dict[str, bool] | None = None,
    extra_summary_fields: dict[str, Any] | None = None,
    activity_probe: Callable[[], float | None] | None = None,
    max_total_seconds: float | None = None,
) -> SupervisedProcessResult:
    """Launch a supervised process tree. Activity extends the silence budget up to the
    total time limit. Cancellation, timeout, launch failure and nonzero exits raise
    SupervisedInferenceError. On cancellation the caller can inspect cancel_state.
    """

    timeout = float(timeout_seconds)
    if not np.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds!r}")
    if max_total_seconds is not None:
        # The ceiling bounds the whole run, extensions included, so a
        # silence budget larger than it is just the ceiling. Clamping
        # here keeps every branch below, and the summary, reading one
        # number.
        timeout = min(timeout, float(max_total_seconds))
    command_tuple = tuple(str(part) for part in command)
    if not command_tuple:
        raise ValueError("command must not be empty")
    if env is None:
        env = os.environ.copy()
    else:
        env = dict(env)
    active_run_dir = (
        Path(run_dir)
        if run_dir is not None
        else _new_run_dir(Path(log_root), _safe_token(run_name))
    )
    active_run_dir.mkdir(parents=True, exist_ok=True)
    # The child arms its own watchdog from the deadline it is handed. When the
    # parent extends the deadline on each sign of life, that deadline is the
    # ceiling; the silence budget would stop a steadily working child one
    # budget after launch.
    child_deadline_seconds = (
        float(max_total_seconds)
        if activity_probe is not None and max_total_seconds is not None
        else timeout
    )
    proof_server = install_supervision_proof(
        env,
        active_run_dir,
        timeout_seconds=child_deadline_seconds,
    )
    stdout_log = active_run_dir / "stdout.txt"
    stderr_log = active_run_dir / "stderr.txt"
    summary_path = active_run_dir / "summary.yaml"
    started = time.monotonic()
    timed_out = False
    terminated = False
    killed = False
    still_running_after_cleanup = False

    try:
        process = subprocess.Popen(
            list(command_tuple),
            cwd=None if cwd is None else str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **popen_process_tree_kwargs(),
        )
    except OSError as exc:
        proof_server.stop()
        stderr = _exception_summary(exc)
        atomic_write_text(stdout_log, "", encoding="utf-8")
        atomic_write_text(stderr_log, stderr, encoding="utf-8")
        elapsed = max(0.0, time.monotonic() - started)
        result = SupervisedProcessResult(
            status="failed",
            exit_code=LAUNCH_FAILURE_EXIT_CODE,
            stdout_log_path=stdout_log,
            stderr_log_path=stderr_log,
            summary_path=summary_path,
            timed_out=False,
            terminated=False,
            killed=False,
            still_running_after_cleanup=False,
            elapsed_seconds=elapsed,
            command=command_tuple,
        )
        summary_payload = _process_payload(result)
        summary_payload["timeout_seconds"] = timeout
        summary_payload["launch_error"] = stderr
        if extra_summary_fields:
            summary_payload.update(extra_summary_fields)
        write_yaml(summary_path, summary_payload)
        raise SupervisedInferenceError(
            "supervised child process failed to start",
            result=result,
        ) from exc
    cancelled = False
    progress_extended_seconds = 0.0
    absolute_deadline = (
        None if max_total_seconds is None else started + float(max_total_seconds)
    )
    try:
        if cancel_event is not None or activity_probe is not None:
            (
                stdout,
                stderr,
                timed_out,
                terminated,
                killed,
                still_running_after_cleanup,
                cancelled,
                progress_extended_seconds,
            ) = _communicate_with_cancel(
                process,
                timeout_seconds=timeout,
                cancel_event=cancel_event or threading.Event(),
                activity_probe=activity_probe,
                absolute_deadline=absolute_deadline,
            )
        else:
            try:
                stdout, stderr = _communicate_within(process, timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                cleanup = terminate_process_tree(
                    process,
                    terminate_grace_seconds=_TERMINATE_GRACE_SECONDS,
                    kill_grace_seconds=_KILL_GRACE_SECONDS,
                )
                terminated = cleanup.terminated
                killed = cleanup.killed
                still_running_after_cleanup = cleanup.still_running
                try:
                    stdout, stderr = process.communicate(timeout=_KILL_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    killed = True
                    still_running_after_cleanup = True
                    stdout = ""
                    stderr = "process did not close after timeout cleanup"
    finally:
        proof_server.stop()
    if cancel_state is not None:
        cancel_state["cancelled"] = cancelled

    stdout = _coerce_text(stdout)
    stderr = _coerce_text(stderr)
    atomic_write_text(stdout_log, stdout, encoding="utf-8")
    atomic_write_text(stderr_log, stderr, encoding="utf-8")
    elapsed = max(0.0, time.monotonic() - started)
    exit_code = TIMEOUT_EXIT_CODE if timed_out else int(process.returncode or 0)
    if cancelled:
        status = "cancelled"
    elif timed_out:
        status = "timeout"
    elif exit_code == 0:
        status = "succeeded"
    else:
        status = "failed"
    result = SupervisedProcessResult(
        status=status,
        exit_code=exit_code,
        stdout_log_path=stdout_log,
        stderr_log_path=stderr_log,
        summary_path=summary_path,
        timed_out=timed_out,
        terminated=terminated,
        killed=killed,
        still_running_after_cleanup=still_running_after_cleanup,
        elapsed_seconds=elapsed,
        command=command_tuple,
    )
    summary_payload = _process_payload(result)
    summary_payload["timeout_seconds"] = timeout
    summary_payload["progress_extended_seconds"] = progress_extended_seconds
    if max_total_seconds is not None:
        summary_payload["max_total_seconds"] = float(max_total_seconds)
    if extra_summary_fields:
        summary_payload.update(extra_summary_fields)
    write_yaml(summary_path, summary_payload)
    if status != "succeeded":
        message = f"supervised child process {status}"
        if status == "failed":
            # The child's own last words name the cause; its log may sit in a
            # folder the caller cleans up, so they travel with the error.
            tail = [line for line in stderr.splitlines() if line.strip()][-_STDERR_TAIL_LINES:]
            if tail:
                message += "; its stderr ends:\n" + "\n".join(tail) + "\n"
        raise SupervisedInferenceError(message, result=result)
    return result


def _communicate_with_cancel(
    process: subprocess.Popen,
    *,
    timeout_seconds: float,
    cancel_event: threading.Event,
    activity_probe: Callable[[], float | None] | None = None,
    absolute_deadline: float | None = None,
) -> tuple[str, str, bool, bool, bool, bool, bool, float]:
    """Wait for ``process`` while polling ``cancel_event`` and ``activity_probe``
    against a silence budget capped at ``absolute_deadline``.

    Terminates the process tree on cancel or timeout and returns ``(stdout, stderr,
    timed_out, terminated, killed, still_running_after_cleanup, cancelled,
    progress_extended_seconds)``.
    """

    started = time.monotonic()
    initial_deadline = started + timeout_seconds
    deadline = initial_deadline
    if absolute_deadline is not None:
        deadline = min(deadline, absolute_deadline)
    poll_interval = 0.1
    timed_out = False
    cancelled = False
    while True:
        if cancel_event.is_set():
            cancelled = True
            break
        if activity_probe is not None:
            seen_at = activity_probe()
            if seen_at is not None:
                extended = seen_at + timeout_seconds
                if absolute_deadline is not None:
                    extended = min(extended, absolute_deadline)
                deadline = max(deadline, extended)
        try:
            stdout, stderr = process.communicate(timeout=poll_interval)
            return (
                _coerce_text(stdout),
                _coerce_text(stderr),
                False,
                False,
                False,
                False,
                False,
                max(0.0, deadline - initial_deadline),
            )
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                timed_out = True
                break
            continue
    progress_extended_seconds = max(0.0, deadline - initial_deadline)
    cleanup = terminate_process_tree(
        process,
        terminate_grace_seconds=_TERMINATE_GRACE_SECONDS,
        kill_grace_seconds=_KILL_GRACE_SECONDS,
    )
    try:
        stdout, stderr = process.communicate(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        return (
            "",
            "process did not close after cleanup",
            timed_out,
            cleanup.terminated,
            True,
            True,
            cancelled,
            progress_extended_seconds,
        )
    return (
        _coerce_text(stdout),
        _coerce_text(stderr),
        timed_out,
        cleanup.terminated,
        cleanup.killed,
        cleanup.still_running,
        cancelled,
        progress_extended_seconds,
    )


def _new_run_dir(log_root: Path, run_name: str) -> Path:
    root = Path(log_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = root / f"{stamp}_{_safe_token(run_name)}"
    candidate = base
    suffix = 1
    while True:
        if candidate.exists():
            suffix += 1
            candidate = root / f"{base.name}_{suffix}"
            continue
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = root / f"{base.name}_{suffix}"


def _safe_token(value: str) -> str:
    return safe_token(value) or "run"


def wrap_with_cpu_quota(
    argv: list[str] | tuple[str, ...],
    *,
    cpu_rate_percent: int | None,
    unit_name_token: str,
    base_record: dict[str, object] | None = None,
) -> tuple[list[str], dict[str, object]]:
    """Prefix ``argv`` with ``systemd-run --user --scope --property=CPUQuota=<rate>%``
    on Linux when cgroups v2 and a user systemd bus are available. Returns
    ``(command, summary_record)``. If ``base_record`` is provided, returns ``argv``
    unwrapped with a copy of ``base_record``.
    """

    base_argv = [str(part) for part in argv]
    if base_record is not None:
        return base_argv, dict(base_record)
    if cpu_rate_percent is None:
        return base_argv, {
            "applied": False,
            "reason": "no containment spec registered for this runner",
        }
    if not sys.platform.startswith("linux"):
        return base_argv, {
            "applied": False,
            "reason": (
                "cgroup CPU quota only applies on Linux "
                f"(sys.platform={sys.platform!r})"
            ),
        }
    if shutil.which("systemd-run") is None:
        return base_argv, {
            "applied": False,
            "reason": "systemd-run not available on this Linux host",
        }
    if not Path("/sys/fs/cgroup/cgroup.controllers").exists():
        return base_argv, {
            "applied": False,
            "reason": "cgroups v2 not mounted at /sys/fs/cgroup",
        }
    if not user_systemd_session_available():
        return base_argv, {
            "applied": False,
            "reason": (
                "no user systemd session bus available "
                "(DBUS_SESSION_BUS_ADDRESS unset and XDG_RUNTIME_DIR/bus "
                "missing); systemd-run --user would fail at connect"
            ),
        }
    nonce = secrets.token_hex(4)
    unit = f"ciliascope-{unit_name_token}-{os.getpid()}-{nonce}"
    prefix = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--unit={unit}",
        f"--property=CPUQuota={int(cpu_rate_percent)}%",
        "--",
    ]
    return [*prefix, *base_argv], {
        "applied": True,
        "unit": unit,
        "cpu_rate_percent": int(cpu_rate_percent),
        "command_prefix": list(prefix),
    }


def cpu_rate_percent_from_env(
    env: Mapping[str, str],
) -> tuple[int | None, dict[str, object] | None]:
    """Read ``CILIASCOPE_CPU_CONTAINMENT`` from ``env`` and return ``(cpu_rate_percent,
    error_record)``.

    Returns ``(None, None)`` when unset/blank, ``(rate, None)`` for a known spec, or
    ``(None, record)`` with ``applied=False`` for an unknown name.
    """

    name = str(env.get(CPU_CONTAINMENT_ENV_VAR, "")).strip()
    if not name:
        return None, None
    try:
        return spec_by_name(name).cpu_rate_percent, None
    except ValueError as exc:
        return None, {
            "applied": False,
            "error": str(exc),
            "containment_spec_name": name,
        }


def _coerce_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


__all__ = [
    "LAUNCH_FAILURE_EXIT_CODE",
    "TIMEOUT_EXIT_CODE",
    "child_env_for_inference",
    "cpu_rate_percent_from_env",
    "run_supervised_process",
    "wrap_with_cpu_quota",
]
