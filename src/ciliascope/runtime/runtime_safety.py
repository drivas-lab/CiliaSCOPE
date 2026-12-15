"""In-process supervision proof verification, deadline/heartbeat exit monitors, and
fail-closed guards for heavy child runtimes.
"""

from __future__ import annotations

import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

SUPERVISED_CHILD_ENV_VAR = "CILIASCOPE_SUPERVISED_INFERENCE_CHILD"
SUPERVISION_DEADLINE_MONOTONIC_ENV_VAR = "CILIASCOPE_SUPERVISION_DEADLINE_MONOTONIC"
SUPERVISION_HANDSHAKE_HOST_ENV_VAR = "CILIASCOPE_SUPERVISION_HANDSHAKE_HOST"
SUPERVISION_HANDSHAKE_PORT_ENV_VAR = "CILIASCOPE_SUPERVISION_HANDSHAKE_PORT"
SUPERVISION_PARENT_PID_ENV_VAR = "CILIASCOPE_SUPERVISION_PARENT_PID"
SUPERVISION_TOKEN_ENV_VAR = "CILIASCOPE_SUPERVISION_TOKEN"
SUPERVISION_TOKEN_PATH_ENV_VAR = "CILIASCOPE_SUPERVISION_TOKEN_PATH"
PERSISTENT_HEARTBEAT_PATH_ENV_VAR = "CILIASCOPE_PERSISTENT_HEARTBEAT_PATH"
PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR = (
    "CILIASCOPE_PERSISTENT_HEARTBEAT_STALE_SECONDS"
)

_MAX_SUPERVISION_TIMEOUT_SECONDS = 7200.0
MAX_SUPERVISION_TIMEOUT_SECONDS = _MAX_SUPERVISION_TIMEOUT_SECONDS
# The longest one inference request may run. Inference children report no
# progress while they work, so this is the whole limit of every request, on the
# one-shot child and the warm worker alike: a run that hangs is stopped here.
MAX_INFERENCE_RUN_SECONDS = 3600.0
# A training child legitimately runs for many hours (a from-scratch 50-epoch
# cilium fold is roughly six), so the tight inference ceiling above would reject
# its supervision deadline and abort it before the first step. Training children
# are bounded by the batch scheduler's walltime instead; this ceiling only has
# to exceed the longest real training run so the parent-set per-run timeout, not
# this sanity bound, is what limits the child.
_MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS = 604800.0
MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS = _MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS
_SELF_WATCHDOG_EXIT_CODE = 124
_HEARTBEAT_MONITOR_EXIT_CODE = 125
_DEFAULT_HEARTBEAT_STALE_SECONDS = 30.0
_DEFAULT_HEARTBEAT_POLL_INTERVAL_SECONDS = 1.0
_SUPERVISED_CONTEXT_MARKED = False
_CPU_CONTAINMENT_VERIFIED = False
_SELF_WATCHDOG_STARTED = False
_HEARTBEAT_MONITOR_STARTED = False


def has_supervised_parent_proof(
    env: Mapping[str, str] | None = None,
    *,
    consume: bool = False,
    max_timeout_seconds: float = _MAX_SUPERVISION_TIMEOUT_SECONDS,
) -> bool:
    """Validate parent-minted supervision proof (flag, bounded future deadline, live
    matching parent PID, token file, parent-owned TCP listener).

    With ``consume=True``, completes the ``OK`` handshake and deletes the token file
    so the proof is single-use.
    """

    active_env = os.environ if env is None else env
    if active_env.get(SUPERVISED_CHILD_ENV_VAR, "").strip() != "1":
        return False
    token = active_env.get(SUPERVISION_TOKEN_ENV_VAR, "").strip()
    token_path_text = active_env.get(SUPERVISION_TOKEN_PATH_ENV_VAR, "").strip()
    parent_pid_text = active_env.get(SUPERVISION_PARENT_PID_ENV_VAR, "").strip()
    deadline = _supervision_deadline_from_env(
        active_env, max_timeout_seconds=max_timeout_seconds
    )
    if not token or not token_path_text or not parent_pid_text:
        return False
    if deadline is None:
        return False
    try:
        parent_pid = int(parent_pid_text)
    except ValueError:
        return False
    if parent_pid <= 0 or parent_pid == os.getpid() or not _pid_is_alive(parent_pid):
        return False
    if not _parent_pid_matches_current_parent(parent_pid):
        return False
    token_path = Path(token_path_text)
    try:
        recorded_token = token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if not secrets.compare_digest(recorded_token, token):
        return False
    endpoint = _handshake_endpoint_from_env(active_env)
    if endpoint is None:
        return False
    host, port = endpoint
    if not _handshake_listener_owned_by_parent(host, port, parent_pid):
        return False
    if consume and not _complete_parent_handshake(active_env, token):
        return False
    if consume:
        try:
            token_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            return False
    return True


def mark_supervised_child_context(
    containment_record: dict[str, object] | None = None,
    *,
    max_timeout_seconds: float = _MAX_SUPERVISION_TIMEOUT_SECONDS,
) -> None:
    """Consume supervision proof, start the deadline watchdog (terminates descendants
    and exits with code 124), and mark verified CPU containment. Raises
    ``RuntimeError`` on invalid proof or deadline.
    """

    global _CPU_CONTAINMENT_VERIFIED, _SUPERVISED_CONTEXT_MARKED
    if not has_supervised_parent_proof(
        consume=True, max_timeout_seconds=max_timeout_seconds
    ):
        raise RuntimeError(
            "heavy inference requires a parent-minted supervision proof; "
            "launch it through the supervised parent so timeout and "
            "process-tree cleanup are owned outside the heavy runtime."
        )
    _start_self_watchdog_from_env(max_timeout_seconds=max_timeout_seconds)
    _SUPERVISED_CONTEXT_MARKED = True
    if _containment_record_is_verified(containment_record):
        _CPU_CONTAINMENT_VERIFIED = True


def mark_supervised_training_child_context(
    containment_record: dict[str, object] | None = None,
) -> None:
    """Mark a supervised training child context using
    ``MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS`` (7 days) instead of the inference
    ceiling.
    """

    mark_supervised_child_context(
        containment_record,
        max_timeout_seconds=_MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS,
    )


def require_supervised_runtime_context(
    surface: str,
    *,
    cpu_containment_required: bool,
) -> None:
    """Fail closed unless a heavy runtime is inside a marked child context."""

    if not _SUPERVISED_CONTEXT_MARKED:
        raise RuntimeError(
            f"{surface} requires the supervised parent; launch it through "
            "the parent harness so timeout and process-tree cleanup are "
            "owned outside the heavy runtime."
        )
    if cpu_containment_required and not _CPU_CONTAINMENT_VERIFIED:
        raise RuntimeError(
            f"{surface} requires verified CPU containment from the supervised "
            "parent before heavy inference can run."
        )


def require_requested_accelerator_runtime(
    device: str,
    *,
    surface: str,
    abort_reason: str,
) -> None:
    """Delegate to ``ciliascope.runtime.devices.require_requested_accelerator_runtime``
    to refuse unusable CUDA/MPS devices before heavy child work.
    """

    from ciliascope.runtime.devices import (
        require_requested_accelerator_runtime as _require_accelerator,
    )

    _require_accelerator(device, surface=surface, abort_reason=abort_reason)


def device_requires_cpu_containment(device_label: str) -> bool:
    """Whether a child running on ``device_label`` must run CPU-contained.

    Every label that does not request a CUDA or MPS accelerator is a CPU run.
    """

    from ciliascope.runtime.devices import requested_accelerator_kind

    return requested_accelerator_kind(device_label) is None


def admit_supervised_worker(*, surface: str, device_label: str) -> str | None:
    """Verify supervision proof, apply/verify CPU containment (or usable accelerator
    runtime), and mark child context, returning ``None`` on success or an error
    message to report before exiting.
    """

    from ciliascope.runtime.child_process_worker import (
        apply_containment_from_env,
    )

    if not has_supervised_parent_proof(consume=False):
        return (
            f"{surface} requires the supervised parent and a valid supervision "
            "proof; launch it through the supervised adapter so timeout and "
            "process-tree cleanup are owned outside the heavy runtime."
        )
    containment_record = apply_containment_from_env()
    if containment_record is None:
        if device_requires_cpu_containment(device_label):
            return (
                f"{surface} CPU run requires CPU containment; launch it through "
                "the supervised adapter parent."
            )
        mark_supervised_child_context(None)
        try:
            require_requested_accelerator_runtime(
                device_label,
                surface=surface,
                abort_reason="aborting before uncapped worker execution.",
            )
        except RuntimeError as exc:
            return str(exc)
        return None
    if containment_record.get("verified") is not False:
        mark_supervised_child_context(containment_record)
        return None
    return (
        f"CPU containment did not apply or verify; {surface} aborted before "
        "importing heavy runtimes."
    )


def require_supervised_worker_context(*, surface: str, device_label: str) -> None:
    """Fail closed unless called inside an admitted supervised worker context, requiring
    verified CPU containment for CPU device labels.
    """

    require_supervised_runtime_context(
        f"{surface} function",
        cpu_containment_required=device_requires_cpu_containment(device_label),
    )


def reset_supervised_child_context_for_tests() -> None:
    """Clear the marked runtime context between tests."""

    global _CPU_CONTAINMENT_VERIFIED, _SELF_WATCHDOG_STARTED, _SUPERVISED_CONTEXT_MARKED
    global _HEARTBEAT_MONITOR_STARTED
    _SUPERVISED_CONTEXT_MARKED = False
    _CPU_CONTAINMENT_VERIFIED = False
    _SELF_WATCHDOG_STARTED = False
    _HEARTBEAT_MONITOR_STARTED = False


def mark_persistent_supervised_child_context(
    containment_record: dict[str, object] | None = None,
) -> None:
    """Consume supervision proof, mark verified CPU containment, and start a daemon
    heartbeat monitor (exit code 125) for a persistent worker.

    Exits if the parent PID dies, parent PID changes, or the heartbeat file's mtime
    stays unchanged past ``CILIASCOPE_PERSISTENT_HEARTBEAT_STALE_SECONDS`` (default
    30 s) of awake polling. Raises ``RuntimeError`` on invalid proof or heartbeat
    config.
    """

    global _CPU_CONTAINMENT_VERIFIED, _SUPERVISED_CONTEXT_MARKED
    if not has_supervised_parent_proof(consume=True):
        raise RuntimeError(
            "persistent inference requires a parent-minted supervision "
            "proof; launch it through the supervised parent so timeout "
            "and process-tree cleanup are owned outside the heavy runtime."
        )
    _start_persistent_heartbeat_monitor_from_env()
    _SUPERVISED_CONTEXT_MARKED = True
    if _containment_record_is_verified(containment_record):
        _CPU_CONTAINMENT_VERIFIED = True


def _start_persistent_heartbeat_monitor_from_env() -> None:
    heartbeat_text = os.environ.get(
        PERSISTENT_HEARTBEAT_PATH_ENV_VAR, ""
    ).strip()
    if not heartbeat_text:
        raise RuntimeError(
            "persistent inference child requires "
            f"{PERSISTENT_HEARTBEAT_PATH_ENV_VAR} to point at the parent's "
            "heartbeat artifact."
        )
    parent_pid_text = os.environ.get(
        SUPERVISION_PARENT_PID_ENV_VAR, ""
    ).strip()
    try:
        parent_pid = int(parent_pid_text)
    except ValueError as exc:
        raise RuntimeError(
            f"invalid {SUPERVISION_PARENT_PID_ENV_VAR}={parent_pid_text!r}"
        ) from exc
    stale_text = os.environ.get(
        PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR, ""
    ).strip()
    if stale_text:
        try:
            stale_seconds = float(stale_text)
        except ValueError as exc:
            raise RuntimeError(
                f"invalid {PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR}="
                f"{stale_text!r}"
            ) from exc
    else:
        stale_seconds = _DEFAULT_HEARTBEAT_STALE_SECONDS
    if stale_seconds <= 0.0:
        raise RuntimeError(
            f"{PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR} must be positive"
        )
    _start_persistent_heartbeat_monitor(
        heartbeat_path=Path(heartbeat_text),
        parent_pid=parent_pid,
        stale_seconds=stale_seconds,
        poll_interval_seconds=_DEFAULT_HEARTBEAT_POLL_INTERVAL_SECONDS,
    )


def _start_persistent_heartbeat_monitor(
    *,
    heartbeat_path: Path,
    parent_pid: int,
    stale_seconds: float,
    poll_interval_seconds: float,
) -> None:
    global _HEARTBEAT_MONITOR_STARTED
    if _HEARTBEAT_MONITOR_STARTED:
        return
    _HEARTBEAT_MONITOR_STARTED = True
    thread = threading.Thread(
        target=_heartbeat_monitor_loop,
        args=(heartbeat_path, parent_pid, stale_seconds, poll_interval_seconds),
        name="ciliascope-persistent-heartbeat",
        daemon=True,
    )
    thread.start()


def _heartbeat_monitor_loop(
    heartbeat_path: Path,
    parent_pid: int,
    stale_seconds: float,
    poll_interval_seconds: float,
) -> None:
    watch = _HeartbeatWatch(heartbeat_path, stale_seconds, poll_interval_seconds)
    while True:
        if not _pid_is_alive(parent_pid):
            _exit_after_heartbeat_failure("parent process is no longer alive")
            return
        if not _parent_pid_matches_current_parent(parent_pid):
            _exit_after_heartbeat_failure(
                "current parent no longer matches the supervised parent"
            )
            return
        if watch.is_stale():
            _exit_after_heartbeat_failure(
                f"heartbeat at {heartbeat_path} is stale"
            )
            return
        time.sleep(poll_interval_seconds)


class _HeartbeatWatch:
    """Track heartbeat staleness by counting awake polls without mtime changes so system
    sleep does not trigger false expiry.
    """

    def __init__(
        self,
        heartbeat_path: Path,
        stale_seconds: float,
        poll_interval_seconds: float,
    ) -> None:
        self._heartbeat_path = heartbeat_path
        self._silent_polls_allowed = stale_seconds / poll_interval_seconds
        self._last_mtime_ns: int | None = None
        self._silent_polls = 0

    def is_stale(self) -> bool:
        try:
            mtime_ns = self._heartbeat_path.stat().st_mtime_ns
        except OSError:
            return True
        if mtime_ns == self._last_mtime_ns:
            self._silent_polls += 1
        else:
            self._last_mtime_ns = mtime_ns
            self._silent_polls = 0
        return self._silent_polls > self._silent_polls_allowed


def _exit_after_heartbeat_failure(reason: str) -> None:
    sys.stderr.write(f"persistent inference child exiting: {reason}\n")
    try:
        sys.stderr.flush()
    except Exception:
        pass
    _terminate_descendants_and_exit(_HEARTBEAT_MONITOR_EXIT_CODE)


def _supervision_deadline_from_env(
    active_env: Mapping[str, str],
    *,
    max_timeout_seconds: float = _MAX_SUPERVISION_TIMEOUT_SECONDS,
) -> float | None:
    raw_deadline = active_env.get(SUPERVISION_DEADLINE_MONOTONIC_ENV_VAR, "").strip()
    try:
        deadline = float(raw_deadline)
    except ValueError:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.0 or remaining > max_timeout_seconds:
        return None
    return deadline


def _start_self_watchdog_from_env(
    *,
    max_timeout_seconds: float = _MAX_SUPERVISION_TIMEOUT_SECONDS,
) -> None:
    deadline = _supervision_deadline_from_env(
        os.environ, max_timeout_seconds=max_timeout_seconds
    )
    if deadline is None:
        raise RuntimeError(
            "heavy inference requires a bounded supervision deadline from "
            "the parent before it can run."
        )
    _start_self_watchdog(deadline)


def _start_self_watchdog(deadline: float) -> None:
    global _SELF_WATCHDOG_STARTED
    if _SELF_WATCHDOG_STARTED:
        return
    _SELF_WATCHDOG_STARTED = True
    thread = threading.Thread(
        target=_watchdog_until_deadline,
        args=(deadline,),
        name="ciliascope-supervision-watchdog",
        daemon=True,
    )
    thread.start()


def _pid_is_alive(pid: int) -> bool:
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except Exception:
        if os.name == "nt":
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _parent_pid_matches_current_parent(parent_pid: int) -> bool:
    try:
        import psutil

        actual_parent = int(psutil.Process().ppid())
    except Exception:
        actual_parent = int(os.getppid())
    return actual_parent == int(parent_pid)


def _handshake_listener_owned_by_parent(host: str, port: int, parent_pid: int) -> bool:
    try:
        import psutil

        listen_status = getattr(psutil, "CONN_LISTEN", "LISTEN")
    except Exception:
        return False
    if sys.platform == "darwin":
        # macOS gates the global psutil net-connection view behind
        # elevated privileges, but same-user per-process inspection
        # remains available.
        try:
            process = psutil.Process(int(parent_pid))
            connections = process.net_connections(kind="tcp")
        except Exception:
            return False
    else:
        try:
            connections = psutil.net_connections(kind="tcp")
        except Exception:
            return False
    for conn in connections:
        if conn.status != listen_status:
            continue
        laddr = conn.laddr
        try:
            local_port = int(laddr.port)
        except AttributeError:
            try:
                local_port = int(laddr[1])
            except (IndexError, TypeError, ValueError):
                continue
        if local_port != int(port):
            continue
        if sys.platform != "darwin" and conn.pid != int(parent_pid):
            continue
        try:
            local_host = str(laddr.ip)
        except AttributeError:
            try:
                local_host = str(laddr[0])
            except (IndexError, TypeError):
                local_host = ""
        if host in {"127.0.0.1", "localhost"} and local_host in {
            "127.0.0.1",
            "0.0.0.0",
        }:
            return True
        if host == "::1" and local_host in {"::1", "::"}:
            return True
        if local_host == host:
            return True
    return False


def _handshake_endpoint_from_env(active_env: Mapping[str, str]) -> tuple[str, int] | None:
    host = active_env.get(SUPERVISION_HANDSHAKE_HOST_ENV_VAR, "").strip()
    port_text = active_env.get(SUPERVISION_HANDSHAKE_PORT_ENV_VAR, "").strip()
    if not host or not port_text:
        return None
    try:
        port = int(port_text)
    except ValueError:
        return None
    if port <= 0 or port > 65535:
        return None
    return host, port


_HANDSHAKE_SOCKET_TIMEOUT_SECONDS = 10.0


def _complete_parent_handshake(active_env: Mapping[str, str], token: str) -> bool:
    endpoint = _handshake_endpoint_from_env(active_env)
    if endpoint is None:
        return False
    host, port = endpoint
    try:
        with socket.create_connection(
            (host, port), timeout=_HANDSHAKE_SOCKET_TIMEOUT_SECONDS
        ) as conn:
            conn.settimeout(_HANDSHAKE_SOCKET_TIMEOUT_SECONDS)
            conn.sendall(token.encode("utf-8") + b"\n")
            response = conn.recv(16).strip()
    except OSError:
        return False
    return secrets.compare_digest(response, b"OK")


def _watchdog_until_deadline(deadline: float) -> None:
    remaining = max(0.0, deadline - time.monotonic())
    time.sleep(remaining)
    _terminate_descendants_and_exit(_SELF_WATCHDOG_EXIT_CODE)


def _terminate_descendants_and_exit(exit_code: int) -> None:
    """Terminate every descendant process, kill survivors after 2 s, then exit."""

    try:
        import psutil

        proc = psutil.Process()
        children = proc.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        _, alive = psutil.wait_procs(children, timeout=2.0)
        for child in alive:
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        pass
    os._exit(exit_code)


def _containment_record_is_verified(
    containment_record: dict[str, object] | None,
) -> bool:
    from ciliascope.runtime.cpu_containment import containment_record_matches_current_process

    return containment_record_matches_current_process(containment_record)
