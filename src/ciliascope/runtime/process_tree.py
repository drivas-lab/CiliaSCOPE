"""Small stdlib helpers for supervising subprocess trees."""

from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProcessTreeTermination:
    """Summary of a bounded subprocess-tree shutdown attempt."""

    terminated: bool
    killed: bool
    still_running: bool = False


def popen_process_tree_kwargs() -> dict[str, Any]:
    """Return Popen kwargs that make descendant cleanup tractable."""

    if os.name == "nt":
        creation_flag = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess,
            "CREATE_NO_WINDOW",
            0,
        )
        return {"creationflags": creation_flag} if creation_flag else {}
    return {"start_new_session": True}


def hidden_process_kwargs() -> dict[str, Any]:
    """Return subprocess kwargs that suppress console creation on Windows."""

    if os.name != "nt":
        return {}
    creation_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": creation_flag} if creation_flag else {}


def terminate_process_tree(
    process: subprocess.Popen,
    *,
    terminate_grace_seconds: float,
    kill_grace_seconds: float,
) -> ProcessTreeTermination:
    """Terminate a subprocess and its descendants after a safety timeout.

    A process that has already exited is left alone. On Windows the tree is
    killed at once with ``taskkill /T /F`` (``terminate_grace_seconds`` is
    not used), falling back to terminating then killing the process alone.
    On POSIX the descendants are listed first, then the child's process
    group and each descendant get SIGTERM; whatever is still running after
    ``terminate_grace_seconds`` gets SIGKILL. The record says whether a
    kill was needed and whether the child survived.
    """

    if _poll(process) is not None:
        return ProcessTreeTermination(terminated=False, killed=False)
    if os.name == "nt":
        return _terminate_windows_tree(
            process,
            kill_grace_seconds=kill_grace_seconds,
        )
    return _terminate_posix_tree(
        process,
        terminate_grace_seconds=terminate_grace_seconds,
        kill_grace_seconds=kill_grace_seconds,
    )


def _terminate_windows_tree(
    process: subprocess.Popen,
    *,
    kill_grace_seconds: float,
) -> ProcessTreeTermination:
    pid = getattr(process, "pid", None)
    if pid is not None:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(1.0, float(kill_grace_seconds)),
                **hidden_process_kwargs(),
            )
            _wait_no_raise(process, kill_grace_seconds)
            return ProcessTreeTermination(
                terminated=True,
                killed=True,
                still_running=_poll(process) is None,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    killed = _terminate_process_only(
        process,
        kill_grace_seconds=kill_grace_seconds,
    )
    return ProcessTreeTermination(
        terminated=True,
        killed=killed,
        still_running=_poll(process) is None,
    )


def _terminate_posix_tree(
    process: subprocess.Popen,
    *,
    terminate_grace_seconds: float,
    kill_grace_seconds: float,
) -> ProcessTreeTermination:
    pid = getattr(process, "pid", None)
    if pid is None:
        killed = _terminate_process_only(
            process,
            kill_grace_seconds=kill_grace_seconds,
        )
        return ProcessTreeTermination(
            terminated=True,
            killed=killed,
            still_running=_poll(process) is None,
        )
    terminated = True
    killed = False
    # A supervised child may itself supervise children in sessions of their
    # own (a training runner and the nnU-Net trainer under it), which a signal
    # to this child's process group does not reach. They are listed before the
    # child dies, since an orphan is no longer anyone's descendant.
    descendants = _descendants(int(pid))
    try:
        os.killpg(int(pid), signal.SIGTERM)
    except OSError:
        _call_no_raise(process, "terminate")
    _signal_each(descendants, "terminate")
    try:
        process.wait(timeout=float(terminate_grace_seconds))
    except subprocess.TimeoutExpired:
        killed = True
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except OSError:
            _call_no_raise(process, "kill")
        _wait_no_raise(process, kill_grace_seconds)
    if _outlive(descendants, terminate_grace_seconds):
        killed = True
        _signal_each(descendants, "kill")
        _outlive(descendants, kill_grace_seconds)
    return ProcessTreeTermination(
        terminated=terminated,
        killed=killed,
        still_running=_poll(process) is None,
    )


def _descendants(pid: int) -> list:
    import psutil

    try:
        return psutil.Process(pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def _signal_each(processes: list, method_name: str) -> None:
    import psutil

    for each in processes:
        try:
            getattr(each, method_name)()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def _outlive(processes: list, timeout: float) -> list:
    """The processes still running after waiting up to ``timeout`` seconds for them."""

    import psutil

    if not processes:
        return []
    _, alive = psutil.wait_procs(processes, timeout=float(timeout))
    return alive


def _terminate_process_only(
    process: subprocess.Popen,
    *,
    kill_grace_seconds: float,
) -> bool:
    _call_no_raise(process, "terminate")
    try:
        process.wait(timeout=float(kill_grace_seconds))
        return False
    except (AttributeError, subprocess.TimeoutExpired):
        pass
    _call_no_raise(process, "kill")
    _wait_no_raise(process, kill_grace_seconds)
    return True


def _wait_no_raise(process: subprocess.Popen, timeout: float) -> None:
    try:
        process.wait(timeout=float(timeout))
    except (AttributeError, subprocess.TimeoutExpired, OSError):
        return


def _call_no_raise(process: subprocess.Popen, method_name: str) -> None:
    method = getattr(process, method_name, None)
    if method is None:
        return
    try:
        method()
    except OSError:
        return


def _poll(process: subprocess.Popen) -> int | None:
    poll = getattr(process, "poll", None)
    if poll is not None:
        try:
            return poll()
        except OSError:
            return getattr(process, "returncode", None)
    return getattr(process, "returncode", None)
