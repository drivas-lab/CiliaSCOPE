"""Limit CPU use before importing NumPy or PyTorch in a child. Configure native thread
pools and platform-specific priority, affinity and quotas. PyTorch also needs its own
thread caps.
"""

from __future__ import annotations

import ctypes
import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

CPU_CONTAINMENT_ENV_VAR = "CILIASCOPE_CPU_CONTAINMENT"

JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4
_JOB_OBJECT_INFOCLASS_CPU_RATE_CONTROL = 15

QOS_CLASS_USER_INTERACTIVE = 0x21
QOS_CLASS_USER_INITIATED = 0x19
QOS_CLASS_DEFAULT = 0x15
QOS_CLASS_UTILITY = 0x11
QOS_CLASS_BACKGROUND = 0x09
QOS_CLASS_UNSPECIFIED = 0x00

_QOS_CLASS_NAMES: dict[int, str] = {
    QOS_CLASS_USER_INTERACTIVE: "USER_INTERACTIVE",
    QOS_CLASS_USER_INITIATED: "USER_INITIATED",
    QOS_CLASS_DEFAULT: "DEFAULT",
    QOS_CLASS_UTILITY: "UTILITY",
    QOS_CLASS_BACKGROUND: "BACKGROUND",
    QOS_CLASS_UNSPECIFIED: "UNSPECIFIED",
}


@dataclass(frozen=True)
class ContainmentSpec:
    """CPU thread limits, affinity, priority and percentage cap (1–100). On macOS use
    background priority up to 30% and utility above it.
    """

    intraop_threads: int = 4
    interop_threads: int = 2
    affinity_logical_cpus: int = 4
    cpu_rate_percent: int = 50
    lower_priority: bool = True

    def __post_init__(self) -> None:
        if self.intraop_threads < 1:
            raise ValueError("intraop_threads must be >= 1")
        if self.interop_threads < 1:
            raise ValueError("interop_threads must be >= 1")
        if self.affinity_logical_cpus < 1:
            raise ValueError("affinity_logical_cpus must be >= 1")
        if not 1 <= self.cpu_rate_percent <= 100:
            raise ValueError("cpu_rate_percent must be in [1, 100]")


def spec_by_name(name: str) -> ContainmentSpec:
    """Return the named ``ContainmentSpec`` (``"desktop_friendly"`` or
    ``"aggressive"``), raising ``ValueError`` otherwise.
    """

    if name == "desktop_friendly":
        return desktop_friendly()
    if name == "aggressive":
        return aggressive()
    raise ValueError(
        f"unknown CPU containment spec name {name!r}; "
        "expected 'desktop_friendly' or 'aggressive'"
    )


def desktop_friendly() -> ContainmentSpec:
    """Default workstation ``ContainmentSpec``: 4 intra-op threads, 2 inter-op threads,
    4 logical CPUs, 50% CPU rate cap, lowered priority.
    """

    return ContainmentSpec(
        intraop_threads=4,
        interop_threads=2,
        affinity_logical_cpus=4,
        cpu_rate_percent=50,
        lower_priority=True,
    )


def aggressive() -> ContainmentSpec:
    """Stricter cap for hosts where ``desktop_friendly`` still feels sluggish."""

    return ContainmentSpec(
        intraop_threads=2,
        interop_threads=1,
        affinity_logical_cpus=2,
        cpu_rate_percent=30,
        lower_priority=True,
    )


class ContainmentVerificationError(RuntimeError):
    """Raised when OS-level CPU containment or PyTorch thread capping fails to apply or
    verify.
    """


_REQUIRED_PRIMITIVES_BY_PLATFORM: dict[str, tuple[str, ...]] = {
    "win32": ("cpu_affinity", "priority", "job_object"),
    "darwin": ("qos_class", "priority"),
    "linux": ("cpu_affinity", "priority", "cgroup_quota"),
}


def _required_primitives_for_platform(platform: str) -> tuple[str, ...]:
    if platform.startswith("linux"):
        return _REQUIRED_PRIMITIVES_BY_PLATFORM["linux"]
    return _REQUIRED_PRIMITIVES_BY_PLATFORM.get(platform, ())


def _primitive_record_is_acceptable(record: object) -> tuple[bool, str | None]:
    if not isinstance(record, dict):
        return False, "record missing"
    if record.get("applied") is True:
        return True, None
    reason = record.get("reason")
    error = record.get("error")
    if isinstance(reason, str) and reason.strip() and not error:
        return True, None
    if error:
        return False, str(error)
    if reason:
        return False, str(reason)
    return False, "applied=False with no reason or error"


def apply_self_containment(spec: ContainmentSpec) -> dict[str, object]:
    """Apply thread env vars, CPU affinity, priority, and platform-specific rate/QoS
    controls before heavy imports, returning a status dict.

    Records unavailable/unpermitted primitives with ``applied=False`` and a
    ``reason`` or ``error``. Raises on Windows Job Object failure
    (``ContainmentVerificationError`` if already in a non-nesting Job Object).
    """

    applied: dict[str, object] = {
        "platform": sys.platform,
        "logical_cpu_count": os.cpu_count() or 1,
        "spec": {
            "intraop_threads": spec.intraop_threads,
            "interop_threads": spec.interop_threads,
            "affinity_logical_cpus": spec.affinity_logical_cpus,
            "cpu_rate_percent": spec.cpu_rate_percent,
            "lower_priority": spec.lower_priority,
        },
    }
    applied["env"] = _apply_thread_env_vars(spec)
    proc = psutil.Process()
    applied["cpu_affinity"] = _apply_affinity(proc, spec)
    if spec.lower_priority:
        applied["priority"] = _apply_priority(proc)
    else:
        applied["priority"] = {
            "applied": False,
            "reason": "lower_priority disabled by spec",
        }
    if sys.platform == "win32":
        applied["job_object"] = _attach_self_to_cpu_rate_limited_job(
            cpu_rate_percent=spec.cpu_rate_percent,
        )
    if sys.platform == "darwin":
        applied["qos_class"] = _apply_qos_class(spec)
    if sys.platform.startswith("linux"):
        applied["cgroup_quota"] = _read_cgroup_quota_record()
    return applied


def verify_self_containment(applied: dict[str, object]) -> dict[str, object]:
    """Read back OS containment state, validate platform-required primitives, and stamp
    the process containment token. Checks affinity, priority, macOS QoS, Linux cgroup
    quota (rounded to whole percent), platform match, and live Windows Job Object
    handle. It raises ``ContainmentVerificationError`` on any mismatch or missing
    required primitive.
    """

    proc = psutil.Process()
    record: dict[str, object] = {"verified": True, "checks": {}}

    affinity_record = applied.get("cpu_affinity")
    if isinstance(affinity_record, dict) and affinity_record.get("applied"):
        expected = sorted(int(cpu) for cpu in affinity_record.get("mask", ()))
        try:
            actual = sorted(int(cpu) for cpu in proc.cpu_affinity())
        except (AttributeError, psutil.AccessDenied, OSError) as exc:
            raise ContainmentVerificationError(
                f"could not read cpu_affinity to verify containment: {exc}"
            ) from exc
        record["checks"]["cpu_affinity"] = {
            "expected": expected,
            "actual": actual,
        }
        if expected and actual != expected:
            record["verified"] = False
            raise ContainmentVerificationError(
                f"cpu_affinity not enforced: expected {expected}, got {actual}"
            )

    priority_record = applied.get("priority")
    if isinstance(priority_record, dict) and priority_record.get("applied"):
        kind = priority_record.get("kind")
        try:
            actual_nice = proc.nice()
        except (psutil.AccessDenied, OSError) as exc:
            raise ContainmentVerificationError(
                f"could not read process priority to verify containment: {exc}"
            ) from exc
        # ``psutil.Process().nice()`` returns a Priority enum on Windows;
        # coerce to int so the verification record stays YAML-serializable.
        actual_nice_int = int(actual_nice)
        record["checks"]["priority"] = {
            "expected_kind": kind,
            "actual_nice": actual_nice_int,
        }
        if sys.platform == "win32" and kind == "BELOW_NORMAL_PRIORITY_CLASS":
            expected_int = int(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            record["checks"]["priority"]["expected_nice"] = expected_int
            if actual_nice_int != expected_int:
                record["verified"] = False
                raise ContainmentVerificationError(
                    f"priority not BELOW_NORMAL: actual nice={actual_nice_int}, "
                    f"expected {expected_int}"
                )
        elif kind == "nice":
            expected_value = priority_record.get("value")
            if isinstance(expected_value, int):
                record["checks"]["priority"]["expected_nice"] = expected_value
                if actual_nice_int < expected_value:
                    record["verified"] = False
                    raise ContainmentVerificationError(
                        "nice readback below recorded value: "
                        f"actual={actual_nice_int}, expected at least "
                        f"{expected_value}"
                    )

    job_record = applied.get("job_object")
    if isinstance(job_record, dict) and job_record.get("applied"):
        record["checks"]["job_object"] = {
            "trusted_from_apply": True,
            "cpu_rate_percent": job_record.get("cpu_rate_percent"),
            "control_flags_hex": job_record.get("control_flags_hex"),
        }

    qos_record = applied.get("qos_class")
    if isinstance(qos_record, dict) and qos_record.get("applied"):
        record["checks"]["qos_class"] = _verify_qos_class(qos_record)

    cgroup_record = applied.get("cgroup_quota")
    if isinstance(cgroup_record, dict) and cgroup_record.get("applied"):
        spec_record = applied.get("spec")
        expected_percent = (
            spec_record.get("cpu_rate_percent")
            if isinstance(spec_record, dict)
            else None
        )
        actual_percent = cgroup_record.get("percent")
        record["checks"]["cgroup_quota"] = {
            "scope": cgroup_record.get("scope"),
            "actual_percent": actual_percent,
            "expected_percent": expected_percent,
            "quota_us": cgroup_record.get("quota_us"),
            "period_us": cgroup_record.get("period_us"),
        }
        if (
            isinstance(expected_percent, (int, float))
            and isinstance(actual_percent, (int, float))
            and int(round(float(actual_percent)))
            != int(round(float(expected_percent)))
        ):
            record["verified"] = False
            raise ContainmentVerificationError(
                "cgroup_quota readback disagrees with spec: "
                f"expected {expected_percent}%, got {actual_percent}%"
            )

    platform_value = applied.get("platform")
    if not isinstance(platform_value, str):
        platform_value = sys.platform
    if platform_value != sys.platform:
        record["verified"] = False
        raise ContainmentVerificationError(
            "containment platform record does not match this process: "
            f"record={platform_value!r}, actual={sys.platform!r}"
        )
    required = _required_primitives_for_platform(platform_value)
    if required:
        record_status: dict[str, object] = {}
        first_failure: tuple[str, str] | None = None
        for primitive in required:
            primitive_record = applied.get(primitive)
            if (
                platform_value == "win32"
                and primitive == "job_object"
                and not (
                    isinstance(primitive_record, dict)
                    and primitive_record.get("applied") is True
                    and bool(_JOB_HANDLES)
                )
            ):
                ok = False
                detail = (
                    "Windows Job Object CPU rate cap must be applied; "
                    "a structural skip or missing live Job Object handle is "
                    "not safe for desktop responsiveness"
                )
            else:
                ok, detail = _primitive_record_is_acceptable(primitive_record)
            if ok:
                if (
                    isinstance(primitive_record, dict)
                    and primitive_record.get("applied") is True
                ):
                    record_status[primitive] = "applied"
                else:
                    record_status[primitive] = "structural_skip"
            else:
                record_status[primitive] = "missing_or_invalid"
                if first_failure is None:
                    first_failure = (primitive, detail or "missing record")
        record["required_primitives"] = record_status
        if first_failure is not None:
            record["verified"] = False
            primitive, detail = first_failure
            raise ContainmentVerificationError(
                f"required primitive {primitive!r} is not acceptably applied on "
                f"{platform_value}: {detail}. The apply pass must stamp either "
                "applied=True or applied=False with a structural 'reason' field "
                "for verified=True to be possible."
            )

    return _stamp_verification_record(record)


def cap_torch_threads(torch_module: object, spec: ContainmentSpec) -> None:
    """Set PyTorch intra-op and inter-op thread pools to ``spec`` counts.

    Raises ``ContainmentVerificationError`` if ``set_num_interop_threads`` fails and
    the active pool size differs from ``spec.interop_threads``.
    """

    torch_module.set_num_threads(spec.intraop_threads)
    try:
        torch_module.set_num_interop_threads(spec.interop_threads)
    except RuntimeError as exc:
        current = torch_module.get_num_interop_threads()
        if current != spec.interop_threads:
            raise ContainmentVerificationError(
                "PyTorch inter-op thread pool could not be capped at "
                f"{spec.interop_threads}: it already runs {current} threads "
                f"({exc})"
            ) from exc


def cap_torch_threads_from_env() -> ContainmentSpec | None:
    """Apply ``cap_torch_threads`` for ``CILIASCOPE_CPU_CONTAINMENT``, returning the
    spec or ``None`` (without importing torch) if unset.
    """

    name = os.environ.get(CPU_CONTAINMENT_ENV_VAR, "").strip()
    if not name:
        return None
    spec = spec_by_name(name)
    import torch

    cap_torch_threads(torch, spec)
    return spec


def _apply_thread_env_vars(spec: ContainmentSpec) -> dict[str, str]:
    env: dict[str, str] = {
        "TF_NUM_INTRAOP_THREADS": str(spec.intraop_threads),
        "TF_NUM_INTEROP_THREADS": str(spec.interop_threads),
        "OMP_NUM_THREADS": str(spec.intraop_threads),
        "MKL_NUM_THREADS": str(spec.intraop_threads),
    }
    for key, value in env.items():
        os.environ[key] = value
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    env["TF_CPP_MIN_LOG_LEVEL"] = os.environ["TF_CPP_MIN_LOG_LEVEL"]
    return env


def _apply_affinity(proc: psutil.Process, spec: ContainmentSpec) -> dict[str, object]:
    logical_count = os.cpu_count() or 1
    try:
        eligible = [int(cpu) for cpu in proc.cpu_affinity()]
    except AttributeError:
        return {
            "applied": False,
            "mask": [],
            "reason": "cpu_affinity unavailable on this platform",
        }
    except psutil.AccessDenied as exc:
        return {
            "applied": False,
            "mask": [],
            "reason": (
                f"cpu_affinity readback not permitted on this host "
                f"({type(exc).__name__}: {exc})"
            ),
        }
    except OSError as exc:
        return {
            "applied": False,
            "mask": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
    target_count = max(1, min(spec.affinity_logical_cpus, len(eligible), logical_count))
    mask = eligible[:target_count]
    try:
        proc.cpu_affinity(mask)
        return {"applied": True, "mask": mask}
    except AttributeError:
        return {
            "applied": False,
            "mask": mask,
            "reason": "cpu_affinity unavailable on this platform",
        }
    except psutil.AccessDenied as exc:
        return {
            "applied": False,
            "mask": mask,
            "reason": (
                f"cpu_affinity change not permitted on this host "
                f"({type(exc).__name__}: {exc})"
            ),
        }
    except OSError as exc:
        return {"applied": False, "mask": mask, "error": f"{type(exc).__name__}: {exc}"}


def _qos_class_for_spec(spec: ContainmentSpec) -> int:
    if spec.cpu_rate_percent <= 30:
        return QOS_CLASS_BACKGROUND
    return QOS_CLASS_UTILITY


def _apply_qos_class(spec: ContainmentSpec) -> dict[str, object]:
    qos_class = _qos_class_for_spec(spec)
    try:
        libpthread = ctypes.CDLL("libpthread.dylib")
    except OSError as exc:
        return {
            "applied": False,
            "qos_class": qos_class,
            "qos_class_name": _QOS_CLASS_NAMES.get(qos_class, "UNKNOWN"),
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        libpthread.pthread_set_qos_class_self_np.argtypes = [
            ctypes.c_uint,
            ctypes.c_int,
        ]
        libpthread.pthread_set_qos_class_self_np.restype = ctypes.c_int
    except AttributeError as exc:
        return {
            "applied": False,
            "qos_class": qos_class,
            "qos_class_name": _QOS_CLASS_NAMES.get(qos_class, "UNKNOWN"),
            "error": f"AttributeError: {exc}",
        }
    rc = int(libpthread.pthread_set_qos_class_self_np(qos_class, 0))
    if rc != 0:
        return {
            "applied": False,
            "qos_class": qos_class,
            "qos_class_name": _QOS_CLASS_NAMES.get(qos_class, "UNKNOWN"),
            "error": f"pthread_set_qos_class_self_np returned rc={rc}",
        }
    return {
        "applied": True,
        "qos_class": qos_class,
        "qos_class_name": _QOS_CLASS_NAMES.get(qos_class, "UNKNOWN"),
        "relative_priority": 0,
    }


def _verify_qos_class(qos_record: dict[str, object]) -> dict[str, object]:
    expected = qos_record.get("qos_class")
    if not isinstance(expected, int):
        raise ContainmentVerificationError(
            "qos_class record is missing the applied class value; cannot verify"
        )
    libpthread = ctypes.CDLL("libpthread.dylib")
    libpthread.pthread_self.restype = ctypes.c_void_p
    libpthread.pthread_get_qos_class_np.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_int),
    ]
    libpthread.pthread_get_qos_class_np.restype = ctypes.c_int
    actual_qos = ctypes.c_uint(0)
    actual_relprio = ctypes.c_int(0)
    rc = int(
        libpthread.pthread_get_qos_class_np(
            libpthread.pthread_self(),
            ctypes.byref(actual_qos),
            ctypes.byref(actual_relprio),
        )
    )
    if rc != 0:
        raise ContainmentVerificationError(
            f"pthread_get_qos_class_np returned rc={rc}; cannot read back QoS class"
        )
    actual_int = int(actual_qos.value)
    check = {
        "expected": expected,
        "expected_name": _QOS_CLASS_NAMES.get(expected, "UNKNOWN"),
        "actual": actual_int,
        "actual_name": _QOS_CLASS_NAMES.get(actual_int, "UNKNOWN"),
        "actual_relative_priority": int(actual_relprio.value),
    }
    if actual_int != expected:
        raise ContainmentVerificationError(
            f"qos_class readback mismatch: expected {expected:#x} "
            f"({_QOS_CLASS_NAMES.get(expected, 'UNKNOWN')}), got "
            f"{actual_int:#x} ({_QOS_CLASS_NAMES.get(actual_int, 'UNKNOWN')})"
        )
    return check


_CGROUP_PROC_PATH = Path("/proc/self/cgroup")
_CGROUP_ROOT_PATH = Path("/sys/fs/cgroup")


def user_systemd_session_available() -> bool:
    """Return whether ``systemd-run --user`` can reach a user systemd D-Bus session
    socket. Verifies the socket file exists for ``unix:path=``
    ``DBUS_SESSION_BUS_ADDRESS`` or ``XDG_RUNTIME_DIR/bus``. It trusts non-unix
    transports.
    """
    bus_address = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "")
    if bus_address:
        if bus_address.startswith("unix:path="):
            socket_path = bus_address[len("unix:path=") :].split(",", 1)[0]
            return Path(socket_path).exists()
        return True
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir and Path(runtime_dir, "bus").exists():
        return True
    return False


def _read_cgroup_quota_record() -> dict[str, object]:
    if not _CGROUP_PROC_PATH.exists():
        return {
            "applied": False,
            "reason": "no /proc/self/cgroup; cgroups not exposed in this namespace",
        }
    if not (_CGROUP_ROOT_PATH / "cgroup.controllers").exists():
        return {
            "applied": False,
            "reason": "cgroups v2 not mounted at /sys/fs/cgroup",
        }

    import shutil

    if shutil.which("systemd-run") is None:
        return {
            "applied": False,
            "reason": "systemd-run not available on this Linux host",
        }
    if not user_systemd_session_available():
        return {
            "applied": False,
            "reason": (
                "no user systemd session bus available; "
                "systemd-run --user wrap is impossible on this host. "
                "Any cpu.max already set in this scope was set by an "
                "outer-layer scheduler and is not ours to verify."
            ),
        }

    try:
        cgroup_text = _CGROUP_PROC_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        return {"applied": False, "error": f"{type(exc).__name__}: {exc}"}

    scope_path: str | None = None
    for line in cgroup_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("0::"):
            scope_path = stripped[3:]
            break
    if scope_path is None:
        return {
            "applied": False,
            "reason": "no cgroups v2 entry in /proc/self/cgroup",
        }

    cpu_max_path = _CGROUP_ROOT_PATH / scope_path.lstrip("/") / "cpu.max"
    if not cpu_max_path.exists():
        return {
            "applied": False,
            "scope": scope_path,
            "error": (
                "child not in a transient cgroup scope with cpu.max but "
                "systemd-run is available on this host; the parent did "
                "not wrap this child even though it could have"
            ),
        }

    try:
        cpu_max_text = cpu_max_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return {
            "applied": False,
            "scope": scope_path,
            "error": f"{type(exc).__name__}: {exc}",
        }
    parts = cpu_max_text.split()
    if len(parts) != 2:
        return {
            "applied": False,
            "scope": scope_path,
            "error": f"unexpected cpu.max format: {cpu_max_text!r}",
        }
    quota_text, period_text = parts
    if quota_text.lower() == "max":
        return {
            "applied": False,
            "scope": scope_path,
            "error": (
                "cpu.max=max in this scope but systemd-run is available on "
                "this host; the parent did not wrap this child with a CPU "
                "quota even though it could have"
            ),
        }
    try:
        quota_us = int(quota_text)
        period_us = int(period_text)
    except ValueError:
        return {
            "applied": False,
            "scope": scope_path,
            "error": f"non-integer cpu.max values: {cpu_max_text!r}",
        }
    if period_us <= 0:
        return {
            "applied": False,
            "scope": scope_path,
            "error": f"non-positive cpu.max period: {period_us}",
        }
    return {
        "applied": True,
        "scope": scope_path,
        "quota_us": quota_us,
        "period_us": period_us,
        "percent": quota_us / period_us * 100.0,
    }


def _apply_priority(proc: psutil.Process) -> dict[str, object]:
    try:
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            return {"applied": True, "kind": "BELOW_NORMAL_PRIORITY_CLASS"}
        proc.nice(10)
        return {"applied": True, "kind": "nice", "value": 10}
    except psutil.AccessDenied as exc:
        # The kernel refused the priority change. On HPC compute nodes
        # the scheduler often disallows user-driven nice changes inside
        # the job's cgroup or PAM session. Treat as a soft skip with
        # reason so verification accepts the structural absence rather
        # than aborting the child.
        return {
            "applied": False,
            "reason": (
                f"priority change not permitted on this host "
                f"({type(exc).__name__}: {exc})"
            ),
        }
    except OSError as exc:
        return {"applied": False, "error": f"{type(exc).__name__}: {exc}"}


_JOB_HANDLES: list[object] = []
_PROCESS_CONTAINMENT_TOKEN: str | None = None


def _stamp_verification_record(record: dict[str, object]) -> dict[str, object]:
    """Attach this process's containment proof token after readback verification."""

    global _PROCESS_CONTAINMENT_TOKEN
    if _PROCESS_CONTAINMENT_TOKEN is None:
        _PROCESS_CONTAINMENT_TOKEN = secrets.token_urlsafe(32)
    record["process_containment_token"] = _PROCESS_CONTAINMENT_TOKEN
    return record


def containment_record_matches_current_process(record: object) -> bool:
    """Return true only for a verified record stamped in this process."""

    if not isinstance(record, dict) or record.get("verified") is not True:
        return False
    verification = record.get("verification")
    if not isinstance(verification, dict):
        return False
    token = verification.get("process_containment_token")
    return (
        isinstance(token, str)
        and _PROCESS_CONTAINMENT_TOKEN is not None
        and secrets.compare_digest(token, _PROCESS_CONTAINMENT_TOKEN)
    )


def _attach_self_to_cpu_rate_limited_job(*, cpu_rate_percent: int) -> dict[str, object]:
    """Create a Windows Job Object with a hard ``cpu_rate_percent`` cap (in 1/100%
    units), assign this process, and retain the handle module-wide.

    Raises ``ContainmentVerificationError`` if already inside a non-nesting Job
    Object.
    """

    import win32api
    import win32job

    job_handle = win32job.CreateJobObject(None, "")
    try:
        _set_job_cpu_rate_cap(int(job_handle), cpu_rate_percent=cpu_rate_percent)
        try:
            win32job.AssignProcessToJobObject(job_handle, win32api.GetCurrentProcess())
        except Exception as exc:
            if _process_already_in_job_object():
                raise ContainmentVerificationError(
                    "current process is already in a Windows Job Object that "
                    "does not permit nesting; cannot apply CPU rate cap. "
                    "Relaunch the host application from a shell or launcher "
                    "that does not wrap child processes in a Job."
                ) from exc
            raise
    except Exception:
        try:
            win32api.CloseHandle(job_handle)
        except Exception:
            pass
        raise
    _JOB_HANDLES.append(job_handle)
    return {
        "applied": True,
        "cpu_rate_percent": cpu_rate_percent,
        "control_flags_hex": hex(
            JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
        ),
    }


def _process_already_in_job_object() -> bool:
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except OSError:
        return False
    try:
        kernel32.IsProcessInJob.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        kernel32.IsProcessInJob.restype = ctypes.c_int
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    except AttributeError:
        return False
    in_job = ctypes.c_int(0)
    if not kernel32.IsProcessInJob(
        kernel32.GetCurrentProcess(),
        None,
        ctypes.byref(in_job),
    ):
        return False
    return bool(in_job.value)


class _JobObjectCpuRateControlInformation(ctypes.Structure):
    """``JOBOBJECT_CPU_RATE_CONTROL_INFORMATION`` (winnt.h)."""

    _fields_ = [
        ("ControlFlags", ctypes.c_uint32),
        ("CpuRate", ctypes.c_uint32),
    ]


def _set_job_cpu_rate_cap(job_handle_int: int, *, cpu_rate_percent: int) -> None:
    info = _JobObjectCpuRateControlInformation()
    info.ControlFlags = (
        JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
    )
    # CpuRate is in 1/100 of a percent: 50% -> 5000.
    info.CpuRate = int(cpu_rate_percent) * 100

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int

    result = kernel32.SetInformationJobObject(
        ctypes.c_void_p(job_handle_int),
        ctypes.c_uint32(_JOB_OBJECT_INFOCLASS_CPU_RATE_CONTROL),
        ctypes.byref(info),
        ctypes.c_uint32(ctypes.sizeof(info)),
    )
    if not result:
        err = ctypes.get_last_error()
        raise OSError(err, f"SetInformationJobObject failed (Win32 error {err})")
