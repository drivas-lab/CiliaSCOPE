"""GPU/MPS accelerator detection and selection usable without importing inference
runners or torch.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ciliascope.runtime.runner_contract import InferenceRunnerSpec
    from ciliascope.runtime.safety_policy import DeviceInfo


class DeviceSelectionError(RuntimeError):
    """Raised when a runner cannot be assigned a valid inference device."""


@dataclass(frozen=True)
class DeviceProbe:
    """Host accelerator snapshot: ``selected`` (``"cuda"`` > ``"mps"`` > ``"cpu"``),
    ``cuda_available``, ``mps_available``, and ``cuda_device_count``.
    """

    selected: str
    cuda_available: bool
    mps_available: bool
    cuda_device_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "selected": self.selected,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "cuda_device_count": int(self.cuda_device_count),
        }


def probe_device() -> DeviceProbe:
    """Probe available CUDA/MPS accelerators without importing torch in the parent
    process.

    Reads loaded ``torch`` directly, returns CPU if torch is uninstalled, or runs a
    bounded supervised child (``_DEVICE_PROBE_TIMEOUT_SECONDS``) cached by
    interpreter, torch path/mtime, and ``CUDA_VISIBLE_DEVICES``. Raises
    ``DeviceSelectionError`` if torch cannot be read or returns inconsistent state.
    """

    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        return _probe_loaded_torch(torch_module)
    try:
        torch_spec = find_spec("torch")
    except (ModuleNotFoundError, ValueError):
        torch_spec = None
    if torch_spec is None:
        return DeviceProbe(
            selected="cpu",
            cuda_available=False,
            mps_available=False,
            cuda_device_count=0,
        )
    origin = torch_spec.origin
    try:
        modified = Path(origin).stat().st_mtime_ns if origin else None
    except OSError as exc:
        raise DeviceSelectionError("Could not read the installed PyTorch runtime.") from exc
    probe = _probe_cold_runtime(
        sys.executable, origin, modified, os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    # A successful answer replaces any earlier failed background check. A
    # background check records its own answer in the record it started under
    # when it ends; see _run_background_device_probe.
    if not getattr(_ON_BACKGROUND_WORKER, "active", False):
        with _BACKGROUND.lock:
            _BACKGROUND.failure = None
    return probe


# A fresh installation may validate native-library signatures during the first
# Torch import. Keep that initialization bounded without treating ordinary
# operating-system validation as an unavailable accelerator.
_DEVICE_PROBE_TIMEOUT_SECONDS = 120.0


@lru_cache(maxsize=8)
def _probe_cold_runtime(
    executable: str,
    torch_origin: str | None,
    modified: int | None,
    visible_devices: str | None,
) -> DeviceProbe:
    """Cache successful runtime snapshots by installation and device visibility."""
    from tempfile import TemporaryDirectory

    from yaml import YAMLError

    from ciliascope.io.yaml_files import read_yaml
    from ciliascope.runtime.child_env import child_env_with_current_source_root
    from ciliascope.runtime.results import SupervisedInferenceError
    from ciliascope.runtime.process import run_supervised_process

    del torch_origin, modified, visible_devices  # These identify the cache entry.
    command = (
        "import sys; import torch; "
        "from ciliascope.runtime.devices import _probe_loaded_torch; "
        "from ciliascope.io.yaml_files import write_yaml; "
        "from pathlib import Path; "
        "write_yaml(Path(sys.argv[1]), _probe_loaded_torch(torch).to_dict())"
    )
    with TemporaryDirectory(prefix="ciliascope-device-probe-") as directory:
        result_path = Path(directory) / "device.yaml"
        try:
            run_supervised_process(
                (executable, "-B", "-c", command, str(result_path)),
                timeout_seconds=_DEVICE_PROBE_TIMEOUT_SECONDS,
                log_root=Path(directory),
                run_name="device-probe",
                env=child_env_with_current_source_root(os.environ.copy()),
            )
            payload = read_yaml(result_path)
            if not isinstance(payload, dict):
                raise ValueError("device response is not a mapping")
            cuda = payload["cuda_available"]
            mps = payload["mps_available"]
            count = payload["cuda_device_count"]
            selected = "cuda" if cuda else "mps" if mps else "cpu"
            if (
                type(cuda) is not bool
                or type(mps) is not bool
                or type(count) is not int
                or count < 0
                or cuda != (count > 0)
                or payload["selected"] != selected
            ):
                raise ValueError("device response has inconsistent backend state")
            return DeviceProbe(selected, cuda, mps, count)
        except (SupervisedInferenceError, OSError, KeyError, ValueError, YAMLError) as exc:
            detail = str(exc)
            if isinstance(exc, SupervisedInferenceError):
                detail = f"Device probe {exc.result.status} (exit {exc.result.exit_code})"
                try:
                    stderr = exc.result.stderr_log_path.read_text(encoding="utf-8").strip()
                except OSError:
                    stderr = ""
                if stderr:
                    detail += ": " + stderr.splitlines()[-1]
            raise DeviceSelectionError(
                "Could not verify the installed PyTorch runtime's available "
                "devices; inference was not started. " + detail
            ) from exc


_LOG = logging.getLogger(__name__)

# How many times one background check asks before it reports a failure. The
# first child on a fresh install can exceed the probe's time limit while the
# operating system validates PyTorch's native libraries; a second child then
# starts against libraries already validated.
_BACKGROUND_PROBE_ATTEMPTS = 2


@dataclass
class _BackgroundDeviceProbe:
    """State of the device check that runs on a worker thread."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    failure: str | None = None
    listeners: list[Callable[[], None]] = field(default_factory=list)


_BACKGROUND = _BackgroundDeviceProbe()

# Set on the worker thread of a background check while it asks.
_ON_BACKGROUND_WORKER = threading.local()


def _device_probe_would_block() -> bool:
    """True when :func:`probe_device` would have to start a child process."""

    if "torch" in sys.modules:
        return False
    try:
        return find_spec("torch") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def start_background_device_probe() -> None:
    """Start a daemon worker thread to populate ``probe_device()`` asynchronously
    (retrying up to ``_BACKGROUND_PROBE_ATTEMPTS`` times) and notify listeners on
    completion.

    No-op if a probe is already running or ``probe_device()`` would not spawn a
    child.
    """

    with _BACKGROUND.lock:
        if _BACKGROUND.thread is not None:
            return
        if not _device_probe_would_block():
            # torch is now imported in this process (or absent), so
            # probe_device answers directly; an earlier failure no longer
            # stands in for that answer.
            _BACKGROUND.failure = None
            return
        record = _BACKGROUND
        thread = threading.Thread(
            target=_run_background_device_probe,
            args=(record,),
            name="ciliascope-device-probe",
            daemon=True,
        )
        record.thread = thread
    thread.start()


def _run_background_device_probe(record: _BackgroundDeviceProbe) -> None:
    """Run ``probe_device()`` on the background worker, record success or failure on
    ``record``, and invoke its listeners.
    """

    failure: str | None = None
    _ON_BACKGROUND_WORKER.active = True
    try:
        for _attempt in range(_BACKGROUND_PROBE_ATTEMPTS):
            try:
                probe_device()
            except DeviceSelectionError as exc:
                failure = str(exc)
                continue
            except Exception as exc:  # the worker must always report back
                failure = (
                    "Could not verify the installed PyTorch runtime's available "
                    f"devices: {type(exc).__name__}: {exc}"
                )
                continue
            failure = None
            break
    finally:
        _ON_BACKGROUND_WORKER.active = False
    with record.lock:
        record.failure = failure
        record.thread = None
        listeners = tuple(record.listeners)
    if failure is not None:
        _LOG.warning("background device check failed: %s", failure)
    for listener in listeners:
        try:
            listener()
        except Exception:
            _LOG.warning("device check listener failed", exc_info=True)


def add_device_probe_listener(listener: Callable[[], None]) -> None:
    """Call ``listener`` on the worker thread whenever a background check finishes."""

    with _BACKGROUND.lock:
        _BACKGROUND.listeners.append(listener)


def remove_device_probe_listener(listener: Callable[[], None]) -> None:
    """Stop calling ``listener``; a listener that was never added is ignored."""

    with _BACKGROUND.lock:
        if listener in _BACKGROUND.listeners:
            _BACKGROUND.listeners.remove(listener)


def background_device_probe_pending() -> bool:
    """True while a background device check is running."""

    with _BACKGROUND.lock:
        return _BACKGROUND.thread is not None


def background_device_probe_failure() -> str | None:
    """Why the last background check failed, or ``None`` when it did not."""

    with _BACKGROUND.lock:
        return _BACKGROUND.failure


def _probe_loaded_torch(torch_module: object) -> DeviceProbe:
    try:
        cuda = getattr(torch_module, "cuda")
        # A CUDA build whose GPUs are hidden (CUDA_VISIBLE_DEVICES empty)
        # answers is_available() from the driver as True with no device to
        # run on; CUDA counts as available only when a device is visible.
        cuda_device_count = int(cuda.device_count()) if cuda.is_available() else 0
        cuda_available = cuda_device_count > 0
        backends = getattr(torch_module, "backends", None)
        mps_module = None if backends is None else getattr(backends, "mps", None)
        mps_available = bool(
            mps_module is not None and mps_module.is_available()
        )
    except Exception as exc:
        raise DeviceSelectionError(
            "Could not query the installed PyTorch runtime's available devices."
        ) from exc
    if cuda_available:
        selected = "cuda"
    elif mps_available:
        selected = "mps"
    else:
        selected = "cpu"
    return DeviceProbe(
        selected=selected,
        cuda_available=cuda_available,
        mps_available=mps_available,
        cuda_device_count=cuda_device_count,
    )


def select_device():
    """Import torch lazily and return ``torch.device(probe_device().selected)`` (CUDA >
    MPS > CPU).
    """

    import torch

    probe = probe_device()
    return torch.device(probe.selected)


def requested_accelerator_kind(device_label: str) -> str | None:
    """Return the accelerator backend requested by a user/parent label."""

    value = str(device_label).strip().casefold()
    if value.startswith("cuda") or value.startswith("gpu"):
        return "cuda"
    if value in {"mps", "mps:0"} or value.startswith("mps:"):
        return "mps"
    return None


def require_requested_accelerator_runtime(
    device_label: str,
    *,
    surface: str,
    abort_reason: str = "aborting before uncapped heavy work.",
) -> None:
    """Verify that a requested CUDA or MPS device label is usable in torch, raising
    ``RuntimeError`` otherwise.

    No-op for CPU labels without importing torch.
    """

    accelerator = requested_accelerator_kind(device_label)
    if accelerator is None:
        return
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"{surface} requested {accelerator.upper()} but torch is not installed; "
            f"{abort_reason}"
        ) from exc
    if accelerator == "cuda":
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not bool(cuda.is_available()) or int(cuda.device_count()) < 1:
            raise RuntimeError(
                f"{surface} requested CUDA but the child torch runtime reports no "
                f"usable CUDA device; {abort_reason}"
            )
        return
    backends = getattr(torch, "backends", None)
    mps_backend = None if backends is None else getattr(backends, "mps", None)
    if mps_backend is None or not bool(mps_backend.is_available()):
        raise RuntimeError(
            f"{surface} requested MPS but the child torch runtime reports no "
            f"usable MPS device; {abort_reason}"
        )


def probe_device_for_runner(spec: InferenceRunnerSpec) -> DeviceInfo:
    """Choose a ``DeviceInfo`` for ``spec``, honoring ``supports_accelerator``,
    ``requires_accelerator``, and ``availability_checks``. CPU-only runners skip
    probing. Optional-accelerator runners fall back to CPU when checks block or no
    accelerator exists. Required-accelerator runners raise ``DeviceSelectionError``.
    """

    from ciliascope.runtime.safety_policy import DeviceInfo

    if not (spec.supports_accelerator or spec.requires_accelerator):
        return DeviceInfo(kind="cpu", label="cpu")
    intent = probe_device()
    intent_kind = intent.selected
    if intent_kind not in {"cuda", "mps"}:
        if spec.requires_accelerator:
            raise DeviceSelectionError(
                f"{spec.runner_id} requires CUDA or Apple Silicon MPS "
                "acceleration, but this host selected CPU."
            )
        return DeviceInfo(kind="cpu", label="cpu")
    for check in spec.availability_checks:
        reason = check()
        if reason is not None and str(reason).strip():
            if spec.requires_accelerator:
                raise DeviceSelectionError(str(reason).strip())
            return DeviceInfo(kind="cpu", label="cpu")
    label = intent.selected
    return DeviceInfo(kind=intent_kind, label=label)


__all__ = [
    "DeviceProbe",
    "DeviceSelectionError",
    "add_device_probe_listener",
    "background_device_probe_failure",
    "background_device_probe_pending",
    "probe_device",
    "probe_device_for_runner",
    "requested_accelerator_kind",
    "remove_device_probe_listener",
    "require_requested_accelerator_runtime",
    "select_device",
    "start_background_device_probe",
]
