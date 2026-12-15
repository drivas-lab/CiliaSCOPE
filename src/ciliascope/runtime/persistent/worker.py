"""Parent-side manager for long-lived ``ciliascope.runtime.persistent.child`` inference
workers.

Maintains one worker per ``(runner_id, worker_model_key)`` with supervision proof,
CPU containment, periodic heartbeat refresh, per-worker request serialization,
disk-backed request/result IPC, and ``atexit`` shutdown across all active managers.
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import secrets
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.io.atomic import atomic_write_text
from ciliascope.io.formats.ome_tiff import write_ome_tiff
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.runtime.cpu_containment import CPU_CONTAINMENT_ENV_VAR
from ciliascope.runtime.persistent.protocol import (
    CANCEL_FILE_NAME,
    CHILD_RESULT_FILE_NAME,
    LABELS_FILE_NAME,
    REQUEST_FILE_NAME,
)
from ciliascope.runtime.cellpose_stage_diagnostics import (
    CELLPOSE_STAGE_STATUS_FILE_NAME,
)
from ciliascope.runtime.process_tree import (
    popen_process_tree_kwargs,
    terminate_process_tree,
)
from ciliascope.runtime.child_env import (
    INFERENCE_DEVICE_ENV_VAR,
    INFERENCE_REGISTRATION_MODULES_ENV_VAR,
    child_env_with_current_source_root,
    strip_model_selection_env,
)
from ciliascope.runtime.child_result import ChildResultRejected, accept_child_success
from ciliascope.runtime.identifier_tokens import safe_token
from ciliascope.runtime.model_cache import cellpose_model_cache_info
from ciliascope.runtime.runner_contract import InferenceRunnerSpec, runner_display_name
from ciliascope.runtime.runtime_safety import (
    MAX_INFERENCE_RUN_SECONDS,
    MAX_SUPERVISION_TIMEOUT_SECONDS,
    PERSISTENT_HEARTBEAT_PATH_ENV_VAR,
    PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR,
)
from ciliascope.runtime.safety_policy import (
    DeviceInfo,
    InferenceFailureReport,
    classify_inference_failure,
)
from ciliascope.runtime.supervision_proof import (
    SupervisionHandshakeServer,
    install_supervision_proof,
)

DEFAULT_PERSISTENT_IDLE_TIMEOUT_SECONDS = 30.0 * 60.0
DEFAULT_PERSISTENT_IDLE_REAPER_INTERVAL_SECONDS = 60.0
DEFAULT_PERSISTENT_HEARTBEAT_INTERVAL_SECONDS = 1.0
DEFAULT_PERSISTENT_HEARTBEAT_STALE_SECONDS = 30.0
DEFAULT_PERSISTENT_REQUEST_POLL_SECONDS = 0.1
DEFAULT_PERSISTENT_TERMINATE_GRACE_SECONDS = 10.0
DEFAULT_PERSISTENT_KILL_GRACE_SECONDS = 5.0
PERSISTENT_WORKER_DIR_PREFIX = "persistent-worker-"
PARENT_RESULT_FILE_NAME = "parent_result.yaml"
# A single filesystem name component must fit within the platform's
# NAME_MAX (255 bytes on common filesystems). The worker model key inlines
# model-identity env values, one of which is an installed checkpoint path
# deep enough on its own to push the sanitized name past the limit. Bound
# the readable portion and fold the full key into a short hash so distinct
# models still map to distinct, correlatable names.
_WORKER_DIR_NAME_MAX = 200
_WORKER_KEY_HASH_LEN = 12


def build_worker_dir_name(runner_id: str, worker_model_key: str, nonce: str) -> str:
    """Build a unique worker directory name bounded to ``_WORKER_DIR_NAME_MAX`` (200)
    chars.

    Truncates long ``worker_model_key`` tokens with a 12-hex-digit SHA-1 suffix while
    relying on ``nonce`` for uniqueness.
    """

    runner_token = safe_token(runner_id) or "runner"
    key_token = safe_token(worker_model_key) or "default"
    prefix = f"{PERSISTENT_WORKER_DIR_PREFIX}{runner_token}-"
    suffix = f"-{nonce}"
    budget = _WORKER_DIR_NAME_MAX - len(prefix) - len(suffix)
    if len(key_token) > budget:
        digest = hashlib.sha1(
            worker_model_key.encode("utf-8")
        ).hexdigest()[:_WORKER_KEY_HASH_LEN]
        head = key_token[: max(0, budget - _WORKER_KEY_HASH_LEN - 1)].rstrip("-_")
        key_token = f"{head}-{digest}" if head else digest
    return f"{prefix}{key_token}{suffix}"


WorkerKey = tuple[str, str]


# ---------------------------------------------------------------------------
# Public request / response shape
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PersistentInferenceRequest:
    """Supply arrays for OME-TIFF encoding or paths for the child to read, never both.
    Match channel selections to the paths. Reject labels that differ from the
    expected shape.
    """

    runner_id: str
    worker_model_key: str
    spec: InferenceRunnerSpec
    images: tuple[np.ndarray, ...] | None
    image_paths: tuple[Path, ...] | None
    image_channels: tuple[int | None, ...] | None
    pixel_size_um: float
    device_info: DeviceInfo
    request_kwargs: Mapping[str, Any]
    extra_env: Mapping[str, str] | None
    log_root: Path
    timeout_seconds: float
    cancel_event: threading.Event | None
    expected_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class PersistentInferenceResponse:
    """Result the manager returns to the supervised-runner adapter."""

    status: str  # "succeeded" | "failed" | "cancelled"
    prediction: np.ndarray | None
    source_model_id: str | None
    device_label: str | None
    elapsed_seconds: float
    warning_messages: tuple[str, ...]
    failure_report: InferenceFailureReport | None
    run_dir: Path | None
    summary_path: Path | None
    output_labels_path: Path | None
    result_sidecar_path: Path | None = None
    worker_cold_start: bool = False
    """Whether this request paid the worker spawn and first model load.

    ``True`` exactly when the manager created the worker to serve this
    dispatch: the first request to a key, or the first after an
    eviction or crash. A warm reuse reports ``False``. The value lets a
    caller separate model-startup cost from steady-state inference time
    in its own records.
    """


class PersistentInferenceError(RuntimeError):
    """A persistent inference request could not complete."""


def _response_without_prediction(
    status: str,
    report: InferenceFailureReport,
    elapsed_seconds: float,
    run_dir: Path | None,
    summary_path: Path | None,
) -> PersistentInferenceResponse:
    return PersistentInferenceResponse(
        status=status,
        prediction=None,
        source_model_id=None,
        device_label=None,
        elapsed_seconds=elapsed_seconds,
        warning_messages=(),
        failure_report=report,
        run_dir=run_dir,
        summary_path=summary_path,
        output_labels_path=None,
    )


# ---------------------------------------------------------------------------
# Manager singleton
# ---------------------------------------------------------------------------


class PersistentInferenceManager:
    """Pool managing one persistent child per ``(runner_id, worker_model_key)`` with
    idle reaping and ``atexit`` cleanup.
    """

    def __init__(
        self,
        *,
        idle_timeout_seconds: float = DEFAULT_PERSISTENT_IDLE_TIMEOUT_SECONDS,
        idle_reaper_interval_seconds: float | None = (
            DEFAULT_PERSISTENT_IDLE_REAPER_INTERVAL_SECONDS
        ),
        heartbeat_interval_seconds: float = (
            DEFAULT_PERSISTENT_HEARTBEAT_INTERVAL_SECONDS
        ),
        heartbeat_stale_seconds: float = DEFAULT_PERSISTENT_HEARTBEAT_STALE_SECONDS,
        request_poll_seconds: float = DEFAULT_PERSISTENT_REQUEST_POLL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        python_executable: str | Path | None = None,
    ) -> None:
        self._idle_timeout_seconds = float(idle_timeout_seconds)
        self._idle_reaper_interval_seconds = (
            None
            if idle_reaper_interval_seconds is None
            else float(idle_reaper_interval_seconds)
        )
        self._heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self._heartbeat_stale_seconds = float(heartbeat_stale_seconds)
        self._request_poll_seconds = float(request_poll_seconds)
        self._clock = clock
        self._python_executable = (
            sys.executable
            if python_executable is None
            else str(python_executable)
        )
        self._workers: dict[WorkerKey, _PersistentWorker] = {}
        self._workers_lock = threading.Lock()
        self._shutdown = False
        self._idle_reaper_stop = threading.Event()
        self._idle_reaper_thread: threading.Thread | None = None
        _ACTIVE_MANAGERS.add(self)
        _ensure_atexit_registered()
        self._start_idle_reaper_if_enabled()

    # -- background idle reaper -----------------------------------------

    def _start_idle_reaper_if_enabled(self) -> None:
        """Start the daemon idle-reaper thread unless ``idle_reaper_interval_seconds``
        is ``None``.
        """

        if self._idle_reaper_interval_seconds is None:
            return
        thread = threading.Thread(
            target=self._idle_reaper_loop,
            name="ciliascope-persistent-idle-reaper",
            daemon=True,
        )
        self._idle_reaper_thread = thread
        thread.start()

    def _idle_reaper_loop(self) -> None:
        interval = self._idle_reaper_interval_seconds
        assert interval is not None
        while not self._idle_reaper_stop.is_set():
            self._idle_reaper_stop.wait(timeout=interval)
            if self._idle_reaper_stop.is_set() or self._shutdown:
                return
            try:
                self.evict_idle()
            except Exception:
                continue

    # -- public API ------------------------------------------------------

    def dispatch(
        self,
        request: PersistentInferenceRequest,
    ) -> PersistentInferenceResponse:
        """Reuse the matching worker or start one and flag a cold start. Require a
        finite positive timeout. PersistentInferenceError reports shutdown, reserved
        environment keys or failure to start, prepare or deliver the request.
        """

        if self._shutdown:
            raise PersistentInferenceError("manager has been shut down")
        timeout = float(request.timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(
                f"timeout_seconds must be positive, got {request.timeout_seconds!r}"
            )
        key: WorkerKey = (request.runner_id, request.worker_model_key)
        worker, cold_start = self._acquire_worker(key, request)
        response = worker.dispatch(request)
        return replace(response, worker_cold_start=cold_start)

    def evict(self, key: WorkerKey) -> None:
        """Terminate the worker for ``key`` if one is alive."""

        with self._workers_lock:
            worker = self._workers.pop(key, None)
        if worker is not None:
            worker.terminate(reason="manager evict")

    def evict_idle(self, *, max_idle_seconds: float | None = None) -> int:
        """Terminate workers with no in-flight request idle longer than
        ``max_idle_seconds`` (default configured timeout) and return the count
        evicted.
        """

        threshold = (
            self._idle_timeout_seconds
            if max_idle_seconds is None
            else float(max_idle_seconds)
        )
        now = self._clock()
        victims: list[_PersistentWorker] = []
        with self._workers_lock:
            stale_keys = [
                key
                for key, worker in self._workers.items()
                if not worker.in_flight
                and (now - worker.last_completed_at) > threshold
            ]
            for key in stale_keys:
                victims.append(self._workers.pop(key))
        for worker in victims:
            worker.terminate(reason="idle timeout")
        return len(victims)

    def evict_lru_idle(self) -> WorkerKey | None:
        """Terminate the least-recently-completed idle worker (never an in-flight
        worker) and return its key, or ``None``.
        """

        with self._workers_lock:
            idle_items = [
                (key, worker)
                for key, worker in self._workers.items()
                if not worker.in_flight
            ]
            if not idle_items:
                return None
            key, worker = min(
                idle_items,
                key=lambda item: item[1].last_completed_at,
            )
            self._workers.pop(key)
        worker.terminate(reason="LRU eviction")
        return key

    def shutdown(self) -> None:
        """Terminate every live worker and stop the idle reaper."""

        if self._shutdown:
            return
        self._shutdown = True
        self._idle_reaper_stop.set()
        reaper = self._idle_reaper_thread
        if reaper is not None and reaper.is_alive():
            reaper.join(timeout=2.0)
        with self._workers_lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.terminate(reason="manager shutdown")

    # -- internal --------------------------------------------------------

    def _acquire_worker(
        self,
        key: WorkerKey,
        request: PersistentInferenceRequest,
    ) -> tuple[_PersistentWorker, bool]:
        """Return the worker for ``key`` and whether this call spawned it."""

        with self._workers_lock:
            worker = self._workers.get(key)
            if worker is not None and worker.is_alive():
                return worker, False
            if worker is not None:
                worker.terminate(reason="dead worker replaced")
            worker = _PersistentWorker(
                key=key,
                spec=request.spec,
                device_info=request.device_info,
                extra_env=request.extra_env,
                log_root=request.log_root,
                python_executable=self._python_executable,
                heartbeat_interval_seconds=self._heartbeat_interval_seconds,
                heartbeat_stale_seconds=self._heartbeat_stale_seconds,
                request_poll_seconds=self._request_poll_seconds,
                clock=self._clock,
            )
            worker.spawn()
            self._workers[key] = worker
            return worker, True


_ACTIVE_MANAGERS: weakref.WeakSet[PersistentInferenceManager] = weakref.WeakSet()
_ATEXIT_LOCK = threading.Lock()
_ATEXIT_REGISTERED = False
_DEFAULT_MANAGER: PersistentInferenceManager | None = None
_DEFAULT_MANAGER_LOCK = threading.Lock()


def _ensure_atexit_registered() -> None:
    """Register the process-wide ``atexit`` shutdown hook for active managers once."""

    global _ATEXIT_REGISTERED
    with _ATEXIT_LOCK:
        if _ATEXIT_REGISTERED:
            return
        atexit.register(_atexit_shutdown_active_managers)
        _ATEXIT_REGISTERED = True


def get_default_manager() -> PersistentInferenceManager:
    """Return the harness-wide manager, creating it on first use."""

    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_LOCK:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = PersistentInferenceManager()
        return _DEFAULT_MANAGER


def evict_idle_default_workers() -> int:
    """Evict all idle workers from the default manager without creating one, sparing
    in-flight workers, and return the count evicted.
    """

    with _DEFAULT_MANAGER_LOCK:
        manager = _DEFAULT_MANAGER
    if manager is None:
        return 0
    return manager.evict_idle(max_idle_seconds=0.0)


def reset_default_manager_for_tests() -> None:
    """Tear down the default manager so a test starts from a cold slate."""

    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_LOCK:
        if _DEFAULT_MANAGER is not None:
            _DEFAULT_MANAGER.shutdown()
        _DEFAULT_MANAGER = None


def _atexit_shutdown_active_managers() -> None:
    for manager in list(_ACTIVE_MANAGERS):
        try:
            manager.shutdown()
        except Exception:
            continue


# ---------------------------------------------------------------------------
# One persistent worker
# ---------------------------------------------------------------------------


class _PersistentWorker:
    """Single long-lived child for one ``(runner_id, worker_model_key)``."""

    def __init__(
        self,
        *,
        key: WorkerKey,
        spec: InferenceRunnerSpec,
        device_info: DeviceInfo,
        extra_env: Mapping[str, str] | None,
        log_root: Path,
        python_executable: str,
        heartbeat_interval_seconds: float,
        heartbeat_stale_seconds: float,
        request_poll_seconds: float,
        clock: Callable[[], float],
    ) -> None:
        self.key = key
        self._spec = spec
        self._device_info = device_info
        self._extra_env = dict(extra_env) if extra_env else None
        self._log_root = Path(log_root)
        self._python_executable = python_executable
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._heartbeat_stale_seconds = heartbeat_stale_seconds
        self._request_poll_seconds = request_poll_seconds
        self._clock = clock
        self._dispatch_lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._worker_dir: Path | None = None
        self._heartbeat_path: Path | None = None
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._proof_server: SupervisionHandshakeServer | None = None
        self.last_completed_at: float = clock()
        # Set under _dispatch_lock for the duration of a request and
        # cleared in dispatch's finally. Read by the manager's eviction
        # paths so an active dispatch is never selected for eviction.
        self.in_flight: bool = False

    # -- lifecycle -------------------------------------------------------

    def spawn(self) -> None:
        worker_dir = self._allocate_worker_dir()
        self._worker_dir = worker_dir
        heartbeat_path = worker_dir / "heartbeat.txt"
        atomic_write_text(heartbeat_path, "alive", encoding="utf-8")
        os.utime(heartbeat_path, None)
        self._heartbeat_path = heartbeat_path

        env = self._build_child_env(worker_dir, heartbeat_path)
        command = [
            self._python_executable,
            "-m",
            "ciliascope.runtime.persistent.child",
        ]
        stdout_log = worker_dir / "stdout.txt"
        stderr_log = worker_dir / "stderr.txt"
        atomic_write_text(stdout_log, "", encoding="utf-8")
        atomic_write_text(stderr_log, "", encoding="utf-8")
        try:
            stdout_handle = open(stdout_log, "ab")
            stderr_handle = open(stderr_log, "ab")
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=stdout_handle,
                stderr=stderr_handle,
                env=env,
                text=False,
                **popen_process_tree_kwargs(),
            )
            stdout_handle.close()
            stderr_handle.close()
        except OSError as exc:
            self._teardown_proof_server()
            raise PersistentInferenceError(
                f"could not spawn persistent inference child: {exc}"
            ) from exc

        self._start_heartbeat_refresher()

    def is_alive(self) -> bool:
        process = self._process
        if process is None:
            return False
        return process.poll() is None

    def terminate(self, *, reason: str) -> None:
        del reason
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        process = self._process
        if process is not None and process.poll() is None:
            try:
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                terminate_process_tree(
                    process,
                    terminate_grace_seconds=DEFAULT_PERSISTENT_TERMINATE_GRACE_SECONDS,
                    kill_grace_seconds=DEFAULT_PERSISTENT_KILL_GRACE_SECONDS,
                )
            except Exception:
                pass
        self._teardown_proof_server()
        self._process = None

    # -- request dispatch -----------------------------------------------

    def dispatch(
        self,
        request: PersistentInferenceRequest,
    ) -> PersistentInferenceResponse:
        with self._dispatch_lock:
            if not self.is_alive():
                raise PersistentInferenceError(
                    "persistent worker is not alive; manager should respawn"
                )
            self.in_flight = True
            try:
                run_dir = self._stage_request(request)
                self._send_run_dir_to_child(run_dir)
                return self._collect_response(run_dir, request)
            finally:
                self.in_flight = False

    # -- internals -------------------------------------------------------

    def _allocate_worker_dir(self) -> Path:
        self._log_root.mkdir(parents=True, exist_ok=True)
        nonce = secrets.token_hex(4)
        runner_id, worker_model_key = self.key
        token = build_worker_dir_name(runner_id, worker_model_key, nonce)
        path = self._log_root / token
        path.mkdir(parents=True, exist_ok=False)
        return path

    def _build_child_env(
        self,
        worker_dir: Path,
        heartbeat_path: Path,
    ) -> dict[str, str]:
        env = child_env_with_current_source_root(os.environ.copy())
        env[INFERENCE_DEVICE_ENV_VAR] = self._device_info.label
        if self._device_info.kind == "cpu":
            env.setdefault(CPU_CONTAINMENT_ENV_VAR, "desktop_friendly")
        else:
            env.pop(CPU_CONTAINMENT_ENV_VAR, None)
        strip_model_selection_env(env)
        if self._extra_env:
            # As in the one-shot harness, ``extra_env`` cannot override the
            # device pin, the registration-modules list, or the CPU
            # containment policy.
            for ekey, evalue in self._extra_env.items():
                ekey_text = str(ekey)
                if ekey_text in {
                    INFERENCE_DEVICE_ENV_VAR,
                    INFERENCE_REGISTRATION_MODULES_ENV_VAR,
                    CPU_CONTAINMENT_ENV_VAR,
                }:
                    raise PersistentInferenceError(
                        f"extra_env key {ekey_text!r} collides with a "
                        "harness-owned environment variable; harness "
                        "policy must not be overridden through extra_env"
                    )
                env[ekey_text] = str(evalue)

        # The supervised proof requires a positive monotonic deadline at
        # spawn time. The persistent worker's actual lifetime is
        # heartbeat-driven, not deadline-driven; this value only has to
        # satisfy the proof gate's positive-and-bounded check while
        # staying under MAX_SUPERVISION_TIMEOUT_SECONDS. Pinning the
        # deadline at the cap minus a small margin keeps it adaptive if
        # the cap ever moves.
        self._proof_server = install_supervision_proof(
            env,
            worker_dir,
            timeout_seconds=MAX_SUPERVISION_TIMEOUT_SECONDS - 200.0,
            thread_name="ciliascope-persistent-supervision-handshake",
        )
        env[PERSISTENT_HEARTBEAT_PATH_ENV_VAR] = str(heartbeat_path)
        env[PERSISTENT_HEARTBEAT_STALE_SECONDS_ENV_VAR] = (
            f"{self._heartbeat_stale_seconds:.6f}"
        )
        return env

    def _start_heartbeat_refresher(self) -> None:
        self._heartbeat_stop.clear()
        thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"ciliascope-persistent-heartbeat-{self.key[0]}",
            daemon=True,
        )
        thread.start()
        self._heartbeat_thread = thread

    def _heartbeat_loop(self) -> None:
        path = self._heartbeat_path
        if path is None:
            return
        while not self._heartbeat_stop.is_set():
            try:
                os.utime(path, None)
            except FileNotFoundError:
                return
            except OSError:
                # Transient FS hiccup: retry on the next interval.
                pass
            self._heartbeat_stop.wait(timeout=self._heartbeat_interval_seconds)

    def _teardown_proof_server(self) -> None:
        server = self._proof_server
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass
        self._proof_server = None

    def _stage_request(self, request: PersistentInferenceRequest) -> Path:
        worker_dir = self._worker_dir
        assert worker_dir is not None
        request_id = secrets.token_hex(6)
        # The run directory belongs to the dispatch, not to the worker:
        # a warm worker serves requests from callers with different log
        # roots (each batch run passes its own), and a caller looking
        # for its request artifacts must find them under the root it
        # supplied. The worker's own artifacts (heartbeat, stdout,
        # stderr) stay under the spawn-time directory.
        run_dir = Path(request.log_root) / f"req-{request_id}"
        run_dir.mkdir(parents=True, exist_ok=False)

        path_input = request.image_paths is not None
        array_input = request.images is not None
        if path_input == array_input:
            raise PersistentInferenceError(
                "PersistentInferenceRequest must set exactly one of "
                "images or image_paths"
            )

        input_paths: list[str]
        input_channels_payload: list[int | None]
        if path_input:
            assert request.image_paths is not None
            paths = tuple(request.image_paths)
            channels = (
                tuple(None for _ in paths)
                if request.image_channels is None
                else tuple(request.image_channels)
            )
            if len(channels) != len(paths):
                raise PersistentInferenceError(
                    "image_channels length must match image_paths length"
                )
            # Path-based dispatch: the child reads pixels from these
            # absolute paths directly. The parent does not decode.
            input_paths = [str(p) for p in paths]
            input_channels_payload = list(channels)
        else:
            assert request.images is not None
            input_paths = []
            for index, image in enumerate(request.images):
                input_path = run_dir / f"input_image_{index}.ome.tif"
                write_ome_tiff(
                    input_path, np.asarray(image), pixel_size_um=request.pixel_size_um
                )
                # Relative names so the request remains relocatable
                # within the run dir, mirroring the array-based shape.
                input_paths.append(input_path.name)
            input_channels_payload = [None] * len(input_paths)

        cancel_supported = request.spec.supports_cooperative_cancel
        cancel_path_name = CANCEL_FILE_NAME if cancel_supported else None
        request_payload = {
            "request_id": request_id,
            "runner_id": request.runner_id,
            "worker_model_key": request.worker_model_key,
            "input_image_paths": input_paths,
            "input_image_paths_are_absolute": path_input,
            "input_channels": input_channels_payload,
            "pixel_size_um": float(request.pixel_size_um),
            "request_kwargs": dict(request.request_kwargs),
            "output_labels_path": LABELS_FILE_NAME,
            "result_yaml_path": CHILD_RESULT_FILE_NAME,
            "cancel_path": cancel_path_name,
        }
        write_yaml(run_dir / REQUEST_FILE_NAME, request_payload)
        return run_dir

    def _send_run_dir_to_child(self, run_dir: Path) -> None:
        process = self._process
        assert process is not None
        assert process.stdin is not None
        line = (str(run_dir) + "\n").encode("utf-8")
        try:
            process.stdin.write(line)
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise PersistentInferenceError(
                "persistent inference child stdin closed unexpectedly"
            ) from exc

    def _collect_response(
        self,
        run_dir: Path,
        request: PersistentInferenceRequest,
    ) -> PersistentInferenceResponse:
        process = self._process
        assert process is not None
        result_path = run_dir / CHILD_RESULT_FILE_NAME
        # ``timeout_seconds`` is the request's whole limit, fixed when the
        # request is sent: the child reports nothing while it works, so no
        # sign of life can move it. It covers a cold worker's start-up as
        # well as the prediction, and is never more than
        # MAX_INFERENCE_RUN_SECONDS, the one-shot harness's limit.
        #
        # It is measured in polls made, not on a clock: Windows' monotonic
        # clock keeps counting through system sleep, so a laptop waking
        # mid-field would otherwise read the nap as time spent and kill the
        # worker. ``self._clock`` only reports elapsed time.
        deadline = min(float(request.timeout_seconds), MAX_INFERENCE_RUN_SECONDS)
        request_started_at = self._clock()
        awake_seconds = 0.0
        sentinel_written = False
        try:
            while True:
                if result_path.is_file():
                    break
                if process.poll() is not None:
                    return self._failure_response(
                        run_dir,
                        request,
                        elapsed_seconds=max(0.0, self._clock() - request_started_at),
                        parent_message=(
                            "persistent inference child exited before "
                            f"completing request (rc={process.returncode})"
                        ),
                    )
                if (
                    request.cancel_event is not None
                    and request.cancel_event.is_set()
                ):
                    if request.spec.supports_cooperative_cancel:
                        if not sentinel_written:
                            (run_dir / CANCEL_FILE_NAME).touch()
                            sentinel_written = True
                    else:
                        # Kill-on-cancel: route through terminate() so
                        # the proof server and heartbeat refresher are
                        # torn down as well, not only the OS process
                        # tree. Inline terminate_process_tree leaks both.
                        self.terminate(reason="kill on cancel")
                        return self._cancelled_response(
                            run_dir,
                            request,
                            elapsed_seconds=max(0.0, self._clock() - request_started_at),
                            killed_worker=True,
                        )
                if awake_seconds > deadline:
                    # Timeout: same teardown reason as kill-on-cancel.
                    self.terminate(reason="request timeout")
                    return self._timeout_response(
                        run_dir,
                        request,
                        elapsed_seconds=max(0.0, self._clock() - request_started_at),
                    )
                time.sleep(self._request_poll_seconds)
                awake_seconds += self._request_poll_seconds
            return self._parse_result_yaml(result_path, run_dir, request)
        finally:
            self.last_completed_at = self._clock()

    # -- response builders ----------------------------------------------

    def _parse_result_yaml(
        self,
        result_path: Path,
        run_dir: Path,
        request: PersistentInferenceRequest,
    ) -> PersistentInferenceResponse:
        try:
            payload = read_yaml(result_path)
        except Exception as exc:
            return self._failure_response(
                run_dir,
                request,
                elapsed_seconds=0.0,
                parent_message=f"child_result.yaml was invalid: {exc}",
            )
        # A malformed elapsed time must not turn a failure report into a
        # crash; accept_child_success rejects it on the success path.
        try:
            reported_elapsed = float(payload.get("elapsed_seconds", 0.0))
        except (TypeError, ValueError):
            reported_elapsed = 0.0
        status = str(payload.get("status", "")).strip()
        if status == "cancelled":
            return self._cancelled_response(
                run_dir,
                request,
                elapsed_seconds=reported_elapsed,
                killed_worker=False,
            )
        if status == "failed":
            return self._failure_response(
                run_dir,
                request,
                elapsed_seconds=reported_elapsed,
                parent_message=str(payload.get("message", "child reported failure")),
                child_payload=payload,
            )
        if status != "succeeded":
            return self._failure_response(
                run_dir,
                request,
                elapsed_seconds=reported_elapsed,
                parent_message=f"child reported unexpected status {status!r}",
                child_payload=payload,
            )

        labels_path_text = str(payload.get("output_labels_path", "")).strip()
        if not labels_path_text:
            return self._failure_response(
                run_dir,
                request,
                elapsed_seconds=reported_elapsed,
                parent_message="child_result.yaml missing output_labels_path",
                child_payload=payload,
            )
        labels_path = Path(labels_path_text)
        try:
            accepted = accept_child_success(
                payload,
                child_result_path=result_path,
                output_labels_path=labels_path,
                expected_kind="inference",
                expected_runner_id=request.runner_id,
                expected_shape=request.expected_shape,
            )
        except ChildResultRejected as exc:
            return self._failure_response(
                run_dir,
                request,
                elapsed_seconds=reported_elapsed,
                parent_message=str(exc),
                child_payload=payload,
            )
        summary_payload = dict(payload)
        summary_payload["timeout_seconds"] = float(request.timeout_seconds)
        write_yaml(result_path, summary_payload)
        return PersistentInferenceResponse(
            status="succeeded",
            prediction=accepted.labels,
            source_model_id=accepted.source_model_id,
            device_label=accepted.device_label,
            elapsed_seconds=accepted.elapsed_seconds,
            warning_messages=accepted.warning_messages,
            failure_report=None,
            run_dir=run_dir,
            summary_path=result_path,
            output_labels_path=labels_path,
            result_sidecar_path=accepted.result_sidecar_path,
        )

    def _failure_response(
        self,
        run_dir: Path,
        request: PersistentInferenceRequest,
        *,
        elapsed_seconds: float,
        parent_message: str,
        child_payload: Mapping[str, Any] | None = None,
    ) -> PersistentInferenceResponse:
        report = classify_inference_failure(
            runner_label=runner_display_name(request.runner_id),
            process_status="failed",
            timed_out=False,
            exit_code=0,
            elapsed_seconds=elapsed_seconds,
            child_payload=dict(child_payload) if child_payload else None,
            parent_message=parent_message,
        )
        summary_path = run_dir / CHILD_RESULT_FILE_NAME
        if child_payload is None:
            summary_path = self._write_parent_failure_summary(
                run_dir,
                request,
                elapsed_seconds=elapsed_seconds,
                report=report,
                status="failed",
                parent_message=parent_message,
            )
        return _response_without_prediction(
            "failed", report, elapsed_seconds, run_dir, summary_path
        )

    def _cancelled_response(
        self,
        run_dir: Path,
        request: PersistentInferenceRequest,
        *,
        elapsed_seconds: float,
        killed_worker: bool,
    ) -> PersistentInferenceResponse:
        report = classify_inference_failure(
            runner_label=runner_display_name(request.runner_id),
            process_status="cancelled",
            timed_out=False,
            exit_code=0,
            elapsed_seconds=elapsed_seconds,
            child_payload=None,
            parent_message=(
                "user_cancelled_killed_worker" if killed_worker else "user_cancelled"
            ),
        )
        summary_path = run_dir / CHILD_RESULT_FILE_NAME
        if killed_worker:
            summary_path = self._write_parent_failure_summary(
                run_dir,
                request,
                elapsed_seconds=elapsed_seconds,
                report=report,
                status="cancelled",
                parent_message="user_cancelled_killed_worker",
            )
        return _response_without_prediction(
            "cancelled", report, elapsed_seconds, run_dir, summary_path
        )

    def _timeout_response(
        self,
        run_dir: Path,
        request: PersistentInferenceRequest,
        *,
        elapsed_seconds: float,
    ) -> PersistentInferenceResponse:
        report = classify_inference_failure(
            runner_label=runner_display_name(request.runner_id),
            process_status="timeout",
            timed_out=True,
            exit_code=0,
            elapsed_seconds=elapsed_seconds,
            child_payload=None,
            parent_message=None,
        )
        summary_path = self._write_parent_failure_summary(
            run_dir,
            request,
            elapsed_seconds=elapsed_seconds,
            report=report,
            status="failed",
            parent_message=None,
        )
        return _response_without_prediction(
            "failed", report, elapsed_seconds, run_dir, summary_path
        )

    def _write_parent_failure_summary(
        self,
        run_dir: Path,
        request: PersistentInferenceRequest,
        *,
        elapsed_seconds: float,
        report: InferenceFailureReport,
        status: str,
        parent_message: str | None,
    ) -> Path:
        target = run_dir / PARENT_RESULT_FILE_NAME
        payload: dict[str, Any] = {
            "status": status,
            "kind": "persistent_inference_parent_result",
            "runner_id": request.runner_id,
            "worker_model_key": request.worker_model_key,
            "timeout_seconds": float(request.timeout_seconds),
            "elapsed_seconds": float(elapsed_seconds),
            "run_dir": str(run_dir),
            "request": _parent_request_summary(request),
            "child_result_present": (run_dir / CHILD_RESULT_FILE_NAME).is_file(),
            "cellpose_cache_status": _cellpose_cache_status_payload(),
        }
        payload.update(report.to_summary_fields())
        if parent_message:
            payload["parent_message"] = parent_message
        child_result = run_dir / CHILD_RESULT_FILE_NAME
        payload["child_result_note"] = (
            f"{CHILD_RESULT_FILE_NAME} present"
            if child_result.is_file()
            else f"{CHILD_RESULT_FILE_NAME} absent"
        )
        payload["cellpose_stage_status"] = _read_cellpose_stage_status(run_dir)
        write_yaml(target, payload)
        return target


def _parent_request_summary(
    request: PersistentInferenceRequest,
) -> dict[str, object]:
    input_mode = "array" if request.images is not None else "path"
    input_shapes: list[list[int]] = []
    input_dtypes: list[str] = []
    if request.images is not None:
        for image in request.images:
            array = np.asarray(image)
            input_shapes.append([int(dim) for dim in array.shape])
            input_dtypes.append(str(array.dtype))
        input_count = len(request.images)
    else:
        input_count = 0 if request.image_paths is None else len(request.image_paths)

    summary: dict[str, object] = {
        "runner_id": request.runner_id,
        "worker_model_key": request.worker_model_key,
        "input_mode": input_mode,
        "input_count": input_count,
        "pixel_size_um": float(request.pixel_size_um),
        "request_kwargs_keys": sorted(str(key) for key in request.request_kwargs),
        "extra_env_keys": sorted(str(key) for key in (request.extra_env or {})),
        "device_kind": request.device_info.kind,
        "device_label": request.device_info.label,
    }
    if input_shapes:
        summary["input_shapes"] = input_shapes
        summary["input_dtypes"] = input_dtypes
    if request.image_channels is not None:
        summary["input_channels"] = [
            None if channel is None else int(channel)
            for channel in request.image_channels
        ]
    return summary


def _cellpose_cache_status_payload() -> dict[str, object]:
    try:
        info = cellpose_model_cache_info()
    except Exception as exc:
        return {
            "available": False,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    return {
        "available": True,
        "path": str(info.path),
        "exists": info.exists,
        "direct_file_count": info.direct_file_count,
        "direct_size_bytes": info.direct_size_bytes,
    }


def _read_cellpose_stage_status(run_dir: Path) -> dict[str, object]:
    path = run_dir / CELLPOSE_STAGE_STATUS_FILE_NAME
    if not path.is_file():
        return {
            "present": False,
            "path": str(path),
            "note": f"{CELLPOSE_STAGE_STATUS_FILE_NAME} absent",
        }
    try:
        payload = read_yaml(path)
    except Exception as exc:
        return {
            "present": True,
            "path": str(path),
            "readable": False,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    payload = dict(payload)
    payload["present"] = True
    payload["path"] = str(path)
    payload["readable"] = True
    return payload


# ---------------------------------------------------------------------------
# High-level entry point used by the supervised harness
# ---------------------------------------------------------------------------


def dispatch_persistent_inference(
    request: PersistentInferenceRequest,
    *,
    manager: PersistentInferenceManager | None = None,
) -> PersistentInferenceResponse:
    """Dispatch ``request`` without retrying, evicting the worker on
    ``PersistentInferenceError`` or ``status == "failed"``.

    Converts ``PersistentInferenceError`` into a classified ``"failed"`` response
    with ``run_dir=None``. Raises ``ValueError`` on invalid ``timeout_seconds``.
    """

    target = manager if manager is not None else get_default_manager()
    key = (request.runner_id, request.worker_model_key)
    try:
        response = target.dispatch(request)
    except PersistentInferenceError as exc:
        target.evict(key)
        report = classify_inference_failure(
            runner_label=runner_display_name(request.runner_id),
            process_status="failed",
            timed_out=False,
            exit_code=0,
            elapsed_seconds=0.0,
            child_payload=None,
            parent_message=str(exc),
        )
        return _response_without_prediction(
            "failed", report, elapsed_seconds=0.0, run_dir=None, summary_path=None
        )
    if response.status == "failed":
        target.evict(key)
    return response


def derive_worker_model_key(
    *,
    spec: InferenceRunnerSpec,
    extra_env: Mapping[str, str] | None,
    request_kwargs: Mapping[str, object] | None,
) -> str:
    """Build a stable warm-worker key from ``spec.model_identity_extra_env_keys`` and
    ``spec.model_identity_request_kwargs``.

    Joins sorted ``"env::KEY=value"`` and ``"kwarg::name=value"`` parts with ``"|"``,
    or returns ``"default"`` when none are present.
    """

    extra = dict(extra_env or {})
    kwargs = dict(request_kwargs or {})
    parts: list[str] = []
    for key in sorted(spec.model_identity_extra_env_keys):
        if key in extra:
            parts.append(f"env::{key}={extra[key]}")
    for key in sorted(spec.model_identity_request_kwargs):
        if key in kwargs:
            parts.append(f"kwarg::{key}={_stringify_for_key(kwargs[key])}")
    if not parts:
        return "default"
    return "|".join(parts)


def _stringify_for_key(value: object) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return repr(value)
    if isinstance(value, Mapping):
        return "{" + ",".join(
            f"{k!r}:{_stringify_for_key(v)}" for k, v in sorted(value.items())
        ) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stringify_for_key(item) for item in value) + "]"
    return repr(value)


__all__ = [
    "DEFAULT_PERSISTENT_HEARTBEAT_INTERVAL_SECONDS",
    "DEFAULT_PERSISTENT_HEARTBEAT_STALE_SECONDS",
    "DEFAULT_PERSISTENT_IDLE_REAPER_INTERVAL_SECONDS",
    "DEFAULT_PERSISTENT_IDLE_TIMEOUT_SECONDS",
    "DEFAULT_PERSISTENT_KILL_GRACE_SECONDS",
    "DEFAULT_PERSISTENT_REQUEST_POLL_SECONDS",
    "DEFAULT_PERSISTENT_TERMINATE_GRACE_SECONDS",
    "PARENT_RESULT_FILE_NAME",
    "PERSISTENT_WORKER_DIR_PREFIX",
    "PersistentInferenceError",
    "PersistentInferenceManager",
    "PersistentInferenceRequest",
    "PersistentInferenceResponse",
    "WorkerKey",
    "build_worker_dir_name",
    "derive_worker_model_key",
    "dispatch_persistent_inference",
    "evict_idle_default_workers",
    "get_default_manager",
    "reset_default_manager_for_tests",
]
