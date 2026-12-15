"""Memory preflight gating and structured failure classification for supervised
inference runs.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class InferenceFailureReport:
    """Classified failure record for one supervised model run."""

    failure_kind: str
    user_message: str
    detail_message: str
    exception_type: str | None = None

    def to_summary_fields(self) -> dict[str, object]:
        return {
            "failure_kind": self.failure_kind,
            "user_message": self.user_message,
            "detail_message": self.detail_message,
            "exception_type": self.exception_type,
        }


def classify_inference_failure(
    *,
    runner_label: str,
    process_status: str,
    timed_out: bool,
    exit_code: int,
    elapsed_seconds: float,
    child_payload: Mapping[str, Any] | None = None,
    parent_message: str | None = None,
    stderr_excerpt: str | None = None,
    stderr_log_path: str | None = None,
) -> InferenceFailureReport:
    """Classify the first matching failure for the run summary. Give cancellation,
    preflight refusal and timeout priority over downstream errors. Infer a native
    runtime conflict or killed process only without a child result.
    """

    label = _clean_label(runner_label)
    child = child_payload or {}
    exception_type = _text_or_none(child.get("exception_type"))
    child_message = _text_or_none(child.get("message"))
    detail = _detail_message(
        parent_message=parent_message,
        child_message=child_message,
        exception_type=exception_type,
        process_status=process_status,
        exit_code=exit_code,
        elapsed_seconds=elapsed_seconds,
    )

    if parent_message and "user_cancelled" in parent_message:
        return InferenceFailureReport(
            failure_kind="user_cancelled",
            user_message=(
                f"{label} was cancelled; current annotations were "
                "left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if parent_message and "preflight_refused" in parent_message:
        return InferenceFailureReport(
            failure_kind="preflight_refused",
            user_message=_preflight_refusal_user_message(label, parent_message),
            detail_message=detail,
            exception_type=exception_type,
        )
    if timed_out or process_status == "timeout":
        return InferenceFailureReport(
            failure_kind="timeout",
            user_message=(
                f"{label} timed out and was stopped; current annotations were "
                "left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if _is_containment_failure(exception_type, child_message, parent_message):
        return InferenceFailureReport(
            failure_kind="containment_failed",
            user_message=(
                f"{label} safety limits could not be verified before running; "
                "current annotations were left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if _is_resource_exhaustion(exception_type, child_message, parent_message):
        return InferenceFailureReport(
            failure_kind="resource_exhausted",
            user_message=(
                f"{label} ran out of memory; current annotations were left "
                "unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    provenance = _provenance_failure_name(parent_message, child_message)
    if provenance is not None:
        return InferenceFailureReport(
            failure_kind="invalid_provenance",
            user_message=(
                f"{label} returned invalid {provenance} provenance; current "
                "annotations were left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if _is_bad_output(parent_message, child_message):
        return InferenceFailureReport(
            failure_kind="bad_output",
            user_message=(
                f"{label} returned an invalid prediction; current annotations "
                "were left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if _is_dependency_failure(exception_type, child_message, parent_message):
        return InferenceFailureReport(
            failure_kind="dependency_unavailable",
            user_message=(
                f"{label} dependencies are unavailable; current annotations "
                "were left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    if child_payload is None and _is_process_killed(exit_code):
        conflict_kind = _native_runtime_conflict_class(stderr_excerpt)
        if conflict_kind is not None:
            return InferenceFailureReport(
                failure_kind="native_runtime_conflict",
                user_message=_native_runtime_conflict_user_message(
                    label, conflict_kind, stderr_log_path
                ),
                detail_message=detail,
                exception_type=exception_type,
            )
        return InferenceFailureReport(
            failure_kind="process_killed",
            user_message=(
                f"{label} was killed before it could report a model error; "
                "current annotations were left unchanged."
            ),
            detail_message=detail,
            exception_type=exception_type,
        )
    return InferenceFailureReport(
        failure_kind="child_process_failed",
        user_message=f"{label} failed; current annotations were left unchanged.",
        detail_message=detail,
        exception_type=exception_type,
    )


@dataclass(frozen=True)
class DeviceInfo:
    """Parent-decided device record used by the harness and provenance."""

    kind: str  # "cuda" | "mps" | "cpu"
    label: str  # human-readable device id


_DEFAULT_PEAK_MEMORY_FUDGE = 8


def estimate_peak_memory_default(
    image_shapes: tuple[tuple[int, ...], ...],
    dtype: np.dtype,
) -> int:
    """Default peak-memory heuristic in bytes: ``sum(prod(shape)) * dtype.itemsize * 8``
    across all input shapes.
    """

    total_pixels = sum(
        int(np.prod(shape)) if shape else 0 for shape in image_shapes
    )
    return total_pixels * int(dtype.itemsize) * _DEFAULT_PEAK_MEMORY_FUDGE


@dataclass(frozen=True)
class PreflightDecision:
    """Outcome of the preflight resource gate consulted before spawn."""

    kind: str  # "ok" | "warn" | "refuse"
    estimate_bytes: int
    available_bytes: int
    user_message: str | None

    @classmethod
    def ok(cls, *, estimate_bytes: int, available_bytes: int) -> PreflightDecision:
        return cls(
            kind="ok",
            estimate_bytes=estimate_bytes,
            available_bytes=available_bytes,
            user_message=None,
        )

    @classmethod
    def warn(cls, *, estimate_bytes: int, available_bytes: int) -> PreflightDecision:
        return cls(
            kind="warn",
            estimate_bytes=estimate_bytes,
            available_bytes=available_bytes,
            user_message=(
                f"Estimated {estimate_bytes / 1e9:.2f} GB needed; "
                f"{available_bytes / 1e9:.2f} GB available."
            ),
        )

    @classmethod
    def refuse(cls, *, estimate_bytes: int, available_bytes: int) -> PreflightDecision:
        return cls(
            kind="refuse",
            estimate_bytes=estimate_bytes,
            available_bytes=available_bytes,
            user_message=(
                f"Estimated {estimate_bytes / 1e9:.2f} GB needed but only "
                f"{available_bytes / 1e9:.2f} GB is available; run was not started."
            ),
        )


_PREFLIGHT_REFUSE_FACTOR = 2.0  # Refuse estimates above twice the free memory.


def _free_host_memory_bytes() -> int:
    import psutil

    return int(psutil.virtual_memory().available)


def _free_device_memory_bytes() -> int:
    torch_cuda = sys.modules.get("torch.cuda")
    if torch_cuda is None:
        raise RuntimeError("torch.cuda is not already loaded")
    mem_get_info = getattr(torch_cuda, "mem_get_info", None)
    if not callable(mem_get_info):
        raise RuntimeError("torch.cuda.mem_get_info is unavailable")
    free, _ = mem_get_info()
    return int(free)


def preflight(
    *,
    image_shapes: tuple[tuple[int, ...], ...],
    dtype: np.dtype,
    device: DeviceInfo,
    estimate_peak_memory: Callable[
        [tuple[tuple[int, ...], ...], np.dtype], int
    ],
) -> PreflightDecision:
    """Compare estimated peak bytes against available memory and return ``ok`` (``<=
    avail``), ``warn`` (``<= 2 * avail``), or ``refuse`` (``> 2 * avail``).

    Uses ``torch.cuda.mem_get_info`` when ``device.kind == "cuda"`` and
    ``torch.cuda`` is already imported, otherwise host available RAM.
    """

    if device.kind == "cuda":
        try:
            available = _free_device_memory_bytes()
        except Exception:
            available = _free_host_memory_bytes()
    else:
        available = _free_host_memory_bytes()
    estimate = int(estimate_peak_memory(image_shapes, dtype))
    if estimate <= available:
        return PreflightDecision.ok(
            estimate_bytes=estimate, available_bytes=available
        )
    if estimate > available * _PREFLIGHT_REFUSE_FACTOR:
        return PreflightDecision.refuse(
            estimate_bytes=estimate, available_bytes=available
        )
    return PreflightDecision.warn(
        estimate_bytes=estimate, available_bytes=available
    )


def _clean_label(value: str) -> str:
    label = str(value).strip()
    return label or "Model run"


def _preflight_refusal_user_message(label: str, parent_message: str) -> str:
    prefix, separator, reason = parent_message.partition(":")
    if prefix.strip() != "preflight_refused" or not separator:
        return f"{label} was refused before launch; run was not started."
    reason = reason.strip()
    if reason.startswith("estimate="):
        return (
            f"{label} would require more memory than is available; "
            "run was not started."
        )
    if reason:
        return f"{label} is not available: {reason}; run was not started."
    return f"{label} was refused before launch; run was not started."


def _text_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _detail_message(
    *,
    parent_message: str | None,
    child_message: str | None,
    exception_type: str | None,
    process_status: str,
    exit_code: int,
    elapsed_seconds: float,
) -> str:
    if parent_message and child_message and parent_message != child_message:
        return f"{parent_message}; child reported: {child_message}"
    if parent_message:
        return parent_message
    if child_message:
        if exception_type:
            return f"{exception_type}: {child_message}"
        return child_message
    return (
        f"process status={process_status}, exit_code={exit_code}, "
        f"elapsed_seconds={elapsed_seconds:.3f}"
    )


def _is_containment_failure(
    exception_type: str | None,
    child_message: str | None,
    parent_message: str | None,
) -> bool:
    text = _combined_text(exception_type, child_message, parent_message)
    return "containmentverificationerror" in text or "cpu containment" in text


def _is_resource_exhaustion(
    exception_type: str | None,
    child_message: str | None,
    parent_message: str | None,
) -> bool:
    text = _combined_text(exception_type, child_message, parent_message)
    markers = (
        "out of memory",
        "can't allocate memory",
        "cannot allocate memory",
        "cuda error: out of memory",
        "cublas_status_alloc_failed",
        "resource exhausted",
        "defaultcpuallocator",
    )
    return any(marker in text for marker in markers)


def _is_dependency_failure(
    exception_type: str | None,
    child_message: str | None,
    parent_message: str | None,
) -> bool:
    text = _combined_text(exception_type, child_message, parent_message)
    return any(
        marker in text
        for marker in (
            "modulenotfounderror",
            "importerror",
            "cuda_or_mps",
            "missing runtime dependencies",
            "filenotfounderror",
            "no module named",
            "no such file or directory",
            "not importable",
            "failed to start",
            "requires the '",
            "requires the \"",
            "requires cuda",
            "requires apple silicon mps",
            "requires cuda or apple silicon mps",
        )
    )


def _provenance_failure_name(
    parent_message: str | None,
    child_message: str | None,
) -> str | None:
    text = _combined_text(parent_message, child_message)
    if "source-model provenance" in text or "source_model_id" in text:
        return "source-model"
    if "device provenance" in text or "device_label" in text:
        return "device"
    return None


def _is_bad_output(parent_message: str | None, child_message: str | None) -> bool:
    text = _combined_text(parent_message, child_message)
    markers = (
        "invalid prediction",
        "labels do not match input shape",
        "expected uint16",
        "labels output could not be read",
        "unexpected inference kind",
        "unexpected runner id",
        "invalid device provenance",
        "invalid source-model provenance",
        "invalid elapsed_seconds",
        "did not write its result yaml",
        "did not rewrite output_labels_path",
        "result yaml was invalid",
        "reported failed inference",
    )
    return any(marker in text for marker in markers)


_NATIVE_RUNTIME_CONFLICT_MARKERS: tuple[tuple[str, str], ...] = (
    # OpenMP double-init: typically two libomp.dylib copies from
    # different channels (conda-forge env libomp vs PyPI-wheel-bundled
    # libomp). Aborts before any model code runs.
    ("omp: error #15", "OpenMP"),
    ("multiple copies of the openmp runtime", "OpenMP"),
    # protobuf double-link: conda libprotobuf vs a bundled-in-wheel
    # libprotobuf (typically TensorFlow's). Aborts on first symbol use.
    ("libprotobuf", "protobuf"),
    ("protobuf", "protobuf"),
    # macOS dyld errors when a vendored dylib references a symbol the
    # env's resident copy of the same lib doesn't expose. Same shape as
    # the openmp case but surfaced by the loader instead of the runtime.
    ("symbol not found", "shared library"),
    ("library not loaded", "shared library"),
    ("image not found", "shared library"),
)


def _native_runtime_conflict_class(stderr_excerpt: str | None) -> str | None:
    if not stderr_excerpt:
        return None
    text = stderr_excerpt.casefold()
    for marker, kind in _NATIVE_RUNTIME_CONFLICT_MARKERS:
        if marker in text:
            return kind
    return None


def _native_runtime_conflict_user_message(
    label: str, conflict_kind: str, stderr_log_path: str | None
) -> str:
    head = (
        f"{label} aborted on a {conflict_kind} runtime conflict in the "
        "CiliaSCOPE environment before it could run; current annotations "
        "were left unchanged."
    )
    if stderr_log_path:
        return f"{head} See {stderr_log_path} for the full message."
    return head


def _is_process_killed(exit_code: int) -> bool:
    if exit_code < 0:
        return True
    # POSIX shells report SIGKILL as 128 + 9. SIGTERM is also a
    # supervisor/OS stop rather than a Python exception from the model.
    if exit_code in {137, 143}:
        return True
    # Windows NTSTATUS hard-failure values occupy the high 0xC0000000
    # range; 0xC0000017 is STATUS_NO_MEMORY.
    return exit_code >= 0xC0000000


def _combined_text(*parts: object) -> str:
    return " ".join(str(part) for part in parts if part is not None).casefold()


__all__ = [
    "DeviceInfo",
    "InferenceFailureReport",
    "PreflightDecision",
    "classify_inference_failure",
    "estimate_peak_memory_default",
    "preflight",
]
