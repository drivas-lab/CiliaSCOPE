"""Per-field progress events the batch passes report.

A panel that shows one row per field needs the parts of the announcement
(field, index, phase), not a sentence. The event carries the parts and can
also render them as one line for callers that take a string.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass


PHASES = (
    "planning",
    "predicting",
    "measuring",
    "reused",
    "done",
    "failed",
    "skipped",
    "cancelled",
    "summary",
)


@dataclass(frozen=True)
class FieldProgress:
    """One-based field progress including I/O time. An empty sample ID with zero index
    and total denotes the whole run.
    """

    sample_id: str
    index: int
    total: int
    phase: str
    outcome: str | None = None
    detail: str | None = None
    message: str | None = None
    nucleus_count: int | None = None
    cilium_count: int | None = None
    elapsed_seconds: float | None = None
    worker_cold_start: bool | None = None

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"unknown progress phase {self.phase!r}")

    def __str__(self) -> str:
        if not self.sample_id:
            return self.detail or self.phase
        prefix = f"[{self.index}/{self.total}] {self.sample_id}"
        if self.phase == "failed":
            line = f"{prefix}: FAILED ({self.detail})" if self.detail else f"{prefix}: FAILED"
            return f"{line}: {self.message}" if self.message else line
        if self.phase == "reused":
            return f"{prefix}: {self.detail}" if self.detail else f"{prefix}: reused"
        if self.phase == "skipped":
            line = f"{prefix}: skipped ({self.detail})" if self.detail else f"{prefix}: skipped"
            return f"{line}: {self.message}" if self.message else line
        if self.phase == "done" and self.detail:
            return f"{prefix}: {self.detail}"
        return f"{prefix}: {self.phase}"


def estimate_folder_time(
    events: Iterable[FieldProgress], *, remaining: int,
) -> tuple[float, float] | None:
    """Return ``(mean_seconds_per_image, estimated_remaining_seconds)`` from
    positive-time ``done`` events (falling back to timed ``failed`` events until one
    finishes), or ``None`` if none have positive elapsed time.

    Clamps negative ``remaining`` to 0 and drops the first event when ``len > 1`` and
    ``worker_cold_start`` is true so worker startup does not skew the mean.
    """
    timed = [
        event for event in events
        if event.phase in ("done", "failed")
        and event.elapsed_seconds is not None and event.elapsed_seconds > 0
    ]
    worked = [event for event in timed if event.phase == "done"] or timed
    if not worked:
        return None
    if len(worked) > 1 and worked[0].worker_cold_start:
        worked = worked[1:]
    average = sum(event.elapsed_seconds for event in worked) / len(worked)
    return average, average * max(remaining, 0)


ProgressSink = Callable[[FieldProgress], None]


def run_message(text: str, *, phase: str = "planning") -> FieldProgress:
    """A run-level event with no field: planning, cancellation, the closing tally."""

    return FieldProgress(sample_id="", index=0, total=0, phase=phase, detail=text)


def coerce_progress_sink(
    progress: Callable[[str], None] | ProgressSink | None,
    *,
    accepts_events: bool = False,
) -> ProgressSink:
    """Wrap a caller's ``progress`` so the driver always emits events.

    ``accepts_events`` says the callable takes :class:`FieldProgress`;
    otherwise it takes the rendered string, as the CLI's plain printer
    does. ``None`` gives a sink that drops every event.
    """

    if progress is None:
        return lambda event: None
    if accepts_events:
        return progress  # type: ignore[return-value]
    return lambda event: progress(str(event))


def select_progress_sink(
    progress: Callable[[str], None] | None,
    progress_events: ProgressSink | None,
) -> ProgressSink:
    """The sink a driver function emits to: events if given, else rendered text."""

    if progress_events is not None:
        return coerce_progress_sink(progress_events, accepts_events=True)
    return coerce_progress_sink(progress)


__all__ = [
    "PHASES",
    "FieldProgress",
    "ProgressSink",
    "coerce_progress_sink",
    "estimate_folder_time",
    "run_message",
    "select_progress_sink",
]
