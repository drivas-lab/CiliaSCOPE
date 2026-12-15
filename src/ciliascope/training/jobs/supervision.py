"""Monitor training children via work-tree file activity (``SILENCE_BUDGET_SECONDS =
1800 s``) and trainer log parsing.

Cellpose ``train_seg`` (4.2.1.1) logs only epochs 0, 5, 10, 20, ..., so nucleus
progress advances in steps.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

SILENCE_BUDGET_SECONDS = 1800.0
_DECIMAL = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?")
_CELLPOSE_EPOCH = re.compile(
    r"^(?P<epoch>\d+), train_loss=(?P<loss>[-+0-9.eE]+), test_loss=[-+0-9.eE]+, LR=[-+0-9.eE]+, "
    r"time (?P<time>[-+0-9.eE]+)s$"
)


@dataclass(frozen=True)
class EpochRecord:
    """Parsed trainer log entry for one 0-based epoch (``train_loss``, per-class
    ``pseudo_dice``, and duration or cumulative ``seconds``).
    """

    epoch: int
    train_loss: float | None = None
    pseudo_dice: tuple[float, ...] | None = None
    seconds: float | None = None


@dataclass(frozen=True)
class TrainingProgress:
    """Progress snapshot naming ``phase``, latest logged ``epoch``, ``total_epochs``,
    ``train_loss``, ``pseudo_dice_on_training_patches`` (training-patch fit on fold
    ``all``), and remaining-time estimate.
    """

    phase: str
    epoch: int | None
    total_epochs: int
    train_loss: float | None = None
    pseudo_dice_on_training_patches: tuple[float, ...] | None = None
    seconds_per_epoch: float | None = None
    seconds_remaining: float | None = None


def parse_nnunet_log(text: str) -> list[EpochRecord]:
    """Parse ``Epoch <n>`` blocks from an nnU-Net log into ``EpochRecord`` entries,
    ignoring lines before the first epoch.
    """

    records: list[EpochRecord] = []
    current: dict | None = None
    for line in text.splitlines():
        _, sep, message = line.partition(": ")
        if not sep:
            continue
        message = message.strip()
        if message.startswith("Epoch ") and message[len("Epoch "):].strip().isdigit():
            if current is not None:
                records.append(EpochRecord(**current))
            current = {"epoch": int(message[len("Epoch "):].strip())}
        elif current is None:
            continue
        elif message.startswith("train_loss "):
            current["train_loss"] = float(message.split()[1])
        elif message.startswith("Pseudo dice "):
            current["pseudo_dice"] = tuple(float(value) for value in _DECIMAL.findall(message[len("Pseudo dice "):]))
        elif message.startswith("Epoch time: "):
            current["seconds"] = float(message[len("Epoch time: "):].split()[0])
    if current is not None:
        records.append(EpochRecord(**current))
    return records


def parse_cellpose_log(text: str) -> list[EpochRecord]:
    """Parse Cellpose ``train_seg`` epoch lines into ``EpochRecord`` entries with
    ``seconds`` as cumulative elapsed time.
    """

    records = []
    for line in text.splitlines():
        match = _CELLPOSE_EPOCH.match(line.strip())
        if match:
            records.append(EpochRecord(epoch=int(match["epoch"]), train_loss=float(match["loss"]),
                                       seconds=float(match["time"])))
    return records


class WorkTreeActivity:
    """Callable activity probe returning the monotonic-clock timestamp of the most
    recent filesystem mtime increase under ``roots`` (or ``None`` before any file is
    seen). Never compares filesystem mtimes directly against the monotonic clock. It
    throttles recursive walks to ``rescan_seconds``.
    """

    def __init__(self, roots: Sequence[Path], *, rescan_seconds: float = 5.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.roots = tuple(Path(root) for root in roots)
        self.rescan_seconds = float(rescan_seconds)
        self._clock = clock
        self._newest_mtime: float | None = None
        self._seen_at: float | None = None
        self._last_scan: float | None = None

    def _newest(self) -> float | None:
        newest = None
        for root in self.roots:
            if not root.exists():
                continue
            for dirpath, _dirnames, filenames in os.walk(root):
                for name in filenames:
                    try:
                        mtime = os.stat(os.path.join(dirpath, name)).st_mtime
                    except OSError:
                        continue
                    if newest is None or mtime > newest:
                        newest = mtime
        return newest

    def __call__(self) -> float | None:
        now = self._clock()
        if self._last_scan is not None and now - self._last_scan < self.rescan_seconds:
            return self._seen_at
        self._last_scan = now
        newest = self._newest()
        if newest is not None and (self._newest_mtime is None or newest > self._newest_mtime):
            self._newest_mtime = newest
            self._seen_at = now
        return self._seen_at


def _newest_log(root: Path, pattern: str) -> Path | None:
    logs = [path for path in root.rglob(pattern) if path.is_file()] if root.exists() else []
    return max(logs, key=lambda path: path.stat().st_mtime) if logs else None


class ProgressReporter:
    """Poll ``phase_reader`` and the newest matching trainer log under ``log_root``,
    emitting ``TrainingProgress`` updates when state changes. When
    ``cumulative_seconds`` is true (Cellpose), computes ``seconds_per_epoch`` as
    ``seconds / (epoch + 1)``. Otherwise, averages per-epoch durations.
    """

    def __init__(self, *, phase_reader: Callable[[], str | None], log_root: Path, log_pattern: str,
                 parser: Callable[[str], list[EpochRecord]], total_epochs: int,
                 emit: Callable[[TrainingProgress], None], cumulative_seconds: bool = False) -> None:
        self._phase_reader = phase_reader
        self._log_root = Path(log_root)
        self._log_pattern = log_pattern
        self._parser = parser
        self._total = int(total_epochs)
        self._emit = emit
        self._cumulative = cumulative_seconds
        self._last_log_state: tuple[Path, float, int] | None = None
        self._records: list[EpochRecord] = []
        self._last: TrainingProgress | None = None

    def poll(self) -> None:
        """Read the current phase (and newest log in ``train`` when its path, mtime, or
        size changed) and emit a progress update if it differs from the last.
        """
        phase = self._phase_reader()
        if phase is None:
            return
        if phase == "train":
            log = _newest_log(self._log_root, self._log_pattern)
            if log is not None:
                stat = log.stat()
                state = (log, stat.st_mtime, stat.st_size)
                if state != self._last_log_state:
                    self._last_log_state = state
                    self._records = self._parser(log.read_text(encoding="utf-8", errors="replace"))
        report = self.progress(phase)
        if report != self._last:
            self._last = report
            self._emit(report)

    def progress(self, phase: str) -> TrainingProgress:
        """The report for ``phase`` from the epoch records last parsed."""
        if phase != "train" or not self._records:
            return TrainingProgress(phase=phase, epoch=None, total_epochs=self._total)
        latest = self._records[-1]
        finished = [record for record in self._records if record.seconds is not None]
        per_epoch = None
        if finished:
            if self._cumulative:
                per_epoch = finished[-1].seconds / (finished[-1].epoch + 1)
            else:
                per_epoch = sum(record.seconds for record in finished) / len(finished)
        last_complete = next((r for r in reversed(self._records) if r.train_loss is not None), None)
        remaining = None if per_epoch is None else max(0, self._total - latest.epoch) * per_epoch
        return TrainingProgress(
            phase=phase,
            epoch=latest.epoch,
            total_epochs=self._total,
            train_loss=None if last_complete is None else last_complete.train_loss,
            pseudo_dice_on_training_patches=None if last_complete is None else last_complete.pseudo_dice,
            seconds_per_epoch=per_epoch,
            seconds_remaining=remaining,
        )


__all__ = [
    "EpochRecord",
    "ProgressReporter",
    "SILENCE_BUDGET_SECONDS",
    "TrainingProgress",
    "WorkTreeActivity",
    "parse_cellpose_log",
    "parse_nnunet_log",
]
