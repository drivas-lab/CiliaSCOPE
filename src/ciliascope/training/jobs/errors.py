"""How a training run ends when it does not produce a model."""

from __future__ import annotations

from pathlib import Path


class TrainingRefused(ValueError):
    """The job or its data cannot train; nothing was started."""


class TrainingStopped(RuntimeError):
    """Training was cancelled or hit its time limit. ``run_dir`` and
    ``resumable_from_epoch`` (``None`` if non-resumable) record resume state.
    """

    def __init__(self, message: str, *, run_dir: Path, resumable_from_epoch: int | None) -> None:
        super().__init__(message)
        self.run_dir = Path(run_dir)
        self.resumable_from_epoch = resumable_from_epoch


class TrainingFailed(RuntimeError):
    """Training started and failed. ``run_dir`` locates the run and ``reason`` carries a
    plain-language summary without paths or exit codes.
    """

    def __init__(self, message: str, *, run_dir: Path, reason: str | None = None) -> None:
        super().__init__(message)
        self.run_dir = Path(run_dir)
        self.reason = reason


def cause_in_words(error: BaseException) -> str:
    """Format a wrapped error for user-facing refusals, reducing ``OSError`` with
    ``strerror`` to ``"<filename>: <strerror>"`` (or ``strerror`` alone).
    """

    if isinstance(error, OSError) and error.strerror:
        name = Path(error.filename).name if error.filename else ""
        return f"{name}: {error.strerror}" if name else str(error.strerror)
    return str(error)


__all__ = ["TrainingFailed", "TrainingRefused", "TrainingStopped", "cause_in_words"]
