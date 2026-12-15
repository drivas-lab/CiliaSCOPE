"""Inspect training runs under a root folder to list unfinished runs, set them aside,
and estimate epoch pace from finished runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.training_job import CILIUM_NNUNET, TrainingJob
from ciliascope.training.jobs.run_directory import RunDirectory, read_state, write_state


@dataclass(frozen=True)
class RunSummary:
    """Summary of one run directory from its ``job.yaml`` and ``run_state.yaml``.

    Unreadable jobs leave ``kind``, ``model_name``, ``epochs``, ``training_images``,
    and ``resumable_from_epoch`` as ``None`` while recording the error in
    ``unreadable``.
    """

    run_dir: Path
    kind: str | None
    model_name: str | None
    epochs: int | None
    training_images: int | None
    status: str
    phase: str | None
    detail: str | None
    resumable_from_epoch: int | None
    training_seconds: float | None
    updated: str | None
    unreadable: str | None = None

    @property
    def resumable(self) -> bool:
        """Readable, stopped or failed, and with an epoch to resume from."""
        return (
            self.unreadable is None
            and self.status in ("stopped", "failed")
            and self.resumable_from_epoch is not None
        )

    @property
    def unfinished(self) -> bool:
        """Stopped or failed, and either resumable or unreadable, so the user decides what to do with it."""

        return self.resumable or (
            self.unreadable is not None and self.status in ("stopped", "failed")
        )


def _summaries(runs_root: Path) -> list[RunSummary]:
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        return []
    found = []
    for child in sorted(runs_root.iterdir()):
        try:
            run = RunDirectory.open_existing(child)
            state = read_state(run)
        except Exception:  # not a run folder: nothing to offer
            continue
        seconds = state.get("training_seconds")
        try:
            job = TrainingJob.read_yaml(run.job_path)
        except Exception as error:
            found.append(RunSummary(
                run_dir=child, kind=None, model_name=None, epochs=None, training_images=None,
                status=state["status"], phase=state.get("phase"), detail=state.get("detail"),
                resumable_from_epoch=None,
                training_seconds=None if seconds is None else float(seconds), updated=state.get("updated"),
                unreadable=str(error)))
            continue
        held_out = set(job.evaluation.held_out_image_keys)
        found.append(RunSummary(
            run_dir=child, kind=job.kind, model_name=job.model_name, epochs=job.epochs,
            training_images=len(job.packages) - len(held_out),
            status=state["status"], phase=state.get("phase"), detail=state.get("detail"),
            resumable_from_epoch=state.get("resumable_from_epoch") if state.get("resumable") else None,
            training_seconds=None if seconds is None else float(seconds), updated=state.get("updated")))
    return found


def unfinished_runs(runs_root: str | Path) -> tuple[RunSummary, ...]:
    """Return stopped or failed runs under ``runs_root`` that are resumable or
    unreadable, most recently updated first, skipping non-run subfolders.
    """

    runs = [run for run in _summaries(Path(runs_root)) if run.unfinished]
    return tuple(sorted(runs, key=lambda run: run.updated or "", reverse=True))


def set_aside(run_dir: str | Path) -> None:
    """Mark a stopped or failed run ``set_aside`` and non-resumable in
    ``run_state.yaml`` without deleting files. Raises ``FileNotFoundError`` if
    missing or ``ValueError`` for other statuses.
    """

    run = RunDirectory.open_existing(run_dir)
    state = read_state(run)
    if state["status"] not in ("stopped", "failed"):
        raise ValueError(f"only a stopped or failed run is set aside; {run_dir} is {state['status']}")
    write_state(run, status="set_aside", phase=state.get("phase"), detail=state.get("detail"))


def estimated_training_seconds(runs_root: str | Path, kind: str, *, epochs: int,
                               training_images: int) -> float | None:
    """Estimate training duration in seconds from the most recent finished run of
    ``kind`` under ``runs_root``, or ``None`` if none exists. Cilium nnU-Net runs
    scale by epochs alone (fixed iterations per epoch). Nucleus Cellpose-SAM runs
    scale by ``epochs * training_images``.
    """

    finished = [run for run in _summaries(Path(runs_root))
                if run.unreadable is None and run.kind == kind and run.status == "finished"
                and run.training_seconds]
    if not finished:
        return None
    latest = max(finished, key=lambda run: run.updated or "")
    per_epoch = latest.training_seconds / latest.epochs
    if kind == CILIUM_NNUNET:
        return per_epoch * epochs
    return per_epoch / max(latest.training_images, 1) * training_images * epochs


__all__ = ["RunSummary", "estimated_training_seconds", "set_aside", "unfinished_runs"]
