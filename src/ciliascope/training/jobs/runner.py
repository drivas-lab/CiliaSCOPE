"""Single entry point to run or resume cilium nnU-Net and nucleus Cellpose-SAM training
jobs.
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_lineage import HeldOutSummary
from ciliascope.contracts.training_job import (
    CILIUM_NNUNET,
    MAX_SEED,
    TrainingJob,
    TrainingJobError,
)
from ciliascope.io.yaml_files import write_yaml
from ciliascope.training.jobs._common import ProgressCallback
from ciliascope.training.jobs.errors import TrainingFailed, TrainingRefused, TrainingStopped, cause_in_words
from ciliascope.training.jobs.run_directory import RunDirectory, read_phase, read_state, write_state


@dataclass(frozen=True)
class TrainingResult:
    """Outputs of a completed training run: ``run_dir``, ``profile_id``,
    ``target_role``, ``model_dir``, ``record_path``, optional ``installed_dir``, and
    optional ``held_out_comparison``.
    """

    run_dir: Path
    profile_id: str
    target_role: str
    # The model as the run trained and packed it, inside the run folder.
    model_dir: Path
    record_path: Path
    # Where the model was installed for Find objects and later runs to load it.
    installed_dir: Path | None = None
    # Absent when the job trained on every image and so held nothing out.
    held_out_comparison: HeldOutSummary | None = None

    def comparison_line(self) -> str | None:
        """What the held-out comparison found, in one sentence; ``None`` when nothing was held out."""

        if self.held_out_comparison is None:
            return None
        if self.held_out_comparison.status == "incomplete":
            return f"held-out comparison incomplete: {self.held_out_comparison.detail}"
        from ciliascope.training.jobs.held_out import read_comparison

        return read_comparison(self.run_dir)["summary"]

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "run_dir": str(self.run_dir),
            "profile_id": self.profile_id,
            "target_role": self.target_role,
            "installed_model_dir": None if self.installed_dir is None else str(self.installed_dir),
            "trained_model_dir": str(self.model_dir),
            "run_record": str(self.record_path),
        }
        if self.held_out_comparison is not None:
            payload["held_out_comparison"] = self.held_out_comparison.to_dict()
        return payload


def _dispatch(job: TrainingJob, run: RunDirectory, *, progress, cancel, continue_training: bool) -> TrainingResult:
    try:
        return _dispatch_by_kind(job, run, progress=progress, cancel=cancel, continue_training=continue_training)
    except (TrainingRefused, TrainingStopped, TrainingFailed):
        raise
    except Exception as error:
        # Anything the paths did not anticipate still ends the run with a state
        # that says so, rather than one that reads "running" for good.
        # The state's detail is shown to the person when the run is offered
        # for resuming, so it says what happened in plain words; the error
        # itself is recorded beside it and travels with the raised failure.
        write_state(run, status="failed", phase=read_phase(run), detail="an unexpected error stopped it",
                    error=error)
        raise TrainingFailed(f"training failed: {type(error).__name__}: {error}", run_dir=run.root) from error


def _dispatch_by_kind(job: TrainingJob, run: RunDirectory, *, progress, cancel,
                      continue_training: bool) -> TrainingResult:
    if job.kind == CILIUM_NNUNET:
        from ciliascope.training.jobs.cilium_nnunet import run_cilium_job

        result = run_cilium_job(job, run, progress=progress, cancel=cancel, continue_training=continue_training)
        model_dir = result.pack_dir
    else:
        from ciliascope.training.jobs.nucleus_cpsam import run_nucleus_job

        result = run_nucleus_job(job, run, progress=progress, cancel=cancel)
        model_dir = result.checkpoint_path.parent
    from ciliascope.inference.profiles.model_profile_store import clear_profile_cache, resolve_profile

    clear_profile_cache()
    installed = resolve_profile(job.target_role, result.profile_id).model_dir
    return TrainingResult(run_dir=run.root, profile_id=result.profile_id, target_role=job.target_role,
                          model_dir=model_dir, record_path=result.record_path,
                          installed_dir=None if installed is None else Path(installed),
                          held_out_comparison=result.held_out_comparison)


def run_training_job(
    job: TrainingJob,
    *,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> TrainingResult:
    """Create a fresh run directory at ``job.output_dir``, resolve missing seed
    (``secrets.randbelow(MAX_SEED + 1)``) and local device, write ``job.yaml``,
    train, and install the model. Cleans up created run files on ``TrainingRefused``.
    Unexpected errors record ``status="failed"`` and raise ``TrainingFailed``. It
    also raises ``TrainingStopped`` on cancel or time limit.
    """

    root_existed = Path(job.output_dir).exists()
    try:
        run = RunDirectory.create(job.output_dir)
    except FileExistsError as error:
        raise TrainingRefused(str(error)) from error
    if job.seed is None:
        job = job.with_seed(secrets.randbelow(MAX_SEED + 1))
    if job.device is None:
        from ciliascope.training.jobs import preflight

        # A job written on one computer and run on another trains on the GPU
        # of the one that runs it; the run's copy of the job records which.
        job = job.with_device(preflight.training_device())
    job.write_yaml(run.job_path)
    try:
        return _dispatch(job, run, progress=progress, cancel=cancel, continue_training=False)
    except TrainingRefused:
        # A refused job trained nothing. Its job, state and phase files and
        # working tree are removed, so the corrected job can run in the folder.
        _remove_refused_run(run, remove_root=not root_existed)
        raise


def _remove_refused_run(run: RunDirectory, *, remove_root: bool) -> None:
    import shutil

    for path in (run.job_path, run.state_path, run.phase_path):
        path.unlink(missing_ok=True)
    if run.work_dir.exists():
        shutil.rmtree(run.work_dir)
    if remove_root and run.root.exists() and not any(run.root.iterdir()):
        run.root.rmdir()


def resume_training_job(
    run_dir: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> TrainingResult:
    """Resume a stopped or failed resumable run from its recorded ``job.yaml`` and
    checkpoint, or finish packing/installing if all epochs completed.

    Restores the prior ``run_state.yaml`` if resume checks raise ``TrainingRefused``.
    Also raises ``TrainingStopped`` or ``TrainingFailed``.
    """

    try:
        run = RunDirectory.open_existing(run_dir)
        state = read_state(run)
        job = TrainingJob.read_yaml(run.job_path)
    except (FileNotFoundError, ValueError, TrainingJobError) as error:
        raise TrainingRefused(f"the run {Path(run_dir).name} cannot be resumed: {cause_in_words(error)}") from error
    if state["status"] not in ("stopped", "failed") or not state.get("resumable"):
        reason = state.get("detail") or state["status"]
        raise TrainingRefused(
            f"the run {Path(run_dir).name} cannot be resumed: the run is {state['status']} ({reason})")
    try:
        return _dispatch(job, run, progress=progress, cancel=cancel, continue_training=True)
    except TrainingRefused:
        write_yaml(run.state_path, state)
        raise


__all__ = [
    "TrainingFailed",
    "TrainingRefused",
    "TrainingResult",
    "TrainingStopped",
    "resume_training_job",
    "run_training_job",
]
