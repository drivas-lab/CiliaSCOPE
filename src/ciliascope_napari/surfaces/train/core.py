"""The headless training functions the Train tab calls, gathered so a test can stand one in.

Every count, split, check, estimate and verdict the tab shows comes from these
functions in ``ciliascope.training``; the tab only renders what they return.
The training packages are imported on first use, so a copy of CiliaSCOPE
installed without PyTorch still opens the Workbench.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.util import find_spec

# Said to the person who opens Train; whoever installs CiliaSCOPE adds the
# PyTorch build for the computer's GPU (pytorch.org/get-started/locally).
TRAINING_NOT_INSTALLED = (
    "Training isn't installed in this copy of CiliaSCOPE: it needs PyTorch for this computer's GPU. "
    "Ask whoever installed CiliaSCOPE to add it."
)


def training_unavailable_reason() -> str | None:
    """Why nothing can train in this copy of CiliaSCOPE, or ``None`` when the training packages are present."""

    if find_spec("torch") is None:
        return TRAINING_NOT_INSTALLED
    return None


def _core(module: str, name: str) -> Callable:
    def call(*args, **kwargs):
        from importlib import import_module

        return getattr(import_module(module), name)(*args, **kwargs)

    call.__name__ = name
    return call


@dataclass(frozen=True)
class TrainingCore:
    """The core calls behind the Train tab."""

    unavailable_reason: Callable[[], str | None] = training_unavailable_reason
    installed_bases: Callable = field(default=_core("ciliascope.training.jobs.job_builder", "installed_bases"))
    channel_choices: Callable = field(default=_core("ciliascope.training.jobs.plan", "channel_choices"))
    plan_training: Callable = field(default=_core("ciliascope.training.jobs.plan", "plan_training"))
    draw_seed: Callable = field(default=_core("ciliascope.training.jobs.plan", "draw_seed"))
    run_training_job: Callable = field(default=_core("ciliascope.training.jobs.runner", "run_training_job"))
    resume_training_job: Callable = field(default=_core("ciliascope.training.jobs.runner", "resume_training_job"))
    unfinished_runs: Callable = field(default=_core("ciliascope.training.jobs.run_history", "unfinished_runs"))
    set_aside: Callable = field(default=_core("ciliascope.training.jobs.run_history", "set_aside"))
    read_comparison: Callable = field(default=_core("ciliascope.training.jobs.held_out", "read_comparison"))
    baseline_line: Callable = field(default=_core("ciliascope.training.jobs.held_out", "baseline_line"))


__all__ = ["TRAINING_NOT_INSTALLED", "TrainingCore", "training_unavailable_reason"]
