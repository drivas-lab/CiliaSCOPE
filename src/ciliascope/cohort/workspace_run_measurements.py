"""Match workspace runs to measurements by experiment identifier.

The experiment slot and the latest complete or partial measurement share
an identifier even if the run has since been renamed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.cohort.measured_cohort_ledger import (
    MeasuredCohort,
    measured_cohort_from_dir,
    read_measurement_run_ledger,
)
from ciliascope.cohort.workspace_runs import WorkspaceRun, workspace_runs

NOT_MEASURED_REASON = "Not measured yet. Measure it on the Measure tab."


@dataclass(frozen=True)
class RunMeasurement:
    """Workspace run paired with its latest registered measurement and slot
    ``experiment_id``.
    """

    run: WorkspaceRun
    measurement: MeasuredCohort | None
    """The run's latest settled measurement; ``None`` when it has none."""
    experiment_id: str | None = None
    """The experiment identity the run's slot records; every measurement of the
    run records the same one. ``None`` when the slot's record cannot be read."""

    @property
    def unavailable_reason(self) -> str | None:
        """Why the run cannot be added to a comparison, or ``None`` when it can."""

        if self.measurement is None:
            return NOT_MEASURED_REASON
        return self.measurement.unavailable_reason

    @property
    def label(self) -> str:
        """The run's name, then how many images were measured and when."""

        if self.measurement is None:
            return f"{self.run.name} · not measured"
        return replace(self.measurement, cohort_name=self.run.name).display_label


def workspace_run_measurements(workspace_root: str | Path) -> tuple[RunMeasurement, ...]:
    """Pair every workspace run (in activity order) with its registered measurement by
    ``experiment_id``, including runs not yet measured.

    Raises ``InputRefusal`` or ``OSError`` if the measurement-run ledger is invalid
    or unreadable.
    """

    by_experiment = {
        entry.experiment_id: entry
        for entry in read_measurement_run_ledger(workspace_root)
        if entry.experiment_id is not None
    }
    result = []
    for run in workspace_runs(workspace_root):
        experiment_id = _experiment_id(run.store_dir)
        entry = by_experiment.get(experiment_id) if experiment_id is not None else None
        result.append(
            RunMeasurement(
                run,
                None
                if entry is None
                else measured_cohort_from_dir(
                    entry.result_dir,
                    experiment_id=entry.experiment_id,
                    experiment_name=entry.experiment_name,
                ),
                experiment_id,
            )
        )
    return tuple(result)


def _experiment_id(store_dir: Path) -> str | None:
    try:
        return ExperimentMetadataStore(store_dir).read().experiment_id
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return None


def current_run_names(offered: tuple[RunMeasurement, ...]) -> dict[str, str]:
    """Map each nonempty ``experiment_id`` in ``offered`` to its current ``run.name``,
    independent of labels captured at measurement time.
    """

    return {item.experiment_id: item.run.name for item in offered if item.experiment_id}


__all__ = [
    "NOT_MEASURED_REASON",
    "RunMeasurement",
    "current_run_names",
    "workspace_run_measurements",
]
