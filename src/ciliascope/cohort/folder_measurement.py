"""Folder measurement and registration of complete or partial results.

Each run captures its experiment manifest when the roster becomes fixed.
The snapshot associates the tables with the experiment and grouping
metadata at the start of measurement.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ciliascope.batch.measure import (
    measure_batch,
    refuse_a_folder_without_a_prediction_pass,
)
from ciliascope.batch.field_plan import FolderPlan
from ciliascope.batch.progress import ProgressSink
from ciliascope.batch.records import BatchRunSummary
from ciliascope.batch.straight_through import run_batch
from ciliascope.cohort.experiment_identity import (
    experiment_for_roster,
    experiment_for_run_record,
)
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.cohort.measured_cohort_ledger import (
    MEASURED_COHORT_LEDGER_FILENAME,
    REGISTRABLE_TERMINAL_STATUSES,
    record_measurement_run,
)
from ciliascope.contracts.experiment_metadata import ExperimentMetadata
from ciliascope.io.workspace.ciliaml_workspace import (
    refuse_writing_into_ciliaml_measurement,
    refuse_writing_into_ciliaml_workspace,
)
from ciliascope.measurement.output_files import prepare_empty_measurement_output_directory

REGISTRATION_ERROR_TYPES = (OSError, TypeError, ValueError, yaml.YAMLError)
"""What registering a settled run can raise for a reason a person can act on
(an unreadable or unwritable file, a record that says the run cannot be
listed). Anything else is a defect and propagates."""


@dataclass(frozen=True)
class FolderMeasurement:
    """Register complete and partial runs. Failed or cancelled runs have neither a
    ledger path nor a registration error.
    """

    summary: BatchRunSummary
    tables_dir: Path
    ledger_path: Path | None = None
    registration_error: Exception | None = None

    @property
    def terminal_status(self) -> str:
        """Terminal status reported by the batch."""
        return self.summary.terminal_status

    @property
    def cancelled(self) -> bool:
        """Whether the batch was cancelled."""
        return self.summary.cancelled

    @property
    def registered(self) -> bool:
        """Whether the workspace lists these measurements."""
        return self.ledger_path is not None

    @property
    def not_registered_reason(self) -> str | None:
        """Reason for missing registration, or ``None`` for a registered result."""

        if self.registered:
            return None
        if self.registration_error is not None:
            return str(self.registration_error) or type(self.registration_error).__name__
        return (
            f"The measurement run in {self.tables_dir} did not finish, so it is not "
            "listed for comparison."
        )


def measure_folder(
    packages_dir: str | Path,
    *,
    workspace_root: str | Path,
    profile_path: str | Path,
    tables_dir: str | Path | None = None,
    experiment_store_dir: str | Path | None = None,
    fields: Iterable[tuple[str, str]] | None = None,
    annotator: str | None = None,
    cohort_name: str | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
) -> FolderMeasurement:
    """Snapshot the experiment before measuring existing packages. Write beside packages
    or into a specified empty or absent tables directory. Refuse CiliaML data.
    Complete or partial results replace the previous experiment entry. Registration
    errors leave the tables intact.
    """

    packages = Path(packages_dir)
    refuse_writing_into_ciliaml_workspace(workspace_root)
    refuse_writing_into_ciliaml_measurement(packages)
    if tables_dir is None:
        run_dir = packages
    else:
        run_dir = Path(tables_dir)
        refuse_writing_into_ciliaml_measurement(run_dir)
        prepare_empty_measurement_output_directory(run_dir)
    ExperimentMetadataStore(run_dir).write_snapshot(
        _experiment_at_start(workspace_root, packages, experiment_store_dir)
    )
    summary = measure_batch(
        packages,
        profile_path=profile_path,
        progress=progress,
        progress_events=progress_events,
        should_cancel=should_cancel,
        minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
        confluence_area=confluence_area,
        excluded_edges=excluded_edges,
        minimum_cilium_length_um=minimum_cilium_length_um,
        fields=fields,
        annotator=annotator,
        cohort_name=cohort_name,
        tables_dir=tables_dir,
    )
    return _settled(workspace_root, run_dir, summary)


def run_folders(
    folders: Sequence[str | Path],
    *,
    workspace_root: str | Path,
    output_dir: str | Path,
    cohort_name: str,
    **run_settings: Any,
) -> FolderMeasurement:
    """Predict, package and measure ``folders`` into ``output_dir``, then register
    complete or partial runs in the workspace ledger. Once planning finishes, creates
    or extends the shared experiment manifest for the planned roster and snapshots it
    into ``output_dir`` before the first field runs. Raises ``CiliaMLWriteRefused``
    for a CiliaML workspace or ``RunStopped`` if the batch or manifest snapshot
    aborts, leaving nothing registered. Registration errors in
    ``REGISTRATION_ERROR_TYPES`` are returned on ``FolderMeasurement``.
    """

    refuse_writing_into_ciliaml_workspace(workspace_root)
    run_dir = Path(output_dir)

    def copy_experiment_record(plans: tuple[FolderPlan, ...]) -> None:
        if not plans:
            # No folder planned: there is no experiment to name, and a run
            # that measures nothing settles as failed and is not registered.
            return
        manifest = experiment_for_roster(
            workspace_root,
            folders=[plan.folder for plan in plans],
            roster=[(job.sample_id, job.field_prefix) for plan in plans for job in plan.jobs],
            cohort_name=cohort_name,
        )
        ExperimentMetadataStore(run_dir).write_snapshot(manifest)

    summary = run_batch(
        list(folders),
        output_dir=run_dir,
        cohort_name=cohort_name,
        when_planned=copy_experiment_record,
        **run_settings,
    )
    return _settled(workspace_root, run_dir, summary)


def _settled(
    workspace_root: str | Path, run_dir: Path, summary: BatchRunSummary
) -> FolderMeasurement:
    """Register a run that settled as complete or partial, and say whether it was."""

    if summary.terminal_status not in REGISTRABLE_TERMINAL_STATUSES:
        return FolderMeasurement(summary=summary, tables_dir=run_dir)
    try:
        record_measurement_run(workspace_root, run_dir)
    except REGISTRATION_ERROR_TYPES as error:
        return FolderMeasurement(summary=summary, tables_dir=run_dir, registration_error=error)
    return FolderMeasurement(
        summary=summary,
        tables_dir=run_dir,
        ledger_path=Path(workspace_root) / MEASURED_COHORT_LEDGER_FILENAME,
    )


def _experiment_at_start(
    workspace_root: str | Path,
    packages_dir: Path,
    experiment_store_dir: str | Path | None,
) -> ExperimentMetadata:
    """The folder's experiment record as it stands when the run starts."""

    if experiment_store_dir is not None:
        return ExperimentMetadataStore(experiment_store_dir).read()
    refuse_a_folder_without_a_prediction_pass(packages_dir)
    return experiment_for_run_record(workspace_root, packages_dir)


__all__ = [
    "FolderMeasurement",
    "REGISTRATION_ERROR_TYPES",
    "measure_folder",
    "run_folders",
]
