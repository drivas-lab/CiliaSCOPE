"""Workspace ledger of settled measurement runs (``measurement-runs-ledger.yaml``),
keyed by experiment. Only runs whose record reports ``complete`` or ``partial`` are
registered. Per-field coverage gaps are read from the run record at listing time,
while failed and cancelled runs are excluded.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from ciliascope.errors import InputRefusal
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace
from ciliascope.io.folder_run_layout import RUN_RECORD_NAME
from ciliascope.batch.records import MEASURED_PACKAGE_KEY
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.io.atomic import atomic_write_text
from ciliascope.io.yaml_files import read_yaml, read_yaml_document
from ciliascope.measurement.results_view import (
    UnmeasuredField,
    load_run_record_coverage,
    record_is_a_prediction_pass,
    unmeasured_images_text,
)
from ciliascope.contracts.measurement_run import (
    MEASUREMENT_RUN_SCHEMA_VERSION,
    RunRecordVersionNotRead,
)
from ciliascope.measurement.run_manifest import MEASUREMENT_RUN_MANIFEST_FILENAME

MEASURED_COHORT_LEDGER_FILENAME = "measurement-runs-ledger.yaml"
REGISTRABLE_TERMINAL_STATUSES = frozenset({"complete", "partial"})


@dataclass(frozen=True)
class MeasurementRunLedgerEntry:
    """One row in the measurement-run ledger.

    ``recorded_result_dir`` preserves the raw path text across platforms and working
    directories without participating in equality comparisons.
    """

    result_dir: Path
    experiment_id: str | None
    experiment_name: str | None
    recorded_result_dir: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class MeasuredCohort:
    """Resolved measurement run with display name, comparison availability and
    partial-run coverage. ``name_source`` is ``"ledger"``, ``"run_record"``, or
    ``"folder"``. ``available`` is ``False`` with ``unavailable_reason`` populated
    when the run manifest is missing or uses an unsupported schema version.
    """

    result_dir: Path
    experiment_id: str | None
    cohort_name: str
    name_source: str  # "ledger", "run_record", or "folder"
    available: bool
    unavailable_reason: str | None
    image_count: int | None = None
    """Images the run measured, from the run manifest."""
    measured_on: str | None = None
    """The measurement date as a person writes it, from the run manifest."""
    planned_image_count: int | None = None
    """Images the run set out to measure, from the run record; the
    difference from ``image_count`` is the gap a partial run carries."""
    unmeasured: tuple[UnmeasuredField, ...] = ()
    """The planned images the run did not measure, with the recorded reason."""

    @property
    def display_label(self) -> str:
        """Cohort name with available image counts and measurement date."""
        parts = [self.cohort_name]
        if self.image_count is not None:
            planned = self.planned_image_count
            if planned is not None and planned > self.image_count:
                parts.append(f"{self.image_count} of {planned} images")
            else:
                parts.append("1 image" if self.image_count == 1 else f"{self.image_count} images")
        if self.measured_on is not None:
            parts.append(f"measured {self.measured_on}")
        return " · ".join(parts)

    @property
    def unmeasured_text(self) -> str:
        """``Not measured: s2 (reason)`` for the gap, or an empty string."""

        return unmeasured_images_text(self.unmeasured)


def _normalized(result_dir: Path | str) -> Path:
    return Path(result_dir).resolve()


def _ledger_row(entry: MeasurementRunLedgerEntry) -> dict[str, str | None]:
    """One entry as the ledger file holds it, its result directory as first recorded."""

    recorded = entry.recorded_result_dir
    return {
        "result_dir": recorded if recorded is not None else str(entry.result_dir),
        "experiment_id": entry.experiment_id,
        "experiment_name": entry.experiment_name,
    }


def _ledger_path(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / MEASURED_COHORT_LEDGER_FILENAME


_LEDGER_UPDATE_LOCK = threading.RLock()
"""Held while one update reads the ledger and writes it back.

A folder measurement registers its run from the thread that measured it,
while the plugin withdraws and reinstates runs from its own thread when a
package changes. Each update rewrites the whole file from what it read, so
two updates interleaved would drop the other's row; held across the read
and the write, the lock lets each update see the one before it."""


def _one_update_at_a_time[**P, R](update: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(update)
    def serialized(*args: P.args, **kwargs: P.kwargs) -> R:
        with _LEDGER_UPDATE_LOCK:
            return update(*args, **kwargs)

    return serialized


def read_measurement_run_ledger(
    workspace_root: Path | str,
) -> tuple[MeasurementRunLedgerEntry, ...]:
    """Read registered runs from ``measurement-runs-ledger.yaml`` in file order,
    returning ``()`` if the file is missing or empty.

    Raises ``InputRefusal`` on invalid YAML, a non-list document, a non-mapping row,
    a missing ``result_dir``, or any blank or non-string text field.
    """

    path = _ledger_path(workspace_root)
    if not path.exists():
        return ()
    try:
        raw = read_yaml_document(path)
    except yaml.YAMLError as exc:
        raise InputRefusal(f"The list of measured runs, {path.name}, is not valid YAML.") from exc
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise InputRefusal(f"The list of measured runs, {path.name}, does not hold a list of runs.")
    entries: list[MeasurementRunLedgerEntry] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise InputRefusal(
                f"Entry {index + 1} of the list of measured runs, {path.name}, is not a run record."
            )
        values = {
            name: item.get(name)
            for name in ("result_dir", "experiment_id", "experiment_name")
        }
        for name, value in values.items():
            if value is None and name != "result_dir":
                continue
            if not isinstance(value, str) or not value.strip():
                raise InputRefusal(
                    f"In the list of measured runs, {path.name}, the {name} of entry "
                    f"{index + 1} is empty or not text."
                )
        entries.append(
            MeasurementRunLedgerEntry(
                result_dir=Path(values["result_dir"]),
                experiment_id=values["experiment_id"],
                experiment_name=values["experiment_name"],
                recorded_result_dir=values["result_dir"],
            )
        )
    return tuple(entries)


@_one_update_at_a_time
def record_measurement_run(
    workspace_root: Path | str,
    result_dir: Path | str,
) -> None:
    """Register ``result_dir`` in the workspace ledger, superseding any existing row for
    the same ``experiment_id``.

    Updates are serialized and written atomically without inspecting per-field
    outcomes. Raises ``CiliaMLWriteRefused`` for a CiliaML workspace and
    ``ValueError`` for invalid YAML, a prediction-only pass, or a run whose
    ``terminal_status`` is not ``complete`` or ``partial``.
    """

    refuse_writing_into_ciliaml_workspace(workspace_root)
    normalized = _normalized(result_dir)
    try:
        run_record = read_yaml(normalized / RUN_RECORD_NAME)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"The run record {RUN_RECORD_NAME} in {normalized} is not valid YAML."
        ) from exc
    if record_is_a_prediction_pass(run_record):
        raise ValueError(
            f"{normalized} holds images that were predicted but not measured; measure "
            "the run (Measure, or `ciliascope batch measure`) before it can be compared."
        )
    if run_record.get("terminal_status") not in REGISTRABLE_TERMINAL_STATUSES:
        raise ValueError(
            f"The measurement run in {normalized} did not finish, so it is not listed "
            "for comparison."
        )
    try:
        manifest = ExperimentMetadataStore(normalized).read()
    except yaml.YAMLError as exc:
        raise ValueError(
            f"The experiment record experiment.yaml in {normalized} is not valid YAML."
        ) from exc

    existing = [
        entry
        for entry in read_measurement_run_ledger(workspace_root)
        if entry.experiment_id != manifest.experiment_id
    ]
    existing.append(
        MeasurementRunLedgerEntry(
            result_dir=normalized,
            experiment_id=manifest.experiment_id,
            experiment_name=manifest.label,
        )
    )
    entries = [_ledger_row(entry) for entry in existing]
    path = _ledger_path(workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, yaml.safe_dump(entries, default_flow_style=False, sort_keys=False))


@_one_update_at_a_time
def invalidate_measurement_runs_for_experiment(
    workspace_root: Path | str,
    experiment_id: str,
) -> int:
    """Remove all ledger rows for ``experiment_id`` without deleting result files,
    returning the count removed.
    """

    path = _ledger_path(workspace_root)
    if not path.exists():
        return 0
    existing = read_measurement_run_ledger(workspace_root)
    retained = [entry for entry in existing if entry.experiment_id != experiment_id]
    removed = len(existing) - len(retained)
    if removed == 0:
        return 0
    refuse_writing_into_ciliaml_workspace(workspace_root)
    entries = [_ledger_row(entry) for entry in retained]
    atomic_write_text(
        path,
        yaml.safe_dump(entries, default_flow_style=False, sort_keys=False),
    )
    return removed


@dataclass(frozen=True)
class WithdrawnMeasurementRuns:
    """Ledger rows withdrawn together for one experiment, preserved in original order
    for possible restoration.
    """

    workspace_root: Path
    experiment_id: str
    entries: tuple[MeasurementRunLedgerEntry, ...]


@_one_update_at_a_time
def withdraw_measurement_runs_for_experiment(
    workspace_root: Path | str,
    experiment_id: str,
) -> WithdrawnMeasurementRuns | None:
    """Remove all ledger rows for ``experiment_id`` and return them for possible
    restoration, or ``None`` if none were registered.
    """

    entries = tuple(
        entry
        for entry in read_measurement_run_ledger(workspace_root)
        if entry.experiment_id == experiment_id
    )
    if not entries or not invalidate_measurement_runs_for_experiment(
        workspace_root, experiment_id
    ):
        return None
    return WithdrawnMeasurementRuns(
        workspace_root=Path(workspace_root),
        experiment_id=experiment_id,
        entries=entries,
    )


@_one_update_at_a_time
def put_back_measurement_runs(
    workspace_root: Path | str, entries: tuple[MeasurementRunLedgerEntry, ...]
) -> bool:
    """Re-append withdrawn ledger rows without rechecking their files, returning
    ``True`` on success (including an empty tuple).

    Aborts without writing and returns ``False`` if any supplied ``experiment_id``
    already has a row in the ledger.
    """

    if not entries:
        return True
    existing = read_measurement_run_ledger(workspace_root)
    experiments = {entry.experiment_id for entry in entries}
    if any(entry.experiment_id in experiments for entry in existing):
        return False
    refuse_writing_into_ciliaml_workspace(workspace_root)
    rows = [_ledger_row(entry) for entry in (*existing, *entries)]
    path = _ledger_path(workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, yaml.safe_dump(rows, default_flow_style=False, sort_keys=False))
    return True


def run_measured_these_packages(
    result_dir: Path | str, package_digests: Mapping[str, str | None]
) -> bool:
    """Return ``True`` when ``result_dir`` measured or reused a nonempty set of packages
    matching ``package_digests`` exactly. Every ``measured`` or ``reused`` entry in
    ``batch_run.yaml`` must carry a nonempty ``measured_package_manifest_sha256``
    equal to ``package_digests[sample_id]``, and no other image in
    ``package_digests`` may have a package. Unreadable records or missing digests
    return ``False``.
    """

    try:
        record = read_yaml(Path(result_dir) / RUN_RECORD_NAME)
    except (OSError, ValueError, yaml.YAMLError):
        return False
    fields = record.get("fields") if isinstance(record, dict) else None
    if not isinstance(fields, list):
        return False
    measured: dict[str, str] = {}
    for entry in fields:
        if not isinstance(entry, dict) or entry.get("status") not in ("measured", "reused"):
            continue
        digest = entry.get(MEASURED_PACKAGE_KEY)
        if not isinstance(digest, str) or not digest:
            return False
        measured[str(entry.get("sample_id"))] = digest
    if not measured:
        return False
    for sample_id, digest in package_digests.items():
        if measured.get(sample_id) != digest:
            return False
    return set(measured) <= set(package_digests)


@_one_update_at_a_time
def reinstate_withdrawn_measurement_runs(
    withdrawn: WithdrawnMeasurementRuns,
    *,
    package_digests: Mapping[str, str | None],
) -> bool:
    """Reinstate withdrawn rows whose recorded package digests still match
    ``package_digests``, returning ``True`` only if all withdrawn rows were restored.

    Does nothing and returns ``False`` if an intervening registration exists for the
    experiment or no row still matches.
    """

    existing = read_measurement_run_ledger(withdrawn.workspace_root)
    if any(entry.experiment_id == withdrawn.experiment_id for entry in existing):
        return False
    proven = tuple(
        entry
        for entry in withdrawn.entries
        if run_measured_these_packages(entry.result_dir, package_digests)
    )
    if not proven:
        return False
    refuse_writing_into_ciliaml_workspace(withdrawn.workspace_root)
    entries = [_ledger_row(entry) for entry in (*existing, *proven)]
    path = _ledger_path(withdrawn.workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, yaml.safe_dump(entries, default_flow_style=False, sort_keys=False))
    return len(proven) == len(withdrawn.entries)


def measured_cohort_from_dir(
    result_dir: Path | str,
    *,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
) -> MeasuredCohort:
    """Inspect ``result_dir`` and return a ``MeasuredCohort`` with its resolved name,
    schema/manifest availability and coverage without modifying the ledger.
    """

    directory = _normalized(result_dir)
    cohort_name, name_source = _cohort_name_for(directory, experiment_name)
    manifest = directory / MEASUREMENT_RUN_MANIFEST_FILENAME
    unavailable_reason = None
    if not manifest.is_file():
        # Comparison needs the root manifest to locate per-sample tables.
        unavailable_reason = (
            "Compare cannot read this measurement; measure its images again "
            "on the Measure tab."
        )
    image_count, measured_on, version = (
        _manifest_summary(manifest) if manifest.is_file() else (None, None, None)
    )
    if version is not None and version != MEASUREMENT_RUN_SCHEMA_VERSION:
        # Report the same version refusal during discovery and comparison.
        unavailable_reason = str(
            RunRecordVersionNotRead(f"The {manifest.name} in {directory.name}", version)
        )
    coverage = load_run_record_coverage(directory)
    return MeasuredCohort(
        result_dir=directory,
        experiment_id=experiment_id,
        cohort_name=cohort_name,
        name_source=name_source,
        available=unavailable_reason is None,
        unavailable_reason=unavailable_reason,
        image_count=image_count,
        measured_on=measured_on,
        planned_image_count=None if coverage is None else coverage.planned_count,
        unmeasured=() if coverage is None else coverage.unmeasured,
    )


def _manifest_summary(path: Path) -> tuple[int | None, str | None, object]:
    """How many images the manifest names, the day it was written and its schema version.

    Each is ``None`` when the manifest does not state it or cannot be read.
    """

    try:
        manifest = read_yaml(path)
    except (ValueError, OSError, yaml.YAMLError):
        return None, None, None
    if not isinstance(manifest, dict):
        return None, None, None
    samples = manifest.get("samples")
    count = len(samples) if isinstance(samples, list) else None
    stamp = manifest.get("timestamp_utc")
    measured_on = None
    if isinstance(stamp, str) and stamp:
        try:
            when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            measured_on = stamp
        else:
            measured_on = f"{when.day} {when.strftime('%b %Y')}"
    return count, measured_on, manifest.get("measurement_run_schema_version")


def _cohort_name_for(directory: Path, experiment_name: str | None) -> tuple[str, str]:
    """The name a listing shows: the ledger's, else the run record's, else the folder's."""

    if experiment_name is not None:
        return experiment_name, "ledger"
    record_path = directory / RUN_RECORD_NAME
    if record_path.is_file():
        try:
            record = read_yaml(record_path)
        except (ValueError, OSError, yaml.YAMLError):
            # A truncated or non-mapping run record must not abort discovery of
            # every other cohort; this folder still has its table, so fall back
            # to the folder name rather than crashing the whole listing.
            record = None
        if isinstance(record, dict):
            value = record.get("cohort_name")
            if isinstance(value, str) and value:
                return value, "run_record"
    return directory.name, "folder"


def discover_measured_cohorts(workspace_root: Path | str) -> tuple[MeasuredCohort, ...]:
    """Resolve all registered cohorts in ledger order, keeping the first occurrence of
    each resolved ``result_dir``.
    """

    seen: set[Path] = set()
    cohorts: list[MeasuredCohort] = []
    for entry in read_measurement_run_ledger(workspace_root):
        normalized = _normalized(entry.result_dir)
        if normalized in seen:
            continue
        seen.add(normalized)
        cohorts.append(
            measured_cohort_from_dir(
                normalized,
                experiment_id=entry.experiment_id,
                experiment_name=entry.experiment_name,
            )
        )
    return tuple(cohorts)


__all__ = [
    "MEASURED_COHORT_LEDGER_FILENAME",
    "MeasuredCohort",
    "MeasurementRunLedgerEntry",
    "REGISTRABLE_TERMINAL_STATUSES",
    "WithdrawnMeasurementRuns",
    "discover_measured_cohorts",
    "invalidate_measurement_runs_for_experiment",
    "measured_cohort_from_dir",
    "read_measurement_run_ledger",
    "record_measurement_run",
    "put_back_measurement_runs",
    "reinstate_withdrawn_measurement_runs",
    "run_measured_these_packages",
    "withdraw_measurement_runs_for_experiment",
]
