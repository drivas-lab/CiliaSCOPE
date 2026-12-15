"""Named source folders and their working directories in a workspace.

Each source path identifies one slot under ``cohorts/``. Opening it creates
an experiment record whose label names the run. A slot created by a batch
command can lack an opening in ``recent-folders.yaml`` and therefore have
no recorded source path for reopening.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ciliascope.cohort.experiment_identity import (
    COHORT_STORE_DIRNAME,
    cohort_output_dir_for,
    cohort_slot_folder_name,
)
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.cohort.recent_folders import RecentFolder, RecentFolders
from ciliascope.errors import InputRefusal
from ciliascope.io.folder_run_layout import FIELDS_DIRNAME

RECENT_RUNS_FILENAME = "recent-folders.yaml"


class RunNameRequired(InputRefusal):
    """A run was to be started without a name."""


class RunAlreadyExists(InputRefusal):
    """A new run was asked for on a folder that already has one."""

    def __init__(self, run: WorkspaceRun) -> None:
        super().__init__(
            f"The folder {run.source_folder or run.store_dir} already has a run, "
            f"{run.name!r}; open that run to go on with it."
        )
        self.run = run


@dataclass(frozen=True)
class WorkspaceRun:
    """One cohort slot in a workspace with its resolved display name, optional source
    folder, image count and latest activity timestamp.
    """

    store_dir: Path
    """The run's working slot under ``cohorts/``."""
    name: str
    source_folder: Path | None
    """The image folder the run was opened on; ``None`` when no record says."""
    image_count: int | None
    """Images in the run's experiment record; ``None`` when it cannot be read."""
    last_activity: datetime | None
    """The latest change to the run's record or working slot, or its latest opening."""
    source_missing: bool
    """The recorded source folder is no longer there (moved, renamed, or its drive detached)."""


def recent_runs_path(workspace_root: str | Path) -> Path:
    """Return ``<workspace_root>/recent-folders.yaml``."""

    return Path(workspace_root) / RECENT_RUNS_FILENAME


def require_run_name(name: str | None) -> str:
    """Strip whitespace from ``name`` and return it, raising ``RunNameRequired`` if
    missing or blank.
    """

    text = (name or "").strip()
    if not text:
        raise RunNameRequired("A run needs a name.")
    return text


def run_for_folder(workspace_root: str | Path, source_folder: str | Path) -> WorkspaceRun | None:
    """Return the ``WorkspaceRun`` for ``source_folder``, or ``None`` if its cohort slot
    has no ``experiment.yaml``.
    """

    store_dir = cohort_output_dir_for(workspace_root, source_folder)
    if not ExperimentMetadataStore(store_dir).path.is_file():
        return None
    return _run_for_slot(
        store_dir,
        _recorded_by_slot(workspace_root).get(store_dir.name),
        fallback_source=Path(source_folder),
    )


def run_for_slot(workspace_root: str | Path, store_dir: str | Path) -> WorkspaceRun:
    """Resolve a ``WorkspaceRun`` from its ``cohorts/`` directory, attaching
    ``source_folder`` from its most recent recorded opening if present.
    """

    store_dir = Path(store_dir)
    return _run_for_slot(store_dir, _recorded_by_slot(workspace_root).get(store_dir.name))


def recorded_openings_of_slot(
    workspace_root: str | Path, store_dir: str | Path
) -> tuple[RecentFolder, ...]:
    """Return all ``recent-folders.yaml`` entries whose resolved source path maps to
    ``store_dir``'s slot name.
    """

    name = Path(store_dir).name
    return tuple(
        entry
        for entry in RecentFolders(recent_runs_path(workspace_root)).entries()
        if cohort_output_dir_for(workspace_root, entry.source_folder).name == name
    )


def workspace_runs(workspace_root: str | Path) -> tuple[WorkspaceRun, ...]:
    """List all non-hidden ``cohorts/`` runs sorted by descending ``last_activity``
    (unknown timestamps last) and case-insensitive name.
    """

    root = Path(workspace_root) / COHORT_STORE_DIRNAME
    if not root.is_dir():
        return ()
    recorded = _recorded_by_slot(workspace_root)
    runs = [
        _run_for_slot(slot, recorded.get(slot.name))
        for slot in sorted(root.iterdir(), key=lambda path: path.name)
        if slot.is_dir() and not slot.name.startswith(".")
    ]
    return tuple(
        sorted(
            runs,
            key=lambda run: (
                run.last_activity is None,
                -(run.last_activity.timestamp() if run.last_activity else 0.0),
                run.name.casefold(),
            ),
        )
    )


def _recorded_by_slot(workspace_root: str | Path) -> dict[str, RecentFolder]:
    """The workspace's opened folders, keyed on the slot directory each opened into."""

    recorded: dict[str, RecentFolder] = {}
    for entry in RecentFolders(recent_runs_path(workspace_root)).entries():
        slot_name = cohort_output_dir_for(workspace_root, entry.source_folder).name
        recorded.setdefault(slot_name, entry)
    return recorded


def _run_for_slot(
    store_dir: Path,
    recorded: RecentFolder | None,
    *,
    fallback_source: Path | None = None,
) -> WorkspaceRun:
    name: str | None = None
    image_count: int | None = None
    try:
        manifest = ExperimentMetadataStore(store_dir).read()
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        manifest = None
    if manifest is not None:
        name = manifest.label or None
        image_count = len(manifest.images)
    if name is None and recorded is not None:
        name = recorded.name
    if name is None:
        name = cohort_slot_folder_name(store_dir.name) or store_dir.name
    source = recorded.source_folder if recorded is not None else fallback_source
    opened_at = _opened_at(recorded)
    activity = max(
        (stamp for stamp in (_slot_activity(store_dir), opened_at) if stamp is not None),
        default=None,
    )
    return WorkspaceRun(
        store_dir=store_dir,
        name=name,
        source_folder=source,
        image_count=image_count,
        last_activity=activity,
        source_missing=source is not None and not source.is_dir(),
    )


def _opened_at(recorded: RecentFolder | None) -> datetime | None:
    if recorded is None:
        return None
    try:
        stamp = datetime.fromisoformat(recorded.opened_at)
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)


def _slot_activity(store_dir: Path) -> datetime | None:
    """Return the latest UTC mtime across direct entries of ``store_dir`` and each
    ``fields/<sample_id>/`` directory, without recursing into arrays.
    """

    latest: float | None = None
    for directory in (store_dir, *_field_dirs(store_dir)):
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                stamp = entry.stat().st_mtime
            except OSError:
                continue
            latest = stamp if latest is None else max(latest, stamp)
    return None if latest is None else datetime.fromtimestamp(latest, tz=UTC)


def _field_dirs(store_dir: Path) -> list[Path]:
    fields = store_dir / FIELDS_DIRNAME
    try:
        return [path for path in fields.iterdir() if path.is_dir()]
    except OSError:
        return []


__all__ = [
    "RECENT_RUNS_FILENAME",
    "RunAlreadyExists",
    "RunNameRequired",
    "WorkspaceRun",
    "recent_runs_path",
    "recorded_openings_of_slot",
    "require_run_name",
    "run_for_folder",
    "run_for_slot",
    "workspace_runs",
]
