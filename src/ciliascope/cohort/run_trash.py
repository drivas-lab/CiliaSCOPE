"""Removal and restoration of runs inside a workspace.

Source images and external measurements stay in place. The workspace stores
removed files and a restoration record together under ``trash/``. Saved
comparisons cannot use moved measurements until the run is restored.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml

from ciliascope.cohort.experiment_identity import COHORT_STORE_DIRNAME
from ciliascope.cohort.measured_cohort_ledger import (
    MeasurementRunLedgerEntry,
    put_back_measurement_runs,
    read_measurement_run_ledger,
    withdraw_measurement_runs_for_experiment,
)
from ciliascope.cohort.recent_folders import RecentFolder, RecentFolders
from ciliascope.cohort.workspace_cleanup import (
    UnreadableComparison,
    locked_working_copy,
    measurement_roots_inside,
    measurement_run_dirs,
    pre_finalize_root,
    recorded_experiment_id,
    run_holding_files,
    saved_comparisons,
    working_copy_fingerprint,
    working_copy_stores,
)
from ciliascope.cohort.workspace_runs import (
    WorkspaceRun,
    recent_runs_path,
    recorded_openings_of_slot,
    run_for_slot,
    workspace_runs,
)
from ciliascope.errors import InputRefusal
from ciliascope.io.folder_run_layout import (
    FIELDS_DIRNAME,
    MEASURE_DIRNAME,
    PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    is_written_package,
)
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace
from ciliascope.io.workspace.durable_fs import is_link_or_reparse_stat
from ciliascope.io.workspace.recovery_store import RecoveryStoreError
from ciliascope.io.workspace.working_annotations import WORKING_ANNOTATIONS_DIRNAME
from ciliascope.io.yaml_files import read_yaml, write_yaml

TRASH_DIRNAME = "trash"
DELETED_RUN_RECORD_NAME = "deleted-run.yaml"

# Long enough to notice a run deleted by mistake after a few weeks away from
# the data; short enough that deleted runs do not quietly fill the disk.
TRASH_RETENTION = timedelta(days=30)

MovedKind = Literal["slot", "measurement", "working_copy", "pre_finalize_copy"]
_IN_TRASH_PARENT: dict[str, str] = {
    "measurement": "measurements",
    "working_copy": "working-annotations",
    "pre_finalize_copy": "pre-finalize",
}


class RunDeletionRefused(InputRefusal):
    """A run was not deleted because deleting it could reach beyond what it made."""


class RunRestoreRefused(InputRefusal):
    """A deleted run was not restored."""


@dataclass(frozen=True)
class RunRemoval:
    """Dry-run inventory of workspace directories, external measurements and saved
    comparisons affected by deleting a run.
    """

    run: WorkspaceRun
    image_count: int
    images_with_masks: int
    images_with_measurement_tables: int
    measurement_folders: tuple[Path, ...] = ()
    """The run's measurement output folders inside the workspace; they move."""
    measurement_folders_kept: tuple[Path, ...] = ()
    """The run's measurement output folders outside the workspace; they stay."""
    working_copies: tuple[Path, ...] = ()
    """The working-copy stores of the run's images; they move."""
    pre_finalize_copies: tuple[Path, ...] = ()
    """The copies kept when the run's images were finalized; they move."""
    comparisons: tuple[str, ...] = ()
    """Saved comparisons, by name, that name a measurement folder that moves."""
    comparisons_unread: str | None = None
    """Why the saved comparisons could not all be read, when they could not."""
    experiment_id: str | None = None


@dataclass(frozen=True)
class MovedPath:
    """Directory moved into a trash entry, pairing its role and original path with its
    POSIX path inside the entry.
    """

    kind: MovedKind
    original: Path
    in_trash: str
    """Relative to the trash entry, with forward slashes."""


@dataclass(frozen=True)
class TrashedRun:
    """A trashed run directory together with the metadata, moved paths and withdrawn
    listings needed to restore or expire it.
    """

    entry_dir: Path
    slot_name: str
    run_name: str
    source_folder: Path | None
    """The run's image folder; ``None`` when none was recorded for it."""
    deleted_at: datetime
    recent_folders: tuple[RecentFolder, ...]
    """The run's entries on the list of opened folders, as they were."""
    moved: tuple[MovedPath, ...] = ()
    withdrawn_rows: tuple[MeasurementRunLedgerEntry, ...] = ()
    """The run's rows on the list of measured runs, as they were."""

    @property
    def slot_dir(self) -> Path:
        """Path of the removed working directory inside the trash."""
        return self.entry_dir / self.slot_name

    @property
    def removed_for_good_after(self) -> datetime:
        """Time after which the entry qualifies for permanent removal."""
        return self.deleted_at + TRASH_RETENTION

    def in_trash(self, original: Path) -> Path:
        """Return the trash path corresponding to ``original``, raising ``KeyError`` if
        no moved directory came from that path.
        """

        for moved in self.moved:
            if moved.original == original:
                return self.entry_dir / moved.in_trash
        raise KeyError(original)


@dataclass(frozen=True)
class TrashRemoval:
    """Result of permanently deleting trash entries, separating removed entries from
    ``(entry, reason)`` failures.
    """
    removed: tuple[TrashedRun, ...]
    failed: tuple[tuple[TrashedRun, str], ...]
    """Entries that could not be removed, each with the reason."""


def trash_dir(workspace_root: str | Path) -> Path:
    """Return ``<workspace_root>/trash`` without creating it."""
    return Path(workspace_root) / TRASH_DIRNAME


def describe_run_removal(
    workspace_root: str | Path,
    run: WorkspaceRun,
    *,
    measurement_roots: Sequence[str | Path] = (),
) -> RunRemoval:
    """Inventory the workspace directories to move, external measurement folders to
    keep, and saved comparisons affected by removing ``run`` without modifying disk.
    """

    root = Path(workspace_root)
    fields = run.store_dir / FIELDS_DIRNAME
    try:
        field_dirs = [path for path in fields.iterdir() if path.is_dir()]
    except OSError:
        field_dirs = []
    experiment_id = recorded_experiment_id(run.store_dir)
    inside, outside = _measurement_folders(root, experiment_id, measurement_roots)
    stores = _working_copy_stores_of(root, run)
    pre_finalize = tuple(
        directory
        for directory in (
            pre_finalize_root(root) / fingerprint
            for fingerprint in (working_copy_fingerprint(store) for store in stores)
            if fingerprint
        )
        if directory.is_dir()
    )
    moved_keys = {_key(path) for path in inside}
    comparisons: list[str] = []
    unread: str | None = None
    try:
        for name, keys in saved_comparisons(root):
            if keys & moved_keys:
                comparisons.append(name)
    except UnreadableComparison as error:
        unread = str(error)
    return RunRemoval(
        run=run,
        image_count=run.image_count if run.image_count is not None else len(field_dirs),
        images_with_masks=sum(is_written_package(d / PACKAGE_DIRNAME) for d in field_dirs),
        images_with_measurement_tables=sum((d / MEASURE_DIRNAME).is_dir() for d in field_dirs),
        measurement_folders=inside,
        measurement_folders_kept=outside,
        working_copies=stores,
        pre_finalize_copies=pre_finalize,
        comparisons=tuple(comparisons),
        comparisons_unread=unread,
        experiment_id=experiment_id,
    )


def delete_run(
    workspace_root: str | Path,
    run: WorkspaceRun,
    *,
    open_run_dir: str | Path | None = None,
    measurement_roots: Sequence[str | Path] = (),
    now: datetime | None = None,
) -> TrashedRun:
    """Move workspace results, drafts and backups into trash with their restoration
    record. Leave external measurements in place. Refuse open runs, invalid ledgers,
    unsafe paths and overlaps with source images. Roll back completed moves on
    OSError.
    """

    root = Path(workspace_root)
    refuse_writing_into_ciliaml_workspace(root)
    slot = run.store_dir
    _refuse_unsafe_slot(root, run, open_run_dir)
    removal = describe_run_removal(root, run, measurement_roots=measurement_roots)
    sources = _sources(root, run)
    plan: list[tuple[MovedKind, Path]] = [("slot", slot)]
    plan += [("measurement", path) for path in removal.measurement_folders]
    plan += [("working_copy", path) for path in removal.working_copies]
    plan += [("pre_finalize_copy", path) for path in removal.pre_finalize_copies]
    for kind, path in plan[1:]:
        _refuse_unsafe_companion(root, run, kind, path, sources)
    _refuse_open_working_copies(root, run, removal.working_copies)
    try:
        withdrawn = (
            tuple(
                entry
                for entry in read_measurement_run_ledger(root)
                if entry.experiment_id == removal.experiment_id
            )
            if removal.experiment_id is not None
            else ()
        )
    except ValueError as error:
        raise RunDeletionRefused(f"“{run.name}” was not deleted: {error}") from error

    trash = _usable_trash(root)
    when = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    openings = recorded_openings_of_slot(root, slot)
    entry = _new_entry_dir(trash, slot.name, when)
    moved = _name_in_trash(plan)
    trashed = TrashedRun(
        entry_dir=entry,
        slot_name=slot.name,
        run_name=run.name,
        source_folder=run.source_folder,
        deleted_at=when,
        recent_folders=openings,
        moved=moved,
        withdrawn_rows=withdrawn,
    )
    done: list[MovedPath] = []
    try:
        write_yaml(entry / DELETED_RUN_RECORD_NAME, _record(trashed, removal.experiment_id))
        for item in moved:
            target = entry / item.in_trash
            target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(item.original, target)
            done.append(item)
        if withdrawn and removal.experiment_id is not None:
            withdraw_measurement_runs_for_experiment(root, removal.experiment_id)
        try:
            RecentFolders(recent_runs_path(root)).forget(openings)
        except OSError:
            put_back_measurement_runs(root, withdrawn)
            raise
    except (OSError, ValueError):
        # Everything moved goes back before the entry is taken down; if a
        # move back fails, the entry keeps its record and stays restorable.
        _move_back(entry, reversed(done))
        (entry / DELETED_RUN_RECORD_NAME).unlink(missing_ok=True)
        _remove_empty_dirs(entry)
        raise
    return trashed


def trashed_runs(workspace_root: str | Path) -> tuple[TrashedRun, ...]:
    """Return readable trash entries sorted newest-first by ``(deleted_at,
    entry_dir.name)``. Unreadable entries are omitted from both restoration and
    purge.
    """

    trash = trash_dir(workspace_root)
    try:
        candidates = [Path(entry.path) for entry in os.scandir(trash) if _plain_dir(entry)]
    except OSError:
        return ()
    found = [t for t in (_read_entry(path) for path in candidates) if t is not None]
    return tuple(sorted(found, key=lambda t: (t.deleted_at, t.entry_dir.name), reverse=True))


def restore_run(workspace_root: str | Path, trashed: TrashedRun) -> WorkspaceRun:
    """Move a trashed run's directories back to their original paths and restore its
    recent-folder and ledger entries. Raises ``RunRestoreRefused`` before moving
    anything if the entry lies outside workspace trash, any destination already
    exists, or a trashed directory is missing or a link. It reverses partial moves on
    ``OSError``.
    """

    root = Path(workspace_root)
    refuse_writing_into_ciliaml_workspace(root)
    _refuse_outside_trash(root, trashed.entry_dir)
    target = root / COHORT_STORE_DIRNAME / trashed.slot_name
    if os.path.lexists(target):
        holder = run_for_slot(root, target).name if target.is_dir() else None
        named = f"the run “{holder}”" if holder else "another run"
        raise RunRestoreRefused(
            f"“{trashed.run_name}” was not restored: its images' folder has {named} "
            "in the workspace now. Delete that run first to restore this one."
        )
    for item in trashed.moved:
        if os.path.lexists(item.original):
            raise RunRestoreRefused(
                f"“{trashed.run_name}” was not restored: {item.original} is there again. "
                "Move it aside to restore the run."
            )
        held = trashed.entry_dir / item.in_trash
        if not held.is_dir() or _is_link(held):
            raise RunRestoreRefused(
                f"“{trashed.run_name}” cannot be restored: {held} is no longer in the trash."
            )
    done: list[MovedPath] = []
    try:
        for item in trashed.moved:
            item.original.parent.mkdir(parents=True, exist_ok=True)
            os.rename(trashed.entry_dir / item.in_trash, item.original)
            done.append(item)
        recent = RecentFolders(recent_runs_path(root))
        for opening in trashed.recent_folders:
            recent.reinstate(opening)
    except OSError:
        for item in reversed(done):
            os.rename(item.original, trashed.entry_dir / item.in_trash)
        raise
    put_back_measurement_runs(root, trashed.withdrawn_rows)
    (trashed.entry_dir / DELETED_RUN_RECORD_NAME).unlink(missing_ok=True)
    _remove_empty_dirs(trashed.entry_dir)
    return run_for_slot(root, target)


def purge_expired_trash(
    workspace_root: str | Path, *, now: datetime | None = None
) -> TrashRemoval:
    """Permanently delete readable trash entries whose ``deleted_at`` timestamp is older
    than ``TRASH_RETENTION`` relative to ``now`` (default UTC).

    Age uses ``deleted-run.yaml`` rather than filesystem timestamps, and removal
    never follows symlinks or junctions.
    """

    when = now or datetime.now(UTC)
    expired = [t for t in trashed_runs(workspace_root) if when - t.deleted_at > TRASH_RETENTION]
    return _remove_entries(Path(workspace_root), expired)


def empty_trash(workspace_root: str | Path, listed: Sequence[TrashedRun]) -> TrashRemoval:
    """Permanently delete the specified trash entries without following links, returning
    removed entries and per-entry failures.
    """

    return _remove_entries(Path(workspace_root), listed)


# -- what belongs to a run ----------------------------------------------------


def _measurement_folders(
    root: Path, experiment_id: str | None, roots: Sequence[str | Path]
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """The run's measurement folders inside the workspace, and those outside it."""

    if experiment_id is None:
        return (), ()
    found: dict[str, Path] = {}
    for run_dir in measurement_run_dirs(root, roots):
        if recorded_experiment_id(run_dir) == experiment_id:
            found.setdefault(_key(run_dir), run_dir)
    inside_roots = set(measurement_roots_inside(root, roots))
    for other in (Path(path) for path in roots):
        if other in inside_roots or not other.is_dir():
            continue
        for run_dir in sorted(other.iterdir(), key=lambda path: path.name):
            if (
                run_dir.is_dir()
                and (run_dir / RUN_RECORD_NAME).is_file()
                and recorded_experiment_id(run_dir) == experiment_id
            ):
                found.setdefault(_key(run_dir), run_dir)
    try:
        ledger = read_measurement_run_ledger(root)
    except ValueError:
        ledger = ()
    for entry in ledger:
        if entry.experiment_id == experiment_id and entry.result_dir.is_dir():
            found.setdefault(_key(entry.result_dir), entry.result_dir)
    real_root = _real(root)
    inside = tuple(
        sorted((p for p in found.values() if _real(p).is_relative_to(real_root)), key=str)
    )
    outside = tuple(
        sorted((p for p in found.values() if not _real(p).is_relative_to(real_root)), key=str)
    )
    return inside, outside


def _working_copy_stores_of(root: Path, run: WorkspaceRun) -> tuple[Path, ...]:
    if run.source_folder is None:
        return ()
    runs = workspace_runs(root)
    return tuple(
        store
        for store, files in working_copy_stores(root)
        if (holder := run_holding_files(runs, files)) is not None
        and holder.store_dir == run.store_dir
    )


def _sources(root: Path, run: WorkspaceRun) -> set[Path]:
    sources = {run.source_folder} if run.source_folder is not None else set()
    sources.update(o.source_folder for o in recorded_openings_of_slot(root, run.store_dir))
    return sources


# -- the checks ---------------------------------------------------------------


def _refuse_unsafe_slot(
    root: Path, run: WorkspaceRun, open_run_dir: str | Path | None
) -> None:
    slot = run.store_dir
    cohorts = root / COHORT_STORE_DIRNAME
    name = f"“{run.name}”"
    if (
        _real(slot.parent) != _real(cohorts)
        or slot.name.startswith(".")
        or not slot.is_dir()
    ):
        raise RunDeletionRefused(
            f"{name} was not deleted: its folder {slot} is not one of the workspace's runs."
        )
    if _is_link(slot) or _is_link(cohorts):
        raise RunDeletionRefused(
            f"{name} was not deleted: its folder {slot} is a link to another place, "
            "and only a run folder inside the workspace is moved."
        )
    real_slot = _real(slot)
    if not real_slot.is_relative_to(_real(cohorts)) or real_slot == _real(cohorts):
        raise RunDeletionRefused(
            f"{name} was not deleted: its folder {slot} lies outside the workspace's runs."
        )
    if open_run_dir is not None and _real(Path(open_run_dir)) == real_slot:
        raise RunDeletionRefused(
            f"{name} is open now. Open another run or image first, then delete it."
        )
    _refuse_overlap_and_links(name, slot, _sources(root, run))


def _refuse_unsafe_companion(
    root: Path, run: WorkspaceRun, kind: MovedKind, path: Path, sources: set[Path]
) -> None:
    """Refuse a measurement folder or working copy that is not plainly the run's to move."""

    name = f"“{run.name}”"
    real = _real(path)
    real_root = _real(root)
    if _is_link(path) or not path.is_dir():
        raise RunDeletionRefused(
            f"{name} was not deleted: {path} is a link or not a folder, and only "
            "plain folders inside the workspace are moved."
        )
    if not real.is_relative_to(real_root) or real == real_root:
        raise RunDeletionRefused(f"{name} was not deleted: {path} lies outside the workspace.")
    expected_parent = {
        "working_copy": root / WORKING_ANNOTATIONS_DIRNAME,
        "pre_finalize_copy": pre_finalize_root(root),
    }.get(kind)
    if expected_parent is not None and _real(path.parent) != _real(expected_parent):
        raise RunDeletionRefused(
            f"{name} was not deleted: {path} is not where working copies are kept."
        )
    for kept in (
        root / COHORT_STORE_DIRNAME,
        trash_dir(root),
        root / WORKING_ANNOTATIONS_DIRNAME,
        run.store_dir,
    ):
        if _real(kept).is_relative_to(real):
            raise RunDeletionRefused(
                f"{name} was not deleted: {path} holds {kept}, which is not the run's to move."
            )
    _refuse_overlap_and_links(name, path, sources)


def _refuse_overlap_and_links(name: str, path: Path, sources: set[Path]) -> None:
    real = _real(path)
    for source in sources:
        real_source = _real(source)
        if real_source == real or real_source.is_relative_to(real) or real.is_relative_to(
            real_source
        ):
            raise RunDeletionRefused(
                f"{name} was not deleted: {path} and its images' folder {source} "
                "overlap, and moving one would move the images."
            )
    leaving = _links_leaving(path, real)
    if leaving:
        raise RunDeletionRefused(
            f"{name} was not deleted: {path} holds a link to a place outside it "
            f"({leaving[0]}), and nothing outside a run is moved with it."
        )


def _refuse_open_working_copies(root: Path, run: WorkspaceRun, stores: Sequence[Path]) -> None:
    for store in stores:
        try:
            with locked_working_copy(root, store) as held:
                if held is None:
                    raise RunDeletionRefused(
                        f"“{run.name}” was not deleted: an image of it is open in "
                        "CiliaSCOPE now. Close it, then delete the run."
                    )
        except (RecoveryStoreError, OSError, ValueError, yaml.YAMLError) as error:
            raise RunDeletionRefused(
                f"“{run.name}” was not deleted: the working copy at {store} could not "
                f"be checked ({error})."
            ) from error


def _usable_trash(root: Path) -> Path:
    trash = trash_dir(root)
    if _is_link(trash) or (os.path.lexists(trash) and not trash.is_dir()):
        raise RunDeletionRefused(
            f"No run was deleted: {trash} is not a plain folder of the workspace."
        )
    trash.mkdir(exist_ok=True)
    if not _real(trash).is_relative_to(_real(root)):
        raise RunDeletionRefused(f"No run was deleted: {trash} lies outside the workspace.")
    return trash


def _refuse_outside_trash(root: Path, entry_dir: Path) -> None:
    trash = trash_dir(root)
    if (
        _is_link(trash)
        or _is_link(entry_dir)
        or entry_dir.parent != trash
        or not _real(entry_dir).is_relative_to(_real(trash))
    ):
        raise RunRestoreRefused(f"{entry_dir} is not an entry of the workspace's trash.")


# -- the trash entry ----------------------------------------------------------


def _new_entry_dir(trash: Path, slot_name: str, when: datetime) -> Path:
    stem = f"{slot_name}-{when:%Y%m%dT%H%M%SZ}"
    candidate = trash / stem
    counter = 2
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = trash / f"{stem}-{counter}"
            counter += 1


def _name_in_trash(plan: Sequence[tuple[MovedKind, Path]]) -> tuple[MovedPath, ...]:
    taken: set[str] = set()
    moved: list[MovedPath] = []
    for kind, path in plan:
        parent = _IN_TRASH_PARENT.get(kind)
        base = path.name if parent is None else f"{parent}/{path.name}"
        name, counter = base, 2
        while name in taken:
            name = f"{base}-{counter}"
            counter += 1
        taken.add(name)
        moved.append(MovedPath(kind=kind, original=path, in_trash=name))
    return tuple(moved)


def _record(trashed: TrashedRun, experiment_id: str | None) -> dict:
    return {
        "run_name": trashed.run_name,
        "slot": trashed.slot_name,
        "source_folder": None if trashed.source_folder is None else str(trashed.source_folder),
        "experiment_id": experiment_id,
        "deleted_at": trashed.deleted_at.isoformat(),
        "recent_folders": [
            {
                "source_folder": str(opening.source_folder),
                "name": opening.name,
                "store_dir": str(opening.store_dir),
                "opened_at": opening.opened_at,
            }
            for opening in trashed.recent_folders
        ],
        "moved": [
            {"kind": item.kind, "original": str(item.original), "in_trash": item.in_trash}
            for item in trashed.moved
        ],
        "withdrawn_measurement_rows": [
            {
                "result_dir": entry.recorded_result_dir or str(entry.result_dir),
                "experiment_id": entry.experiment_id,
                "experiment_name": entry.experiment_name,
            }
            for entry in trashed.withdrawn_rows
        ],
    }


def _read_entry(entry_dir: Path) -> TrashedRun | None:
    try:
        record = read_yaml(entry_dir / DELETED_RUN_RECORD_NAME)
        slot = str(record["slot"])
        deleted_at = datetime.fromisoformat(str(record["deleted_at"]))
        run_name = str(record["run_name"])
        source = record.get("source_folder")
        openings = tuple(
            RecentFolder(
                source_folder=Path(str(row["source_folder"])),
                name=str(row["name"]),
                store_dir=Path(str(row["store_dir"])),
                opened_at=str(row["opened_at"]),
            )
            for row in record.get("recent_folders") or ()
        )
        moved = tuple(
            MovedPath(
                kind=str(row["kind"]),
                original=Path(str(row["original"])),
                in_trash=str(row["in_trash"]),
            )
            for row in record["moved"]
        )
        rows = tuple(
            MeasurementRunLedgerEntry(
                result_dir=Path(str(row["result_dir"])),
                experiment_id=row.get("experiment_id"),
                experiment_name=row.get("experiment_name"),
                recorded_result_dir=str(row["result_dir"]),
            )
            for row in record.get("withdrawn_measurement_rows") or ()
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return None
    if deleted_at.tzinfo is None or not slot or Path(slot).name != slot or slot in (".", ".."):
        return None
    if not any(item.kind == "slot" and item.in_trash == slot for item in moved):
        return None
    for item in moved:
        relative = PurePosixPath(item.in_trash)
        if (
            item.kind not in ("slot", *_IN_TRASH_PARENT)
            or relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
        ):
            return None
    return TrashedRun(
        entry_dir=entry_dir,
        slot_name=slot,
        run_name=run_name,
        source_folder=None if source is None else Path(str(source)),
        deleted_at=deleted_at,
        recent_folders=openings,
        moved=moved,
        withdrawn_rows=rows,
    )


def _move_back(entry: Path, done) -> None:
    for item in done:
        os.rename(entry / item.in_trash, item.original)


def _remove_empty_dirs(directory: Path) -> None:
    """Remove ``directory`` and the folders under it that are left empty; files stay."""

    for entry in os.scandir(directory):
        if entry.is_dir(follow_symlinks=False) and not _entry_is_link(entry):
            _remove_empty_dirs(Path(entry.path))
    try:
        directory.rmdir()
    except OSError:
        pass


def _remove_entries(root: Path, entries: Sequence[TrashedRun]) -> TrashRemoval:
    removed: list[TrashedRun] = []
    failed: list[tuple[TrashedRun, str]] = []
    for trashed in entries:
        try:
            _refuse_outside_trash(root, trashed.entry_dir)
            _remove_tree(trashed.entry_dir)
        except FileNotFoundError:
            removed.append(trashed)
        except (OSError, RunRestoreRefused) as error:
            failed.append((trashed, str(error)))
        else:
            removed.append(trashed)
    return TrashRemoval(removed=tuple(removed), failed=tuple(failed))


def _remove_tree(path: Path) -> None:
    """Remove ``path`` and everything under it; a link is removed, never followed."""

    for entry in os.scandir(path):
        if _entry_is_link(entry):
            _remove_link(Path(entry.path))
        elif entry.is_dir(follow_symlinks=False):
            _remove_tree(Path(entry.path))
        else:
            _remove_file(Path(entry.path))
    os.rmdir(path)


def _remove_link(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        # A junction or a link to a directory is removed as a directory
        # on Windows; its target is left as it is.
        os.rmdir(path)


def _remove_file(path: Path) -> None:
    try:
        os.unlink(path)
    except PermissionError:
        os.chmod(path, stat.S_IWRITE)
        os.unlink(path)


# -- links and paths ----------------------------------------------------------


def _links_leaving(root: Path, real_root: Path) -> list[Path]:
    """Every link under ``root`` whose target lies outside it; links are not descended."""

    leaving: list[Path] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if _entry_is_link(entry):
                    target = Path(os.path.realpath(entry.path))
                    if not target.is_relative_to(real_root):
                        leaving.append(Path(entry.path))
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
    return leaving


def _plain_dir(entry: os.DirEntry) -> bool:
    return not _entry_is_link(entry) and entry.is_dir(follow_symlinks=False)


def _entry_is_link(entry: os.DirEntry) -> bool:
    if entry.is_symlink() or entry.is_junction():
        return True
    try:
        return is_link_or_reparse_stat(entry.stat(follow_symlinks=False))
    except OSError:
        return False


def _is_link(path: Path) -> bool:
    try:
        return is_link_or_reparse_stat(path.lstat())
    except OSError:
        return False


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _key(path: Path) -> str:
    return str(_real(path))


__all__ = [
    "DELETED_RUN_RECORD_NAME",
    "MovedPath",
    "RunDeletionRefused",
    "RunRemoval",
    "RunRestoreRefused",
    "TRASH_DIRNAME",
    "TRASH_RETENTION",
    "TrashRemoval",
    "TrashedRun",
    "delete_run",
    "describe_run_removal",
    "empty_trash",
    "purge_expired_trash",
    "restore_run",
    "trash_dir",
    "trashed_runs",
]
