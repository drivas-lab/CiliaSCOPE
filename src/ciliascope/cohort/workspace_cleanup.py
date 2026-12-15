"""Workspace storage by run and removal of superseded copies.

Inspection writes only the lease used to check working-copy history. An
open store is skipped without waiting for its lock. Removal requires a
separate call with a matching preview.
"""

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml

from ciliascope.batch.measure import measure_output_complete
from ciliascope.cohort.experiment_identity import COHORT_STORE_DIRNAME
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.cohort.measured_cohort_ledger import read_measurement_run_ledger
from ciliascope.cohort.workspace_runs import WorkspaceRun, workspace_runs
from ciliascope.io.folder_run_layout import (
    DISCARD_PENDING_NAME,
    DISCARDED_INCOMING_NAME,
    FIELDS_DIRNAME,
    INCOMING_RECORD_NAME,
    RUN_RECORD_NAME,
    MEASURE_DIRNAME,
    MEASURE_PACKAGE_SNAPSHOT_DIRNAME,
    MEASURE_SUPERSEDED_DIRNAME,
    OUTGOING_PACKAGE_DIRNAME,
    PACKAGE_DIRNAME,
    SUPERSEDED_PACKAGE_DIRNAME,
    is_written_package,
)
from ciliascope.io.workspace.durable_fs import ensure_path_not_reparse_point
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.workspace.recovery_lock import (
    DifferentHostLeaseConfirmationRequired,
    SourceEditLock,
    SourceLockUnavailable,
)
from ciliascope.io.workspace.recovery_receipts import (
    AuthorityReceiptError,
    CleanupPreview,
    CleanupSafetyError,
    ReceiptWithoutDigestVersion,
    UnfinalizeReceipt,
    build_cleanup_preview,
    confirm_cleanup,
    read_authority_receipt,
    reconcile_authority_receipt,
)
from ciliascope.io.workspace.recovery_store import (
    RecoveryStore,
    RecoveryStoreError,
    find_recovery_store_identity,
)
from ciliascope.io.workspace.working_annotations import (
    PRE_FINALIZE_DIRNAME,
    WORKING_ANNOTATIONS_DIRNAME,
)
from ciliascope.io.yaml_files import read_yaml
from ciliascope.analysis.compare.project import PROJECT_FILENAME_SUFFIX
from ciliascope.measurement.run_manifest import MEASUREMENT_RUN_MANIFEST_FILENAME

CleanupKind = Literal[
    "swap_copy",
    "working_copy_history",
    "pre_finalize_copy",
    "superseded_measurement",
]

CLEANUP_KIND_WORDS: dict[str, str] = {
    "swap_copy": "Replaced masks and tables",
    "working_copy_history": "Older mask saves",
    "pre_finalize_copy": "Backups from earlier saves for training",
    "superseded_measurement": "Older measurements",
}
"""What each kind of copy is, in the words the list shows it under."""

DEFAULT_MEASUREMENTS_DIRNAME = "measurements"
"""The folder under the workspace where measurements go unless another is set."""

SAVED_COMPARISONS_DIRNAME = "compare-projects"
"""The folder under the workspace where comparisons are saved unless another is chosen."""

# Only the copies a swap moves aside under the image's lock. A package or
# tables waiting to be moved in (``.package.incoming``, ``.measure.incoming``)
# are written before that lock is taken, so one may belong to a write going
# on now; they are never listed.
_PACKAGE_SWAP_COPIES = (SUPERSEDED_PACKAGE_DIRNAME, OUTGOING_PACKAGE_DIRNAME)
_SWAP_STILL_WAITING = (DISCARD_PENDING_NAME, DISCARDED_INCOMING_NAME, INCOMING_RECORD_NAME)
_MEASURE_SWAP_COPIES = (MEASURE_SUPERSEDED_DIRNAME,)
_SWAP_COPY_WORDS = {
    SUPERSEDED_PACKAGE_DIRNAME: "masks set aside when objects were found again",
    OUTGOING_PACKAGE_DIRNAME: "masks set aside when an edit was saved",
    MEASURE_SUPERSEDED_DIRNAME: "tables set aside when measured again",
}


class CleanupPlanChanged(RuntimeError):
    """The workspace changed after the list was made; nothing was removed."""


@dataclass(frozen=True)
class CleanupItem:
    """One superseded directory or file eligible for workspace cleanup, with its kind,
    path, byte size and owning run.
    """

    kind: CleanupKind
    path: Path
    bytes: int
    run_name: str | None
    """The run it belongs to; ``None`` when it belongs to no run the workspace lists."""
    subject: str
    """What it is a copy of, in a few words: the image and which copy, or the run folder."""


@dataclass(frozen=True)
class CleanupPlan:
    """Dry-run cleanup inventory for ``workspace_root`` and its checked
    ``measurement_roots``, paired with per-store recovery previews and reasons
    anything was skipped.
    """

    workspace_root: Path
    measurement_roots: tuple[Path, ...]
    items: tuple[CleanupItem, ...]
    not_checked: tuple[str, ...]
    """Sentences naming what could not be looked at, and why."""
    recovery_previews: tuple[tuple[Path, CleanupPreview], ...]
    """Each working-copy store's own preview, which its removal confirms again."""

    @property
    def bytes(self) -> int:
        """Sum of the listed item sizes in bytes."""
        return sum(item.bytes for item in self.items)


@dataclass(frozen=True)
class CleanupResult:
    """Outcome of executing a ``CleanupPlan``, separating removed items from ``(item,
    reason)`` failures.
    """
    removed: tuple[CleanupItem, ...]
    failed: tuple[tuple[CleanupItem, str], ...]
    """Items that could not be removed, each with the reason."""


@dataclass(frozen=True)
class RunSize:
    """Total workspace bytes attributed to one ``WorkspaceRun``."""
    run: WorkspaceRun
    bytes: int


@dataclass(frozen=True)
class WorkspaceSize:
    """Workspace disk usage broken down by run, unattributed ``other_bytes`` and
    ``total_bytes``.
    """
    runs: tuple[RunSize, ...]
    """Each run's slot, working copies, kept copies and measurements inside the workspace."""
    other_bytes: int
    """Everything else: finalized packages, training data, saved comparisons, and
    deleted runs waiting in the trash, which this module neither lists nor removes."""
    total_bytes: int


def default_measurement_root(workspace_root: str | Path) -> Path:
    """Return ``<workspace_root>/measurements``."""
    return Path(workspace_root) / DEFAULT_MEASUREMENTS_DIRNAME


def workspace_size(
    workspace_root: str | Path, *, measurement_roots: Sequence[str | Path] = ()
) -> WorkspaceSize:
    """Attribute workspace disk usage to individual runs across their slots, working
    copies, pre-finalize backups and workspace-internal measurement directories,
    placing the remainder in ``other_bytes``.
    """

    root = Path(workspace_root)
    runs = workspace_runs(root)
    owned: dict[Path, int] = {run.store_dir: 0 for run in runs}
    attributed: set[Path] = set()

    def add(run: WorkspaceRun | None, path: Path) -> None:
        if run is None or path in attributed:
            return
        attributed.add(path)
        owned[run.store_dir] += _size(path)

    for run in runs:
        add(run, run.store_dir)
    for store_root, files in working_copy_stores(root):
        run = run_holding_files(runs, files)
        add(run, store_root)
    for fingerprint_dir, run in _pre_finalize_dirs(root, runs):
        add(run, fingerprint_dir)
    by_experiment = _runs_by_experiment(runs)
    for run_dir in measurement_run_dirs(root, measurement_roots):
        add(by_experiment.get(recorded_experiment_id(run_dir) or ""), run_dir)
    total = _size(root) if root.is_dir() else 0
    sizes = tuple(RunSize(run, owned[run.store_dir]) for run in runs)
    return WorkspaceSize(
        runs=sizes,
        other_bytes=total - sum(size.bytes for size in sizes),
        total_bytes=total,
    )


def plan_workspace_cleanup(
    workspace_root: str | Path, *, measurement_roots: Sequence[str | Path] = ()
) -> CleanupPlan:
    """Preview superseded copies inside the workspace. Protect open stores, pending
    swaps, active measurements and pre-finalize copies without a verified undo
    receipt.

    A measurement needs a later complete registration with the same experiment and
    profile. Saved comparisons protect their inputs. An unreadable comparison
    protects every measurement.
    """

    root = Path(workspace_root)
    roots = measurement_roots_inside(root, measurement_roots)
    runs = workspace_runs(root)
    items: list[CleanupItem] = []
    not_checked: list[str] = []
    previews: list[tuple[Path, CleanupPreview]] = []

    for run_slot, run in _slots(root, runs):
        for field_dir in _field_dirs(run_slot):
            items.extend(
                CleanupItem(
                    "swap_copy",
                    path,
                    _size(path),
                    run.name if run else None,
                    f"{field_dir.name}: {_SWAP_COPY_WORDS[path.name]}",
                )
                for path in _spare_swap_copies(field_dir)
            )

    for store_root, files in working_copy_stores(root):
        run = run_holding_files(runs, files)
        run_name = run.name if run is not None else None
        try:
            with locked_working_copy(root, store_root) as store:
                if store is None:
                    not_checked.append(_open_now_sentence(files))
                    continue
                preview = build_cleanup_preview(store)
                undone = _undone_finalizations(store)
        except (
            AuthorityReceiptError,
            CleanupSafetyError,
            RecoveryStoreError,
            OSError,
            ValueError,
        ) as error:
            not_checked.append(_unverifiable_sentence(files, error))
            continue
        previews.append((store_root, preview))
        images = _image_names(files)
        items.extend(
            CleanupItem(
                "working_copy_history",
                entry.path,
                entry.bytes,
                run_name,
                f"{images}: "
                + ("an older save" if entry.kind == "generation" else "record of an earlier step"),
            )
            for entry in preview.entries
        )
        fingerprint_dir = pre_finalize_root(root) / store.identity.source_fingerprint
        for transaction_id in sorted(undone):
            copy = fingerprint_dir / transaction_id
            if copy.is_dir():
                items.append(
                    CleanupItem(
                        "pre_finalize_copy",
                        copy,
                        _size(copy),
                        run_name,
                        f"{images}: copy kept when it was finalized",
                    )
                )

    by_experiment = _runs_by_experiment(runs)
    try:
        superseded = _superseded_measurement_runs(root, roots)
    except UnreadableComparison as unreadable:
        not_checked.append(str(unreadable))
        superseded = []
    for run_dir in superseded:
        run = by_experiment.get(recorded_experiment_id(run_dir) or "")
        items.append(
            CleanupItem(
                "superseded_measurement",
                run_dir,
                _size(run_dir),
                run.name if run is not None else None,
                f"measurement folder {run_dir.name}",
            )
        )

    return CleanupPlan(
        workspace_root=root,
        measurement_roots=roots,
        items=tuple(sorted(items, key=lambda item: (item.kind, str(item.path)))),
        not_checked=tuple(not_checked),
        recovery_previews=tuple(previews),
    )


def remove_superseded_copies(plan: CleanupPlan) -> CleanupResult:
    """Re-verify ``plan`` against the live workspace and remove its listed copies,
    returning removed items and per-item failures. Raises ``CleanupPlanChanged``
    without deleting anything if the items or recovery previews changed. Each
    recovery store and swap copy is re-checked under its lock before deletion, and
    individual failures do not abort unrelated removals.
    """

    current = plan_workspace_cleanup(
        plan.workspace_root, measurement_roots=plan.measurement_roots
    )
    if current.items != plan.items or current.recovery_previews != plan.recovery_previews:
        raise CleanupPlanChanged(
            "The workspace changed since the list was made; nothing was removed. "
            "Look at the list again before removing."
        )
    removed: list[CleanupItem] = []
    failed: list[tuple[CleanupItem, str]] = []
    for store_root, preview in plan.recovery_previews:
        listed = [
            item
            for item in plan.items
            if item.kind == "working_copy_history" and _within(item.path, store_root)
        ]
        if not listed:
            continue
        try:
            with locked_working_copy(plan.workspace_root, store_root) as store:
                if store is None:
                    failed.extend(
                        (item, "the working copy was opened since the list was made")
                        for item in listed
                    )
                    continue
                gone = set(confirm_cleanup(store, preview))
        except (CleanupSafetyError, RecoveryStoreError, OSError) as error:
            failed.extend((item, _reason(error)) for item in listed)
            continue
        for item in listed:
            if item.path in gone:
                removed.append(item)
            else:
                failed.append((item, "the working copy's own check left it in place"))
    for item in plan.items:
        if item.kind == "working_copy_history":
            continue
        try:
            _remove_listed(plan.workspace_root, item)
        except OSError as error:
            failed.append((item, _reason(error)))
            continue
        removed.append(item)
    return CleanupResult(removed=tuple(removed), failed=tuple(failed))


# -- the pieces ---------------------------------------------------------------


def _slots(
    root: Path, runs: Sequence[WorkspaceRun]
) -> Iterator[tuple[Path, WorkspaceRun | None]]:
    by_slot = {run.store_dir: run for run in runs}
    cohorts = root / COHORT_STORE_DIRNAME
    if not cohorts.is_dir():
        return
    for slot in sorted(cohorts.iterdir(), key=lambda path: path.name):
        if slot.is_dir() and not slot.name.startswith("."):
            yield slot, by_slot.get(slot)


def _field_dirs(slot: Path) -> list[Path]:
    fields = slot / FIELDS_DIRNAME
    if not fields.is_dir():
        return []
    return sorted((path for path in fields.iterdir() if path.is_dir()), key=lambda p: p.name)


def _spare_swap_copies(field_dir: Path) -> list[Path]:
    """Return settled swap copies under ``field_dir`` that have a complete replacement
    in place and no pending discard, incoming record or active measurement snapshot.
    """

    spare: list[Path] = []
    waiting = any((field_dir / name).exists() for name in _SWAP_STILL_WAITING)
    if is_written_package(field_dir / PACKAGE_DIRNAME) and not waiting:
        spare.extend(
            field_dir / name for name in _PACKAGE_SWAP_COPIES if (field_dir / name).is_dir()
        )
    measuring_now = (field_dir / MEASURE_PACKAGE_SNAPSHOT_DIRNAME).exists()
    if measure_output_complete(field_dir / MEASURE_DIRNAME) and not measuring_now:
        spare.extend(
            field_dir / name for name in _MEASURE_SWAP_COPIES if (field_dir / name).is_dir()
        )
    return spare


def working_copy_stores(root: Path) -> Iterator[tuple[Path, tuple[Path, ...]]]:
    """Yield ``(store_dir, resolved_source_paths)`` for each working-copy store under
    ``root`` with a readable ``ownership.yaml``.
    """

    parent = root / WORKING_ANNOTATIONS_DIRNAME
    if not parent.is_dir():
        return
    for store_root in sorted(parent.iterdir(), key=lambda path: path.name):
        if store_root.name.startswith(".") or not store_root.is_dir():
            continue
        try:
            ownership = read_yaml(store_root / "ownership.yaml")
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not isinstance(ownership, dict):
            continue
        files = ownership.get("files")
        paths = tuple(
            Path(str(record.get("resolved_path")))
            for record in (files.values() if isinstance(files, dict) else ())
            if isinstance(record, dict) and record.get("resolved_path")
        )
        yield store_root, paths


@contextmanager
def locked_working_copy(root: Path, store_root: Path) -> Iterator[RecoveryStore | None]:
    """Non-blockingly lock ``store_root`` and yield its ``RecoveryStore``, or ``None``
    if already locked or awaiting remote-host lease confirmation.

    Raises ``RecoveryStoreError`` if ``ownership.yaml`` lacks ``source_fingerprint``
    or resolves to a different store.
    """

    ownership = read_yaml(store_root / "ownership.yaml")
    fingerprint = ownership.get("source_fingerprint") if isinstance(ownership, dict) else None
    if not isinstance(fingerprint, str):
        raise RecoveryStoreError(f"the working copy at {store_root} names no source")
    found = find_recovery_store_identity(root, fingerprint)
    if found is None or found[0] != store_root:
        raise RecoveryStoreError(f"the working copy at {store_root} could not be identified")
    identity = found[1]
    acquired = SourceEditLock.try_acquire(store_root, identity)
    if isinstance(acquired, SourceLockUnavailable):
        yield None
        return
    if isinstance(acquired, DifferentHostLeaseConfirmationRequired):
        acquired.cancel()
        yield None
        return
    with acquired as lock:
        yield RecoveryStore(store_root, identity, lock)


def _undone_finalizations(store: RecoveryStore) -> set[str]:
    """Return ``finalization_transaction_id`` values undone by reconciled
    ``unfinalize-*`` receipts, skipping receipts without a digest version so their
    pre-finalize copies stay protected.
    """

    undone: set[str] = set()
    for path in sorted(store.archive_root.iterdir(), key=lambda item: item.name):
        if not (path.is_file() and path.name.startswith("unfinalize-")):
            continue
        try:
            receipt = read_authority_receipt(path)
        except ReceiptWithoutDigestVersion:
            continue
        if not isinstance(receipt, UnfinalizeReceipt):
            continue
        if reconcile_authority_receipt(store, receipt).authority == "intended":
            undone.add(receipt.finalization_transaction_id)
    return undone


def pre_finalize_root(root: Path) -> Path:
    """Return the workspace directory holding pre-finalize backup copies keyed by source
    fingerprint.
    """
    return root / WORKING_ANNOTATIONS_DIRNAME / PRE_FINALIZE_DIRNAME


def _pre_finalize_dirs(
    root: Path, runs: Sequence[WorkspaceRun]
) -> Iterator[tuple[Path, WorkspaceRun | None]]:
    """Each source's folder of copies kept at finalizing, with the run it belongs to."""

    store_files = {
        working_copy_fingerprint(store_root): files for store_root, files in working_copy_stores(root)
    }
    parent = pre_finalize_root(root)
    if not parent.is_dir():
        return
    for fingerprint_dir in sorted(parent.iterdir(), key=lambda path: path.name):
        if fingerprint_dir.is_dir():
            files = store_files.get(fingerprint_dir.name, ())
            yield fingerprint_dir, run_holding_files(runs, files)


def working_copy_fingerprint(store_root: Path) -> str | None:
    """Read ``source_fingerprint`` from ``store_root/ownership.yaml``, or return
    ``None`` if missing, non-string or unreadable.
    """
    try:
        ownership = read_yaml(store_root / "ownership.yaml")
    except (OSError, ValueError, yaml.YAMLError):
        return None
    value = ownership.get("source_fingerprint") if isinstance(ownership, dict) else None
    return value if isinstance(value, str) else None


def run_holding_files(runs: Sequence[WorkspaceRun], files: Iterable[Path]) -> WorkspaceRun | None:
    """Return the run whose ``source_folder`` most deeply contains any path in
    ``files``, or ``None`` if none matches.
    """

    holders = [
        run
        for path in files
        for run in runs
        if run.source_folder is not None and _within(path, run.source_folder)
    ]
    if not holders:
        return None
    return max(holders, key=lambda run: len(Path(run.source_folder).parts))


def measurement_roots_inside(root: Path, roots: Sequence[str | Path]) -> tuple[Path, ...]:
    """Return deduplicated measurement roots located inside ``root``, with the default
    ``measurements/`` directory first.
    """
    chosen: list[Path] = []
    for candidate in (default_measurement_root(root), *(Path(path) for path in roots)):
        if _within(candidate, root) and candidate not in chosen:
            chosen.append(candidate)
    return tuple(chosen)


def measurement_run_dirs(root: Path, roots: Sequence[str | Path]) -> list[Path]:
    """Return immediate subdirectories containing ``batch_run.yaml`` across all
    workspace-internal measurement roots.
    """
    dirs: list[Path] = []
    for measurement_root in measurement_roots_inside(root, roots):
        if not measurement_root.is_dir():
            continue
        dirs.extend(
            path
            for path in sorted(measurement_root.iterdir(), key=lambda item: item.name)
            if path.is_dir() and (path / "batch_run.yaml").is_file()
        )
    return dirs


def _superseded_measurement_runs(root: Path, roots: Sequence[Path]) -> list[Path]:
    """Return workspace measurement runs superseded by a later registered ``complete``
    run of the same experiment and profile fingerprint.

    Excludes currently registered runs and any run referenced by a saved comparison
    (propagating ``UnreadableComparison`` if a comparison cannot be read).
    """

    compared = _runs_named_by_saved_comparisons(root)
    listed: dict[str, Path] = {}
    listed_dirs: set[str] = set()
    for entry in read_measurement_run_ledger(root):
        listed_dirs.add(_key(entry.result_dir))
        if entry.experiment_id is not None:
            listed[entry.experiment_id] = entry.result_dir
    superseded: list[Path] = []
    for run_dir in measurement_run_dirs(root, roots):
        if _key(run_dir) in listed_dirs or _key(run_dir) in compared:
            continue
        experiment_id = recorded_experiment_id(run_dir)
        newer = listed.get(experiment_id or "")
        if newer is None:
            continue
        measured, newer_measured = _measured_at(run_dir), _measured_at(newer)
        if measured is None or newer_measured is None or not measured < newer_measured:
            continue
        profile = _profile_fingerprint(run_dir)
        if profile is None or profile != _profile_fingerprint(newer):
            continue
        if _terminal_status(newer) != "complete":
            continue
        superseded.append(run_dir)
    return superseded


class UnreadableComparison(RuntimeError):
    """A saved comparison cannot identify the runs it uses."""
    def __init__(self, path: Path) -> None:
        super().__init__(
            f"The saved comparison {path.name} could not be read, so no measurement "
            "is listed: one it compares might be among them."
        )


def saved_comparisons(root: Path) -> tuple[tuple[str, frozenset[str]], ...]:
    """Return ``(name, resolved_run_paths)`` pairs for all saved comparisons under
    ``root``, falling back to the filename when ``name`` is blank.

    Raises ``UnreadableComparison`` if any comparison file is unreadable or lacks a
    ``runs`` list.
    """

    folder = root / SAVED_COMPARISONS_DIRNAME
    found: list[tuple[str, frozenset[str]]] = []
    if not folder.is_dir():
        return ()
    for path in sorted(folder.glob(f"*{PROJECT_FILENAME_SUFFIX}")):
        try:
            project = read_yaml(path)
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise UnreadableComparison(path) from error
        runs = project.get("runs") if isinstance(project, dict) else None
        if not isinstance(runs, list):
            raise UnreadableComparison(path)
        name = project.get("name")
        found.append(
            (
                name if isinstance(name, str) and name.strip() else path.name,
                frozenset(
                    _key(Path(str(run["path"])))
                    for run in runs
                    if isinstance(run, dict) and run.get("path")
                ),
            )
        )
    return tuple(found)


def _runs_named_by_saved_comparisons(root: Path) -> set[str]:
    """Return the resolved paths of all measurement runs referenced by saved
    comparisons, propagating ``UnreadableComparison`` if any comparison cannot be
    read.
    """

    return {key for _name, keys in saved_comparisons(root) for key in keys}


def _terminal_status(run_dir: Path) -> str | None:
    try:
        record = read_yaml(Path(run_dir) / RUN_RECORD_NAME)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    value = record.get("terminal_status") if isinstance(record, dict) else None
    return value if isinstance(value, str) else None


def _profile_fingerprint(run_dir: Path) -> str | None:
    try:
        manifest = read_yaml(Path(run_dir) / MEASUREMENT_RUN_MANIFEST_FILENAME)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(manifest, dict):
        return None
    value = manifest.get("measurement_profile_fingerprint")
    return value if isinstance(value, str) and value else None


def recorded_experiment_id(run_dir: Path) -> str | None:
    """Read ``experiment_id`` from ``run_dir/experiment.yaml``, or return ``None`` if
    missing or invalid.
    """
    try:
        return ExperimentMetadataStore(run_dir).read().experiment_id
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return None


def _measured_at(run_dir: Path) -> datetime | None:
    try:
        manifest = read_yaml(Path(run_dir) / MEASUREMENT_RUN_MANIFEST_FILENAME)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    stamp = manifest.get("timestamp_utc") if isinstance(manifest, dict) else None
    if not isinstance(stamp, str):
        return None
    try:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def _runs_by_experiment(runs: Sequence[WorkspaceRun]) -> dict[str, WorkspaceRun]:
    by_experiment: dict[str, WorkspaceRun] = {}
    for run in runs:
        experiment_id = recorded_experiment_id(run.store_dir)
        if experiment_id:
            by_experiment[experiment_id] = run
    return by_experiment


def _remove_listed(root: Path, item: CleanupItem) -> None:
    """Remove one listed copy, checking again that it is what was listed."""

    path = item.path
    if not _within(path, root) or path == root:
        raise OSError(f"{path} is not inside the workspace")
    ensure_path_not_reparse_point(path)
    if item.kind == "swap_copy":
        field_dir = path.parent
        with field_dir_lock(field_dir):
            if path not in _spare_swap_copies(field_dir):
                raise OSError("the image's swap changed since the list was made")
            shutil.rmtree(path)
        return
    shutil.rmtree(path)


def _size(path: Path) -> int:
    """Bytes of the files under ``path``, without following links or junctions."""

    try:
        info = path.lstat()
    except OSError:
        return 0
    if not stat.S_ISDIR(info.st_mode):
        return info.st_size if stat.S_ISREG(info.st_mode) else 0
    if _is_link(path, info):
        return 0
    total = 0
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                total += _size(Path(entry.path))
    except OSError:
        return total
    return total


def _is_link(path: Path, info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _within(path: Path, root: Path) -> bool:
    try:
        resolved, base = Path(path).resolve(), Path(root).resolve()
    except OSError:
        return False
    return resolved == base or base in resolved.parents


def _key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _image_names(files: Sequence[Path]) -> str:
    """The image a working copy belongs to, by its first channel file."""

    names = sorted({path.name for path in files})
    if not names:
        return "an image"
    others = len(names) - 1
    if not others:
        return names[0]
    return f"{names[0]} and {others} other channel file{'s' if others > 1 else ''}"


def _open_now_sentence(files: Sequence[Path]) -> str:
    return (
        f"The working copy of {_image_names(files)} is open now, so its older saves "
        "were not looked at; they are listed once another image is open."
    )


def _unverifiable_sentence(files: Sequence[Path], error: BaseException) -> str:
    return (
        f"The working copy of {_image_names(files)} could not be checked, so nothing "
        f"of it is listed ({_reason(error)})."
    )


def _reason(error: BaseException) -> str:
    return str(error) or type(error).__name__


__all__ = [
    "CLEANUP_KIND_WORDS",
    "CleanupItem",
    "CleanupKind",
    "CleanupPlan",
    "CleanupPlanChanged",
    "CleanupResult",
    "DEFAULT_MEASUREMENTS_DIRNAME",
    "RunSize",
    "UnreadableComparison",
    "WorkspaceSize",
    "default_measurement_root",
    "locked_working_copy",
    "measurement_roots_inside",
    "measurement_run_dirs",
    "plan_workspace_cleanup",
    "pre_finalize_root",
    "recorded_experiment_id",
    "remove_superseded_copies",
    "run_holding_files",
    "saved_comparisons",
    "working_copy_fingerprint",
    "working_copy_stores",
    "workspace_size",
]
