"""Recover interrupted workspace writes at startup. Restore readable backups, move
damaged records aside, remove stale temporary files and marked unfinished
generations, and reconcile receipts. Leave CiliaML data and legacy source directories
untouched.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.io.atomic import fsync_parent_best_effort
from ciliascope.io.workspace.audit_events import AUDIT_EVENTS_FILENAME
from ciliascope.io.workspace.ciliaml_workspace import (
    is_ciliaml_root_record,
    is_ciliaml_working_copy,
)
from ciliascope.io.workspace.ledger import LEDGER_FILENAME, read_workspace_ledger
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.name_lists import some_names

if TYPE_CHECKING:
    from ciliascope.io.workspace.recovery_store import RecoveryStore
    from ciliascope.io.workspace.recovery_receipts import ReconciliationResult

# The raw reasons behind a start-up note. The plugin's log file records the
# core's "ciliascope" logger tree, so they are written where the note says
# they are; a command-line or notebook caller sees them through its own
# configuration of that tree.
_LOG = logging.getLogger(__name__)

WORKING_ANNOTATIONS_DIRNAME = "working-annotations"
_BROKEN_INFIX = ".broken-"
_HIDDEN_WORKING_SIBLING = re.compile(
    r"^\.(?P<key>[A-Za-z0-9][A-Za-z0-9._-]*)\.(?P<kind>tmp|backup)-.+$"
)
_SOURCE_KEYED_WORKING_COPY = re.compile(r"^source-[0-9a-f]{24}$")


@dataclass(frozen=True)
class RecoveredFile:
    """One workspace-root file moved aside because it could not be read."""

    original_name: str
    moved_to: Path
    reason: str


@dataclass(frozen=True)
class RepairedWorkingSnapshot:
    """One hidden working-snapshot writer sibling repaired during launch."""

    working_key: str
    sibling_name: str
    action: str
    location: str | None = None
    """Where the working copy lies under the workspace, when not under
    ``working-annotations/current/<working_key>``."""


@dataclass(frozen=True)
class WorkspaceRecoveryResult:
    """Outcome of a launch-time workspace-root recovery sweep."""

    recovered: tuple[RecoveredFile, ...] = ()
    repaired: tuple[RepairedWorkingSnapshot, ...] = ()
    reconciliations: tuple[ReconciliationResult, ...] = ()
    left_as_ciliamls: tuple[str, ...] = ()
    """Root records this version cannot read that CiliaML wrote, left where they are."""

    def status_note(self, *, when: str = "On start") -> str | None:
        """Format a plain-language status note describing CiliaML records left
        untouched, files moved aside, and working-copy repairs (prefixed with
        ``when``), or ``None`` if nothing is reportable.
        """

        parts: list[str] = []
        if self.left_as_ciliamls:
            names = some_names(self.left_as_ciliamls)
            verb = "was" if len(self.left_as_ciliamls) == 1 else "were"
            parts.append(
                f"{names} {verb} written by CiliaML, the earlier name of CiliaSCOPE, in a form "
                "this version cannot read, and left as found."
            )
        for item in self.recovered:
            parts.append(
                f"{when}, {_described(item.original_name)} could not be read, so it was "
                f"moved aside as {item.moved_to.name} in {item.moved_to.parent}, where it is "
                "kept in case it is needed."
            )
        for item in self.repaired:
            parts.append(_repair_sentence(item, when))
        return " ".join(parts) or None


def _described(name: str) -> str:
    """What a workspace record the sweep moved aside is, in plain words, with its name."""

    if name == LEDGER_FILENAME:
        return f"the list of finalized packages ({LEDGER_FILENAME})"
    if name == AUDIT_EVENTS_FILENAME:
        return f"the log of finalize and unfinalize steps ({AUDIT_EVENTS_FILENAME})"
    return f"the saved draft kept in {WORKING_ANNOTATIONS_DIRNAME}/current/{name}"


def _repair_sentence(item: RepairedWorkingSnapshot, when: str) -> str:
    """What one repair of an interrupted working-copy save did, in plain words.

    ``when`` opens the sentence and says when the sweep ran, as in
    :meth:`WorkspaceRecoveryResult.status_note`.
    """

    where = item.location or f"{WORKING_ANNOTATIONS_DIRNAME}/current/{item.working_key}"
    if item.action == "restored hidden backup":
        return (
            f"{when}, the saved draft in {where} was restored from the copy its last "
            "save had kept."
        )
    if item.action == "removed stale temporary snapshot":
        return (
            f"{when}, what a save of the draft in {where} that never finished "
            "had written was cleared away."
        )
    if item.action == "removed stale backup":
        return (
            f"{when}, a spare copy of the saved draft in {where}, kept by a save that "
            "has since finished, was removed."
        )
    return f"{when}, the saved draft in {where} was repaired."


def recover_workspace_root(
    workspace_root: str | Path,
    *,
    now: datetime | None = None,
    recovery_stores: Sequence[RecoveryStore] = (),
) -> WorkspaceRecoveryResult:
    """Recover the workspace and reconcile open stores, skipping individual OSError
    failures. Use the supplied time for broken-file names. Exclude open stores from
    the snapshot sweep.
    """

    root = Path(workspace_root)
    if not root.is_dir():
        return WorkspaceRecoveryResult()
    tag_time = now if now is not None else datetime.now(UTC)
    recovered: list[RecoveredFile] = []
    repaired: list[RepairedWorkingSnapshot] = []
    left_as_ciliamls: list[str] = []
    for path, reason in _unreadable_workspace_root_files(root, left_as_ciliamls):
        moved = _move_aside(path, tag_time=tag_time)
        if moved is not None:
            recovered.append(
                RecoveredFile(original_name=path.name, moved_to=moved, reason=reason)
            )
    current_dir = root / WORKING_ANNOTATIONS_DIRNAME / "current"
    if current_dir.is_dir():
        importer_owned_keys = {
            store.identity.working_key for store in recovery_stores
        }
        importer_owned_keys.update(_source_keyed_working_copies(current_dir))
        importer_owned_keys.update(_ciliaml_working_copies(current_dir))
        repaired.extend(
            _repair_hidden_working_siblings(
                current_dir,
                excluded_working_keys=importer_owned_keys,
            )
        )
        snapshot_recovered, snapshot_repaired = _recover_visible_working_snapshots(
            current_dir,
            tag_time=tag_time,
            excluded_working_keys=importer_owned_keys,
        )
        recovered.extend(snapshot_recovered)
        repaired.extend(snapshot_repaired)
    repaired.extend(_remove_generations_of_unfinished_saves(root / WORKING_ANNOTATIONS_DIRNAME))
    from ciliascope.io.workspace.recovery_receipts import reconcile_authority_receipts

    # What checking each open working copy's recorded steps found is logged;
    # a person meets a blocked step as the reason the image opens read-only.
    reconciliations: list[ReconciliationResult] = []
    for store in recovery_stores:
        results = reconcile_authority_receipts(store)
        reconciliations.extend(results)
        image = _image_name(store)
        for result in results:
            for warning in result.warnings:
                _LOG.info("checkpoint of %s: %s", image, warning)
            if result.blocked_reason is not None:
                _LOG.warning(
                    "checkpoint of %s is held read-only: %s", image, result.blocked_reason
                )
    for item in recovered:
        _LOG.warning(
            "moved %s aside as %s: %s", item.original_name, item.moved_to, item.reason
        )
    for item in repaired:
        _LOG.info("%s: %s (%s)", item.working_key, item.action, item.sibling_name)
    return WorkspaceRecoveryResult(
        recovered=tuple(recovered),
        repaired=tuple(repaired),
        reconciliations=tuple(reconciliations),
        left_as_ciliamls=tuple(left_as_ciliamls),
    )


def _image_name(store: RecoveryStore) -> str:
    """The image a working copy belongs to, by the names of its image files."""

    names = sorted(
        {Path(source.resolved_path).name for source in store.identity.files.values()}
    )
    if not names:
        return store.identity.working_key
    return names[0] if len(names) == 1 else f"{names[0]} (and {len(names) - 1} more files)"


def _unreadable_workspace_root_files(
    root: Path, left_as_ciliamls: list[str]
) -> Iterator[tuple[Path, str]]:
    """Yield ``(path, reason)`` for unreadable ``finalization-ledger.yaml`` and
    ``audit-events.yaml`` files under ``root``, appending CiliaML-written ones to
    ``left_as_ciliamls`` instead of yielding them.
    """

    ledger_path = root / LEDGER_FILENAME
    if ledger_path.is_file():
        reason = _ledger_failure(root)
        if reason is not None:
            if is_ciliaml_root_record(root, LEDGER_FILENAME):
                left_as_ciliamls.append(LEDGER_FILENAME)
            else:
                yield ledger_path, reason

    audit_path = root / AUDIT_EVENTS_FILENAME
    if audit_path.is_file():
        reason = _audit_failure(audit_path)
        if reason is not None:
            if is_ciliaml_root_record(root, AUDIT_EVENTS_FILENAME):
                left_as_ciliamls.append(AUDIT_EVENTS_FILENAME)
            else:
                yield audit_path, reason


def _ledger_failure(root: Path) -> str | None:
    try:
        read_workspace_ledger(root)
    except ValueError as exc:
        return str(exc)
    except OSError:
        # A read error that is not a parse failure (a transient permission or
        # device error) is not corruption; leave the file in place.
        return None
    return None


def _audit_failure(audit_path: Path) -> str | None:
    try:
        parsed = read_yaml_document(audit_path)
    except OSError:
        return None
    except Exception as exc:
        return f"audit log is not valid YAML: {exc}"
    if parsed is None or isinstance(parsed, list):
        return None
    return f"audit log must be a YAML list, got {type(parsed).__name__}"


def _source_keyed_working_copies(current_dir: Path) -> set[str]:
    """Return working keys under ``current_dir`` matching legacy ``source-<24 hex>``
    names (or their hidden siblings) so the sweep leaves them untouched.
    """

    owned: set[str] = set()
    for entry in current_dir.iterdir():
        if _SOURCE_KEYED_WORKING_COPY.fullmatch(entry.name):
            owned.add(entry.name)
            continue
        hidden = _HIDDEN_WORKING_SIBLING.fullmatch(entry.name)
        if hidden is not None and _SOURCE_KEYED_WORKING_COPY.fullmatch(
            hidden.group("key")
        ):
            owned.add(hidden.group("key"))
    return owned


def _remove_generations_of_unfinished_saves(
    working_annotations: Path,
) -> list[RepairedWorkingSnapshot]:
    """Remove generation directories under ``working_annotations`` that carry an
    ``UNFINISHED_GENERATION_SUFFIX`` marker (and remove the marker afterward),
    skipping any that still fail deletion.
    """

    from ciliascope.io.workspace.recovery_store import UNFINISHED_GENERATION_SUFFIX

    repairs: list[RepairedWorkingSnapshot] = []
    if not working_annotations.is_dir():
        return repairs
    for store in sorted(working_annotations.iterdir(), key=lambda path: path.name):
        generations = store / "generations"
        if store.name == "current" or store.name.startswith(".") or not generations.is_dir():
            continue
        for marker in sorted(generations.glob(f".*{UNFINISHED_GENERATION_SUFFIX}")):
            name = marker.name[1 : -len(UNFINISHED_GENERATION_SUFFIX)]
            leftover = generations / name
            if leftover.exists() and not _remove_snapshot_sibling(leftover):
                continue
            if not _remove_snapshot_sibling(marker):
                continue
            repairs.append(
                RepairedWorkingSnapshot(
                    working_key=store.name,
                    sibling_name=name,
                    action="removed stale temporary snapshot",
                    location=f"{WORKING_ANNOTATIONS_DIRNAME}/{store.name}",
                )
            )
    return repairs


def _ciliaml_working_copies(current_dir: Path) -> set[str]:
    """The working copies under ``current`` that CiliaML wrote, with their hidden siblings' keys.

    Nothing CiliaML wrote is moved or removed, so such a working copy, and
    every hidden copy of the same key, is left exactly as it is.
    """

    owned: set[str] = set()
    for entry in current_dir.iterdir():
        if not entry.is_dir() or not is_ciliaml_working_copy(entry):
            continue
        hidden = _HIDDEN_WORKING_SIBLING.fullmatch(entry.name)
        owned.add(hidden.group("key") if hidden is not None else entry.name)
    return owned


def _repair_hidden_working_siblings(
    current_dir: Path,
    *,
    excluded_working_keys: set[str] | None = None,
) -> list[RepairedWorkingSnapshot]:
    repairs: list[RepairedWorkingSnapshot] = []
    excluded = excluded_working_keys or set()
    groups = _hidden_working_siblings_by_key(current_dir)
    for working_key in sorted(groups):
        if working_key in excluded:
            continue
        siblings = groups[working_key]
        for temp_dir in siblings["tmp"]:
            if _remove_snapshot_sibling(temp_dir):
                repairs.append(
                    RepairedWorkingSnapshot(
                        working_key=working_key,
                        sibling_name=temp_dir.name,
                        action="removed stale temporary snapshot",
                    )
                )
        target = current_dir / working_key
        if target.exists():
            continue
        backup = _newest_readable_backup(siblings["backup"])
        if backup is None:
            continue
        try:
            os.replace(backup, target)
        except OSError:
            continue
        fsync_parent_best_effort(current_dir)
        if _working_snapshot_failure(target) is not None:
            continue
        repairs.append(
            RepairedWorkingSnapshot(
                working_key=working_key,
                sibling_name=backup.name,
                action="restored hidden backup",
            )
        )
    return repairs


def _recover_visible_working_snapshots(
    current_dir: Path,
    *,
    tag_time: datetime,
    excluded_working_keys: set[str] | None = None,
) -> tuple[list[RecoveredFile], list[RepairedWorkingSnapshot]]:
    recovered: list[RecoveredFile] = []
    repaired: list[RepairedWorkingSnapshot] = []
    excluded = excluded_working_keys or set()
    for entry in sorted(current_dir.iterdir()):
        if not entry.is_dir():
            continue
        if (
            entry.name in excluded
            or entry.name.startswith(".")
            or _BROKEN_INFIX in entry.name
        ):
            continue
        reason = _working_snapshot_failure(entry)
        if reason is None:
            repaired.extend(_remove_stale_backups_for_key(current_dir, entry.name))
            continue
        backup = _newest_readable_backup(_backup_siblings_for_key(current_dir, entry.name))
        if backup is None:
            moved = _move_aside(entry, tag_time=tag_time)
            if moved is not None:
                recovered.append(
                    RecoveredFile(
                        original_name=entry.name,
                        moved_to=moved,
                        reason=reason,
                    )
                )
            continue
        moved = _move_aside(entry, tag_time=tag_time)
        if moved is None:
            continue
        recovered.append(
            RecoveredFile(original_name=entry.name, moved_to=moved, reason=reason)
        )
        try:
            os.replace(backup, entry)
        except OSError:
            continue
        fsync_parent_best_effort(current_dir)
        if _working_snapshot_failure(entry) is not None:
            continue
        repaired.append(
            RepairedWorkingSnapshot(
                working_key=entry.name,
                sibling_name=backup.name,
                action="restored hidden backup",
            )
        )
        repaired.extend(_remove_stale_backups_for_key(current_dir, entry.name))
    return recovered, repaired


def _hidden_working_siblings_by_key(
    current_dir: Path,
) -> dict[str, dict[str, list[Path]]]:
    groups: dict[str, dict[str, list[Path]]] = {}
    for entry in current_dir.iterdir():
        match = _HIDDEN_WORKING_SIBLING.match(entry.name)
        if match is None:
            continue
        group = groups.setdefault(match.group("key"), {"tmp": [], "backup": []})
        group[match.group("kind")].append(entry)
    for siblings in groups.values():
        siblings["tmp"].sort(key=lambda path: path.name)
        siblings["backup"] = _sort_newest_first(siblings["backup"])
    return groups


def _backup_siblings_for_key(current_dir: Path, working_key: str) -> list[Path]:
    groups = _hidden_working_siblings_by_key(current_dir)
    return groups.get(working_key, {}).get("backup", [])


def _newest_readable_backup(backups: list[Path]) -> Path | None:
    for backup in _sort_newest_first(backups):
        if backup.is_dir() and _working_snapshot_failure(backup) is None:
            return backup
    return None


def _remove_stale_backups_for_key(
    current_dir: Path,
    working_key: str,
) -> list[RepairedWorkingSnapshot]:
    repairs: list[RepairedWorkingSnapshot] = []
    for backup in _backup_siblings_for_key(current_dir, working_key):
        if _remove_snapshot_sibling(backup):
            repairs.append(
                RepairedWorkingSnapshot(
                    working_key=working_key,
                    sibling_name=backup.name,
                    action="removed stale backup",
                )
            )
    return repairs


def _sort_newest_first(paths: list[Path]) -> list[Path]:
    def _sort_key(path: Path) -> tuple[int, str]:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = -1
        return mtime, path.name

    return sorted(paths, key=_sort_key, reverse=True)


def _working_snapshot_failure(snapshot_dir: Path) -> str | None:
    # Imported lazily: validating a snapshot pulls in zarr, and the launch path
    # should not pay that import cost when there is nothing to recover. The probe
    # is metadata-only so validating every live snapshot does not reload every
    # stored image on launch.
    from ciliascope.io.workspace.working_annotations import assert_working_snapshot_readable

    try:
        assert_working_snapshot_readable(snapshot_dir)
    except Exception as exc:
        # Any read failure makes the snapshot unusable, whether the manifest is
        # malformed, the zarr store is truncated, or the manifest is missing
        # entirely (an interrupted write left a bare directory). Moving it aside
        # is the containment; under a genuine transient disk fault the rename in
        # ``_move_aside`` fails too and the snapshot is left untouched.
        if not (snapshot_dir / "working.yaml").is_file():
            return "working snapshot has no manifest"
        return f"working snapshot could not be read: {exc}"
    return None


def _remove_snapshot_sibling(path: Path) -> bool:
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        return False
    fsync_parent_best_effort(path.parent)
    return not path.exists()


def _move_aside(path: Path, *, tag_time: datetime) -> Path | None:
    """Atomically rename file or directory ``path`` to a non-colliding
    ``<name>.broken-<utc>`` (or ``-2``, ``-3``, ...) sibling and best-effort fsync
    its parent, returning the destination or ``None`` on ``OSError``.
    """

    tag = tag_time.strftime("%Y%m%dT%H%M%SZ")
    base = path.with_name(f"{path.name}{_BROKEN_INFIX}{tag}")
    destination = base
    counter = 2
    while destination.exists():
        destination = base.with_name(f"{base.name}-{counter}")
        counter += 1
    try:
        os.replace(path, destination)
    except OSError:
        return None
    fsync_parent_best_effort(path.parent)
    return destination


__all__ = [
    "RecoveredFile",
    "RepairedWorkingSnapshot",
    "WorkspaceRecoveryResult",
    "recover_workspace_root",
]
