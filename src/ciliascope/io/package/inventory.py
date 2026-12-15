"""Metadata-only inventory of the packages in a workspace's packages folder.

Every package-shaped folder is listed, finalized or not: the inventory says
whether each one's manifest reads and agrees with where it is filed, and
whether it holds a finalization record.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import yaml

from ciliascope.io.package.discovery import enumerate_package_candidates
from ciliascope.io.package.naming import package_bucket_dir_name
from ciliascope.contracts.sample_package_errors import (
    CILIAML_PACKAGE_REFUSAL,
    SamplePackageSemanticError,
)
from ciliascope.io.package.manifest_file import (
    read_package_manifest,
    refuse_package_ciliaml_wrote,
)
from ciliascope.io.workspace.ledger import LedgerEntry, read_workspace_ledger


class PackageMetadataState(StrEnum):
    """Whether a package's manifest reads and agrees with where the package is filed."""

    STRUCTURALLY_ELIGIBLE = "structurally_eligible"
    METADATA_REJECTED = "metadata_rejected"


class ExportHistoryState(StrEnum):
    """Whether the workspace's finalization ledger could be read."""

    READABLE = "readable"
    UNKNOWN = "unknown"


class InventoryIssueKind(StrEnum):
    """What an :class:`InventoryIssue` reports.

    ``MALFORMED_MANIFEST``: a ``sample.yaml`` that cannot be read.
    ``DUPLICATE_KEY``: two eligible packages with one stable key.
    ``STALE_LEDGER_KEY``: a record of the ledger with no eligible package.
    ``DIRECTORY_ONLY``: a package folder with no ``sample.yaml``.
    ``KEY_DISAGREEMENT``: a manifest that disagrees with where it is filed.
    ``UNREADABLE_LEDGER``: a ledger that cannot be read or ordered.
    ``REFUSED_BY_READER``: a package the reader refuses unread.
    """

    MALFORMED_MANIFEST = "malformed_manifest"
    DUPLICATE_KEY = "duplicate_key"
    STALE_LEDGER_KEY = "stale_ledger_key"
    DIRECTORY_ONLY = "directory_only"
    KEY_DISAGREEMENT = "key_disagreement"
    UNREADABLE_LEDGER = "unreadable_ledger"
    # The package reader refuses the package before parsing it (one CiliaML
    # wrote); the reason is the reader's sentence.
    REFUSED_BY_READER = "refused_by_reader"


class _UnreadableLedgerTimestampError(ValueError):
    """A ledger timestamp cannot participate in export-history ordering."""


@dataclass(frozen=True)
class InventoryIssue:
    """One problem the inventory found.

    Attributes
    ----------
    kind : InventoryIssueKind
        What the problem is.
    stable_key : str | None
        The package's stable key; ``None`` for a ledger-wide problem.
    path : Path
        The package folder, or the ledger file.
    reason : str
        The problem in words.
    """

    kind: InventoryIssueKind
    stable_key: str | None
    path: Path
    reason: str


@dataclass(frozen=True)
class PackageInventoryRecord:
    """One package-shaped folder of a workspace, as its manifest describes it.

    Attributes
    ----------
    stable_key : str
        ``source:<fingerprint>:<sample_id>``, else
        ``slide:<slide_id>:<sample_id>``, else
        ``path:<bucket>/<sample folder>`` (also used when the manifest could
        not be read).
    path : Path
        The package folder.
    state : PackageMetadataState
        A structural question: whether the manifest reads and agrees with
        where the package is filed.
    carries_finalization_record : bool
        A different question: whether the manifest holds a finalization
        record. A structurally eligible package without one is unfinished
        work and is not a finalized package; whoever counts or names
        finalized packages reads this field. False when the manifest could
        not be read.
    """

    stable_key: str
    path: Path
    state: PackageMetadataState
    carries_finalization_record: bool = False


@dataclass(frozen=True)
class WorkspaceInventory:
    """Every package folder of a workspace, with its export history.

    Attributes
    ----------
    records : tuple[PackageInventoryRecord, ...]
        One record per package folder.
    export_history_state : ExportHistoryState
        Whether the finalization ledger could be read.
    not_yet_returned_count : int | None
        Finalized, eligible packages finalized after their last export or
        never exported; ``None`` when the ledger could not be read.
    issues : tuple[InventoryIssue, ...]
        Every problem found.
    """

    records: tuple[PackageInventoryRecord, ...]
    export_history_state: ExportHistoryState
    not_yet_returned_count: int | None
    issues: tuple[InventoryIssue, ...]


def manifest_carries_finalization_record(manifest: Mapping[str, object]) -> bool:
    """Whether a package manifest holds a finalization record at all.

    A package that was scaffolded from images and masks and never saved for
    training has none: it is unfinished work, not a damaged package. A
    manifest that holds a record can still fail the finalization checks;
    whether the record is valid is the validator's question, not this one.

    Parameters
    ----------
    manifest : Mapping[str, object]
        A parsed ``sample.yaml``.

    Returns
    -------
    bool
        Whether ``finalization`` is a mapping.
    """

    return isinstance(manifest.get("finalization"), dict)


def _manifest_key(payload: dict[str, object], path: Path) -> str:
    sample_id = payload.get("sample_id")
    fingerprint = payload.get("source_fingerprint")
    slide_id = payload.get("slide_id")
    if isinstance(fingerprint, str) and fingerprint.strip():
        return f"source:{fingerprint.strip()}:{sample_id}"
    if isinstance(slide_id, str) and slide_id.strip():
        return f"slide:{slide_id.strip()}:{sample_id}"
    return f"path:{path.parent.name}/{path.name}"


def _ledger_key(entry: LedgerEntry) -> str:
    if entry.source_fingerprint:
        return f"source:{entry.source_fingerprint}:{entry.sample_id}"
    if entry.slide_id:
        return f"slide:{entry.slide_id}:{entry.sample_id}"
    return f"ledger:{entry.sample_id}"


def _needs_return(entry: LedgerEntry | None) -> bool:
    if entry is None or not entry.exported_history:
        return True
    if entry.finalized_at is None:
        return False
    try:
        finalized = datetime.fromisoformat(entry.finalized_at.replace("Z", "+00:00"))
        exports = [
            datetime.fromisoformat(item.exported_at_utc.replace("Z", "+00:00"))
            for item in entry.exported_history
        ]
    except ValueError as exc:
        raise _UnreadableLedgerTimestampError(
            f"sample {entry.sample_id!r} has an invalid export-history timestamp"
        ) from exc
    if len({value.utcoffset() is not None for value in [finalized, *exports]}) > 1:
        raise _UnreadableLedgerTimestampError(
            f"sample {entry.sample_id!r} mixes timezone-aware and naive timestamps"
        )
    last_export = max(exports)
    return finalized > last_export


def _structural_problem(payload: dict[str, object], path: Path) -> str | None:
    sample_id = payload.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        return "sample.yaml is missing a usable sample_id"
    if sample_id != path.name:
        return f"sample_id {sample_id!r} disagrees with directory {path.name!r}"
    slide_id = payload.get("slide_id")
    fingerprint = payload.get("source_fingerprint")
    if isinstance(slide_id, str) and slide_id.strip():
        expected_bucket = slide_id.strip()
    elif isinstance(fingerprint, str) and fingerprint.strip():
        try:
            expected_bucket = package_bucket_dir_name(None, fingerprint.strip())
        except ValueError as exc:
            return f"source_fingerprint is unusable: {exc}"
    else:
        return "sample.yaml needs slide_id or source_fingerprint for package identity"
    if path.parent.name != expected_bucket:
        return (
            f"package bucket {path.parent.name!r} disagrees with "
            f"metadata bucket {expected_bucket!r}"
        )
    return None


def _record_candidate(
    candidate: Path,
) -> tuple[PackageInventoryRecord, InventoryIssue | None]:
    manifest = candidate / "sample.yaml"
    fallback_key = f"path:{candidate.parent.name}/{candidate.name}"
    if not manifest.is_file():
        return (
            PackageInventoryRecord(
                fallback_key,
                candidate,
                PackageMetadataState.METADATA_REJECTED,
            ),
            InventoryIssue(
                InventoryIssueKind.DIRECTORY_ONLY,
                fallback_key,
                candidate,
                "package candidate has no sample.yaml",
            ),
        )
    # The manifest is read here rather than through the package reader, so
    # the reader's refusal of a package CiliaML wrote is made here too, before
    # the manifest is parsed: its finalization record is CiliaML's and is not
    # read, so the package is neither finalized nor waiting to be exported.
    try:
        refuse_package_ciliaml_wrote(candidate)
    except SamplePackageSemanticError:
        return (
            PackageInventoryRecord(
                fallback_key,
                candidate,
                PackageMetadataState.METADATA_REJECTED,
            ),
            InventoryIssue(
                InventoryIssueKind.REFUSED_BY_READER,
                fallback_key,
                candidate,
                CILIAML_PACKAGE_REFUSAL,
            ),
        )
    try:
        payload = read_package_manifest(manifest)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
        return (
            PackageInventoryRecord(
                fallback_key,
                candidate,
                PackageMetadataState.METADATA_REJECTED,
            ),
            InventoryIssue(
                InventoryIssueKind.MALFORMED_MANIFEST,
                fallback_key,
                candidate,
                f"sample.yaml could not be read: {exc}",
            ),
        )
    key = _manifest_key(payload, candidate)
    finalized = manifest_carries_finalization_record(payload)
    problem = _structural_problem(payload, candidate)
    if problem is not None:
        return (
            PackageInventoryRecord(
                key,
                candidate,
                PackageMetadataState.METADATA_REJECTED,
                finalized,
            ),
            InventoryIssue(
                InventoryIssueKind.KEY_DISAGREEMENT,
                key,
                candidate,
                problem,
            ),
        )
    return (
        PackageInventoryRecord(
            key,
            candidate,
            PackageMetadataState.STRUCTURALLY_ELIGIBLE,
            finalized,
        ),
        None,
    )


def read_workspace_inventory(
    workspace_root: Path,
    *,
    packages_dir: Path | None = None,
) -> WorkspaceInventory:
    """Read package manifests and export history without opening payload arrays.

    Parameters
    ----------
    workspace_root : Path
        The workspace; its finalization ledger
        (``finalization-ledger.yaml``) is the export history wherever the
        packages are.
    packages_dir : Path | None
        The folder finalization writes packages to; ``None`` means
        ``<workspace_root>/packages``.

    Returns
    -------
    WorkspaceInventory
        A record for every non-hidden ``<bucket>/<sample>`` folder. Problems
        are reported as issues, not raised: eligible packages sharing a
        stable key are all marked rejected, and an unreadable ledger, or one
        whose timestamps cannot be ordered, leaves the export history
        unknown.
    """

    workspace = Path(workspace_root)
    packages = Path(packages_dir) if packages_dir is not None else workspace / "packages"
    records: list[PackageInventoryRecord] = []
    issues: list[InventoryIssue] = []
    for candidate in enumerate_package_candidates(packages):
        record, issue = _record_candidate(candidate)
        records.append(record)
        if issue is not None:
            issues.append(issue)

    counts = Counter(
        record.stable_key
        for record in records
        if record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
    )
    duplicates = {key for key, count in counts.items() if count > 1}
    if duplicates:
        records = [
            replace(record, state=PackageMetadataState.METADATA_REJECTED)
            if record.stable_key in duplicates
            else record
            for record in records
        ]
        for record in records:
            if record.stable_key in duplicates:
                issues.append(
                    InventoryIssue(
                        InventoryIssueKind.DUPLICATE_KEY,
                        record.stable_key,
                        record.path,
                        "more than one package candidate has this stable key",
                    )
                )

    ledger_path = workspace / "finalization-ledger.yaml"
    try:
        entries = read_workspace_ledger(workspace)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
        issues.append(
            InventoryIssue(
                InventoryIssueKind.UNREADABLE_LEDGER,
                None,
                ledger_path,
                f"finalization ledger is unreadable: {exc}",
            )
        )
        return WorkspaceInventory(
            tuple(records), ExportHistoryState.UNKNOWN, None, tuple(issues)
        )

    eligible_keys = {
        record.stable_key
        for record in records
        if record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
    }
    ledger_by_key = {_ledger_key(entry): entry for entry in entries}
    for key in sorted(set(ledger_by_key) - eligible_keys):
        issues.append(
            InventoryIssue(
                InventoryIssueKind.STALE_LEDGER_KEY,
                key,
                ledger_path,
                "finalization ledger key has no eligible package directory",
            )
        )
    # Only a finalized package can be returned, so a structurally eligible
    # package without a finalization record is not counted as waiting to
    # be. The ledger's entry for every eligible package is still read, so
    # an unusable timestamp in any of them marks the export history unreadable.
    finalized_keys = {
        record.stable_key
        for record in records
        if record.state is PackageMetadataState.STRUCTURALLY_ELIGIBLE
        and record.carries_finalization_record
    }
    try:
        not_returned = sum(
            1
            for key in sorted(eligible_keys)
            if _needs_return(ledger_by_key.get(key)) and key in finalized_keys
        )
    except _UnreadableLedgerTimestampError as exc:
        issues.append(
            InventoryIssue(
                InventoryIssueKind.UNREADABLE_LEDGER,
                None,
                ledger_path,
                f"finalization ledger is unreadable: {exc}",
            )
        )
        return WorkspaceInventory(
            tuple(records), ExportHistoryState.UNKNOWN, None, tuple(issues)
        )
    return WorkspaceInventory(
        tuple(records), ExportHistoryState.READABLE, not_returned, tuple(issues)
    )


__all__ = [
    "ExportHistoryState",
    "InventoryIssue",
    "InventoryIssueKind",
    "PackageInventoryRecord",
    "PackageMetadataState",
    "WorkspaceInventory",
    "manifest_carries_finalization_record",
    "read_workspace_inventory",
]
