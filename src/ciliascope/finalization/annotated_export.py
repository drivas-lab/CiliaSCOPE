"""Package finalized sample packages from a workspace into one transport zip.

Scans ``<workspace>/packages/`` for sample packages, validates each one
through the finalize gate, and zips the selected ones into a single file the
annotator can carry to any downstream consumer (training, archive, sharing).

By default, only samples whose ``exported_history`` in the workspace
finalization ledger is empty are included. ``include_all`` packages every
finalized sample regardless of prior export history. Cohorts are selected
with metadata filters on ``sample.yaml`` fields, not by directory names.

The annotator identity is required and passed in by the caller, so the
output filename and ledger provenance are traceable. Output filename
format::

    <annotator>_annotated-data_<yyyymmddTHHMMSSZ>.zip

Characters illegal on at least one major platform (``/ \\ : * ? " < > |``)
are stripped from the annotator component before the filename is assembled;
the UTC token contains only digits and the letter ``T`` / ``Z`` and needs
no sanitization.

On success an ``export`` event is written to the workspace finalization
ledger for each packaged sample via
:func:`~ciliascope.io.workspace.ledger.append_ledger_event`. Package-shaped
directories that fail validation are reported with their rejection class
rather than silently dropped.

This differs from ``annotated_data.create_annotated_data_zip``, which zips an
already assembled ``annotated-data/`` folder with its dataset manifest and
touches no ledger; this export reads the annotator's workspace directly,
keeps the ``<slide_id>/<sample_id>/`` layout, and records export history.
"""

from __future__ import annotations

import re
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity, named_source_lab
from ciliascope.finalization.finalized_packages import (
    validate_finalized_sample_package,
)
from ciliascope.io.package.package_faults import fault_clause, manifest_fault
from ciliascope.io.atomic import atomic_path
from ciliascope.io.package.finalization_records import (
    FinalizedPackagePixelSizeOutOfRange,
    FinalizedPackageValidationError,
    manifest_carries_finalization_record,
)
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace
from ciliascope.io.package.inventory import (
    InventoryIssueKind,
    PackageMetadataState,
    read_workspace_inventory,
)
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names

if TYPE_CHECKING:
    from ciliascope.io.workspace.ledger import LedgerEntry


# How many packages a sentence about the packages an export left out names
# before it counts the rest. The command line prints the sentence once and the
# terminal scrolls, so it names as many as a tooltip does; every package, with
# its path and reason, is in the command's machine-readable output.
PACKAGES_NAMED = TOOLTIP_NAMES_SHOWN


class PackageRejectionClass(StrEnum):
    """Why a package candidate was left out of an export.

    ``NOT_FINALIZED`` is a readable package whose manifest holds no
    finalization record: work in progress, with nothing to repair. The
    others name the validation tier that turned a package away.
    """

    METADATA = "metadata"
    PAYLOAD = "payload"
    HASH = "hash"
    CENTERLINE = "centerline"
    NOT_FINALIZED = "not_finalized"


NOT_FINALIZED = "not finalized"
"""The reason recorded for a package that was left out because it has never been finalized."""


@dataclass(frozen=True)
class SkippedPackage:
    """A package-shaped directory left out of an export.

    ``reason`` and ``stable_key`` are for the machine-readable output: the
    reason starts with the kind of the rejection, and the key is the
    inventory's. ``explanation`` is the same reason as a person reads it,
    without the kind, and :attr:`named` names the package by its folder and
    its place in the workspace. ``known_finalized`` is whether the package's
    manifest was read and holds a finalization record; of a package whose
    manifest cannot be read it is not known whether it was ever finalized,
    and nothing shown to a person calls such a package finalized.
    """

    rel_path: str
    package_path: Path
    reason: str
    stable_key: str
    rejection_class: PackageRejectionClass
    explanation: str = ""
    known_finalized: bool = False

    @property
    def named(self) -> str:
        """The package as a person knows it: its folder and its place."""

        return package_named(f"{PACKAGES_PLACE}/{self.rel_path}")

    @property
    def never_finalized(self) -> bool:
        """Whether the package was left out only because it has never been finalized."""

        return self.rejection_class is PackageRejectionClass.NOT_FINALIZED


PACKAGES_PLACE = "packages"
"""The folder of a workspace that holds its saved packages, as places are written for a person."""


def package_named(place: str) -> str:
    """Name a package for a person: its folder name, then its place.

    ``place`` is the package folder relative to the workspace, in POSIX form.
    The name is read from the folder alone, so a package whose manifest
    cannot be read is named the same way as one that can. The place shows
    the slide a package is filed under.
    """

    return f"{place.rsplit('/', 1)[-1]} ({place})"


@dataclass(frozen=True)
class _PackageDiscovery:
    sample_packages: tuple[tuple[str | None, Path], ...]
    skipped_packages: tuple[SkippedPackage, ...]


@dataclass(frozen=True)
class ExportResult:
    """What the export action produced."""

    zip_path: Path
    sample_count: int
    sample_ids: tuple[str, ...]
    size_bytes: int
    skipped_packages: tuple[SkippedPackage, ...] = ()
    # Failures that did not stop the export but the caller should see:
    # today, the optional activity log not recording it.
    warnings: tuple[str, ...] = ()


class ExportError(Exception):
    """Base class for export failures the caller can render."""


class NoSamplesToExport(ExportError):
    """Raised when no eligible finalized samples are available to export.

    Carries the package-shaped directories that were found and rejected,
    so the caller can say why there was nothing to export rather than
    only that there was not.
    """

    def __init__(
        self,
        message: str = "No finalized samples to export.",
        *,
        skipped_packages: tuple[SkippedPackage, ...] = (),
    ) -> None:
        super().__init__(message)
        self.skipped_packages = skipped_packages


class MissingAnnotatorIdentity(ExportError):
    """Raised when annotator identity is unset, empty, or unacceptable."""


class MissingSourceLab(ExportError):
    """Raised when the lab sending the export is unset, empty, or a placeholder."""


class LedgerCorruptError(ExportError):
    """Raised when the workspace export ledger is unreadable."""

    def __init__(self, ledger_path: Path) -> None:
        super().__init__(f"Export ledger at {ledger_path} is unreadable.")
        self.ledger_path = ledger_path


class PartialLedgerWriteError(ExportError):
    """Raised when the zip is on disk but per-sample ledger updates failed.

    The export action produced a real zip file containing every requested
    sample, but one or more ``append_ledger_event`` calls failed afterward,
    so the workspace ledger does not record the export for those samples.
    The next ``--new-only`` invocation will re-package them and include
    them in the next export; the caller must surface this so the
    annotator can decide whether to repair the ledger by hand or accept
    a duplicate downstream delivery for the affected samples.

    Carries the completed :class:`ExportResult` (with the zip path, total
    sample count, and size that the export actually produced) plus the
    sorted tuple of sample IDs whose ledger write did not land.
    """

    def __init__(
        self,
        *,
        result: ExportResult,
        unrecorded_sample_ids: tuple[str, ...],
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            f"Export wrote {result.zip_path} but the export history could "
            f"not be updated for {len(unrecorded_sample_ids)} of "
            f"{result.sample_count} samples: "
            f"{some_names(unrecorded_sample_ids, shown=PACKAGES_NAMED)}."
        )
        self.result = result
        self.unrecorded_sample_ids = unrecorded_sample_ids
        self.__cause__ = cause


# Characters illegal on Windows (and / on POSIX) that should not appear in
# the output filename components derived from user-supplied strings. Also
# strips ASCII control characters (NUL through US, plus DEL) because some
# platforms reject them mid-filename and others (e.g. zipfile member names)
# round-trip them silently into a corrupted archive.
_ILLEGAL_FILENAME_CHARS = re.compile(r'[/\\:*?"<>|\x00-\x1f\x7f]')


def _sanitize_filename_component(text: str) -> str:
    """Strip characters that are illegal in filenames on major platforms.

    Also trims leading and trailing whitespace and dots. Windows treats
    a trailing dot as a directory boundary and a leading dot makes the
    file hidden on POSIX, neither of which matches the annotator's intent.
    """
    return _ILLEGAL_FILENAME_CHARS.sub("", text).strip(" .\t\n\r")


_FILTER_FIELDS = (
    "acquisition_date",
    "microscope",
    "protocol",
    "cell_line",
)


def _record_skipped_package(
    skipped: list[SkippedPackage],
    *,
    rel: str,
    package_path: Path,
    reason: str,
    stable_key: str,
    rejection_class: PackageRejectionClass,
    emit_warning: bool,
    explanation: str | None = None,
    known_finalized: bool = False,
) -> None:
    record = SkippedPackage(
        rel_path=rel,
        package_path=package_path,
        reason=reason,
        stable_key=stable_key,
        rejection_class=rejection_class,
        explanation=reason if explanation is None else explanation,
        known_finalized=known_finalized,
    )
    skipped.append(record)
    if emit_warning and record.never_finalized:
        # Unfinished work in a workspace is ordinary, so it is noted and not
        # reported as a fault.
        print(f"left out, not finalized: {record.named}", file=sys.stderr, flush=True)
    elif emit_warning:
        print(
            f"warning: skipping {record.named}: {record.explanation}",
            file=sys.stderr,
            flush=True,
        )


def _validation_explanation(exc: BaseException) -> str:
    """Why a package failed a finalization check, as a clause for the person.

    The check's own words name manifest fields and checksums, so they stay
    in the skipped package's ``reason``; the person is told which kind of
    check the package failed. A recorded pixel size outside the accepted
    range is a refusal written for the person and is said as it stands.
    """

    clause = fault_clause(exc)
    if clause is not None:
        return clause
    if isinstance(exc, FinalizedPackagePixelSizeOutOfRange):
        return str(exc).strip().rstrip(".")
    rejection = _validation_rejection_class(exc)
    if rejection is PackageRejectionClass.CENTERLINE:
        return "a cilium in it is not in a shape that one centerline can be traced through"
    if rejection is PackageRejectionClass.HASH:
        return (
            "its finalization record no longer matches its contents (a file of it was "
            "changed after it was finalized)"
        )
    if isinstance(exc, FinalizedPackageValidationError):
        return "its finalization record is incomplete or does not match its contents"
    return "a value in its record file sample.yaml is missing or not valid"


def _validation_rejection_class(exc: BaseException) -> PackageRejectionClass:
    detail = str(exc).lower()
    if "centerline" in detail:
        return PackageRejectionClass.CENTERLINE
    if "sha256" in detail or "hash" in detail or "checksum" in detail:
        return PackageRejectionClass.HASH
    return PackageRejectionClass.PAYLOAD


def _discover_sample_packages(
    workspace_root: Path,
    packages_dir: Path,
    *,
    filters: Mapping[str, str] | None = None,
    emit_warnings: bool = True,
) -> _PackageDiscovery:
    """Return valid finalized packages plus package-shaped rejects."""
    active_filters = dict(filters or {})
    sample_packages: list[tuple[str | None, Path]] = []
    skipped_packages: list[SkippedPackage] = []
    inventory = read_workspace_inventory(workspace_root, packages_dir=packages_dir)
    for record in inventory.records:
        candidate = record.path
        manifest_path = candidate / "sample.yaml"
        rel = candidate.relative_to(packages_dir).as_posix()
        if record.state is PackageMetadataState.METADATA_REJECTED:
            record_issues = [
                issue for issue in inventory.issues if issue.path == candidate
            ]
            # A manifest that cannot be read is said in words about the
            # package; the inventory's reason for it is the parser's report.
            damaged_manifest = manifest_fault(candidate)
            said = [
                damaged_manifest
                if damaged_manifest is not None
                and issue.kind is InventoryIssueKind.MALFORMED_MANIFEST
                else issue.reason
                for issue in record_issues
            ]
            reason = "; ".join(
                f"{issue.kind.value}: {sentence}"
                for issue, sentence in zip(record_issues, said, strict=True)
            ) or "package metadata was rejected"
            _record_skipped_package(
                skipped_packages,
                rel=rel,
                package_path=candidate,
                reason=reason,
                stable_key=record.stable_key,
                rejection_class=PackageRejectionClass.METADATA,
                emit_warning=emit_warnings,
                explanation="; ".join(said) or "its metadata was rejected",
                known_finalized=record.carries_finalization_record,
            )
            continue
        try:
            payload = read_package_manifest(manifest_path)
        except (OSError, yaml.YAMLError, ValueError) as exc:
            # The inventory read this manifest successfully. A failure here
            # means it changed or became inaccessible between metadata
            # inventory and export selection, so fail this package closed.
            fault = manifest_fault(candidate)
            _record_skipped_package(
                skipped_packages,
                rel=rel,
                package_path=candidate,
                reason=fault or f"sample.yaml could not be read: {exc}",
                stable_key=record.stable_key,
                rejection_class=PackageRejectionClass.METADATA,
                emit_warning=emit_warnings,
                explanation=fault
                or "its record file sample.yaml changed or could not be read while the "
                "export ran",
            )
            continue
        if not _payload_matches_filters(payload, active_filters):
            continue
        raw_slide_id = payload.get("slide_id")
        # The slide id is optional: a finalized package may legitimately
        # carry none, in which case it lives in a source-fingerprint
        # bucket. Normalize an absent or blank value to None so the
        # archive path (derived from the on-disk location) and the
        # ledger key stay consistent.
        slide_id = (
            raw_slide_id
            if isinstance(raw_slide_id, str) and raw_slide_id.strip()
            else None
        )
        if not manifest_carries_finalization_record(payload):
            # A package whose manifest holds no finalization record has
            # never been finalized. It is unfinished work, left out without
            # its arrays being read, and is not put to the validator, whose
            # refusal would describe it as a damaged finalized package.
            _record_skipped_package(
                skipped_packages,
                rel=rel,
                package_path=candidate,
                reason=NOT_FINALIZED,
                stable_key=record.stable_key,
                rejection_class=PackageRejectionClass.NOT_FINALIZED,
                emit_warning=emit_warnings,
                explanation="it has not been finalized",
            )
            continue
        try:
            validate_finalized_sample_package(candidate)
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            # FinalizedPackageValidationError is a ValueError subclass.
            # Plain TypeError/ValueError can also come from lower-level
            # contract field validators such as require_text() and
            # require_sha256(); those are per-package data failures and
            # must not abort export of unrelated valid packages.
            _record_skipped_package(
                skipped_packages,
                rel=rel,
                package_path=candidate,
                reason=f"finalized package validation failed: {fault_clause(exc) or exc}",
                stable_key=record.stable_key,
                rejection_class=_validation_rejection_class(exc),
                emit_warning=emit_warnings,
                explanation=_validation_explanation(exc),
                known_finalized=True,
            )
            continue
        sample_packages.append((slide_id, candidate))
    return _PackageDiscovery(
        sample_packages=tuple(sample_packages),
        skipped_packages=tuple(skipped_packages),
    )


def _payload_matches_filters(
    payload: Mapping[str, object],
    filters: Mapping[str, str],
) -> bool:
    if not filters:
        return True
    for field, expected in filters.items():
        value = payload.get(field)
        if value is None or str(value) != expected:
            return False
    return True


def _parse_ledger_timestamp(value: str) -> datetime:
    """Parse a ledger UTC ISO-8601 timestamp, tolerating a trailing ``Z``."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _finalized_since_last_export(entry: LedgerEntry) -> bool:
    """Return ``True`` if ``entry.finalized_at`` post-dates the latest timestamp in
    ``entry.exported_history`` (``False`` when ``None``).
    """
    if entry.finalized_at is None:
        return False
    finalized = _parse_ledger_timestamp(entry.finalized_at)
    last_export = max(
        _parse_ledger_timestamp(e.exported_at_utc) for e in entry.exported_history
    )
    return finalized > last_export


def _new_sample_selection(
    workspace_root: Path,
    packages_dir: Path,
    filters: Mapping[str, str],
    *,
    emit_warnings: bool = True,
) -> _PackageDiscovery:
    """Select validated ``(slide_id, sample_dir)`` packages matching ``filters`` that
    are unexported or re-finalized since last export.

    Matches ledger entries by ``(source_fingerprint, sample_id)`` first, falling back
    to ``(slide_id, sample_id)``.
    """
    from ciliascope.io.workspace.ledger import read_workspace_ledger

    entries = read_workspace_ledger(workspace_root)
    fingerprint_by_key = {
        (e.source_fingerprint, e.sample_id): e
        for e in entries
        if e.source_fingerprint is not None
    }
    slide_by_key = {(e.slide_id, e.sample_id): e for e in entries}

    discovery = _discover_sample_packages(
        workspace_root,
        packages_dir,
        filters=filters,
        emit_warnings=emit_warnings,
    )
    return _PackageDiscovery(
        sample_packages=_new_packages_from_ledger(
            discovery.sample_packages,
            fingerprint_by_key=fingerprint_by_key,
            slide_by_key=slide_by_key,
        ),
        skipped_packages=discovery.skipped_packages,
    )


def _new_packages_from_ledger(
    sample_packages: tuple[tuple[str | None, Path], ...],
    *,
    fingerprint_by_key: Mapping[tuple[str | None, str], LedgerEntry],
    slide_by_key: Mapping[tuple[str | None, str], LedgerEntry],
) -> tuple[tuple[str | None, Path], ...]:
    from ciliascope.io.package.finalization_records import read_source_fingerprint_lenient

    sample_dirs: list[tuple[str | None, Path]] = []
    for slide_id, candidate in sample_packages:
        # Resolve the lifecycle record by the package's own fingerprint so two
        # slide-less packages sharing a sample id are tracked independently;
        # fall back to (slide_id, sample_id) for ledgers predating fingerprint
        # tracking.
        try:
            package_fingerprint = read_source_fingerprint_lenient(candidate)
        except (OSError, ValueError):
            package_fingerprint = None
        entry = None
        if package_fingerprint is not None:
            entry = fingerprint_by_key.get((package_fingerprint, candidate.name))
        if entry is None:
            entry = slide_by_key.get((slide_id, candidate.name))
        if (
            entry is None
            or not entry.exported_history
            or _finalized_since_last_export(entry)
        ):
            sample_dirs.append((slide_id, candidate))
    return tuple(sample_dirs)


def _all_sample_selection(
    workspace_root: Path,
    packages_dir: Path,
    filters: Mapping[str, str],
    *,
    emit_warnings: bool = True,
) -> _PackageDiscovery:
    """Return all ``(slide_id, sample_dir)`` packages matching metadata filters."""
    discovery = _discover_sample_packages(
        workspace_root,
        packages_dir,
        filters=filters,
        emit_warnings=emit_warnings,
    )
    return _PackageDiscovery(
        sample_packages=discovery.sample_packages,
        skipped_packages=discovery.skipped_packages,
    )


def _build_zip(
    sample_dirs: list[Path],
    packages_dir: Path,
    output_path: Path,
    *,
    source_lab: str,
) -> None:
    """Write a ZIP preserving each package's ``packages_dir``-relative
    ``<slide_id>/<sample_id>/`` layout.

    Sets missing ``source_lab`` via ``setdefault`` only in the archived
    ``sample.yaml`` copy, leaving workspace packages untouched.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for sample_dir in sample_dirs:
            prefix = sample_dir.relative_to(packages_dir).as_posix()
            manifest_path = sample_dir / "sample.yaml"
            for file_path in sorted(sample_dir.rglob("*")):
                if file_path.is_file():
                    arcname = (
                        prefix + "/" + file_path.relative_to(sample_dir).as_posix()
                    )
                    if file_path == manifest_path:
                        zf.writestr(arcname, _manifest_naming_lab(file_path, source_lab))
                    else:
                        zf.write(file_path, arcname)


def _manifest_naming_lab(manifest_path: Path, source_lab: str) -> str:
    """The text of a package manifest that names its sending lab."""

    manifest = read_package_manifest(manifest_path)
    manifest.setdefault("source_lab", source_lab)
    return yaml.safe_dump(manifest, default_flow_style=False, sort_keys=False)


def _ledger_path(workspace_root: Path) -> Path:
    from ciliascope.io.workspace.ledger import LEDGER_FILENAME

    return Path(workspace_root) / LEDGER_FILENAME


def _noncolliding_zip_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"could not find an unused export filename near {path}")


def left_out_because_not_finalized(skipped_packages: Sequence[SkippedPackage]) -> str:
    """Format the sentence naming up to ``PACKAGES_NAMED`` packages skipped solely
    because they were never finalized, or ``""`` if none.
    """
    unfinished = [skipped for skipped in skipped_packages if skipped.never_finalized]
    if not unfinished:
        return ""
    one = len(unfinished) == 1
    named = some_names((skipped.named for skipped in unfinished), shown=PACKAGES_NAMED, separator="; ")
    return (
        f"{len(unfinished)} package{'' if one else 's'} in the workspace's packages folder "
        f"{'was' if one else 'were'} left out because {'it has' if one else 'they have'} "
        f"not been finalized: {named}."
    )


def packages_in_need_of_repair(
    skipped_packages: Sequence[SkippedPackage],
) -> list[SkippedPackage]:
    """The left-out packages that cannot be exported until something about them is repaired.

    Not among them: a package that was never finalized, which is unfinished
    and not damaged.
    """
    return [skipped for skipped in skipped_packages if not skipped.never_finalized]


def repair_noun(in_need_of_repair: Sequence[SkippedPackage]) -> str:
    """What to call the packages in need of repair: "finalized package(s)" or "package(s)".

    "Finalized" is said only when the manifest of every one of them was
    read and holds a finalization record. A package whose manifest cannot
    be read may never have been finalized, and one that is misfiled may
    hold no record.
    """
    noun = "package" if len(in_need_of_repair) == 1 else "packages"
    if all(skipped.known_finalized for skipped in in_need_of_repair):
        return f"finalized {noun}"
    return noun


def left_out_because_unreadable(skipped_packages: Sequence[SkippedPackage]) -> str:
    """Format the sentence naming up to ``PACKAGES_NAMED`` skipped packages needing
    repair with explanations, or ``""`` if none.

    Calls them ``finalized`` only when every listed package satisfies
    ``repair_noun``.
    """
    unreadable = packages_in_need_of_repair(skipped_packages)
    if not unreadable:
        return ""
    one = len(unreadable) == 1
    details = some_names(
        (f"{skipped.named}: {skipped.explanation or skipped.reason}" for skipped in unreadable),
        shown=PACKAGES_NAMED,
        separator="; ",
    )
    return (
        f"{len(unreadable)} {repair_noun(unreadable)} in the workspace's packages "
        f"folder {'was' if one else 'were'} left out because "
        f"{'it needs' if one else 'they need'} repair: {details}."
    )


_FINALIZE_FIRST = (
    "Only finalized packages are exported, and a package becomes finalized "
    "when it is saved for training in the napari Masks tab (Save for "
    "training), or when `ciliascope sample import-annotations --corpus-root "
    "<workspace>/packages --sample-folder <annotation folder>` imports a "
    "delivered annotation folder as a finalized package. A package scaffolded "
    "from images and masks has not been saved for training and is not finalized."
)


def left_out_sentences(skipped_packages: Sequence[SkippedPackage]) -> str:
    """Every sentence about the packages an export left out, one for each kind; empty when none was."""
    return " ".join(
        sentence
        for sentence in (
            left_out_because_not_finalized(skipped_packages),
            left_out_because_unreadable(skipped_packages),
        )
        if sentence
    )


def finalizing_would_give_something_to_export(
    skipped_packages: Sequence[SkippedPackage],
) -> bool:
    """Whether an export that packaged nothing should say how a package becomes finalized.

    It should when no package was turned away, and when one of those turned
    away was never finalized: finalizing is then what the person can do.
    It should not when every package turned away needs repair, because
    finalizing changes nothing about those.
    """
    return not skipped_packages or any(skipped.never_finalized for skipped in skipped_packages)


def export_annotated_data(
    workspace_root: Path,
    annotator_identity: str,
    *,
    source_lab: str | None,
    packages_dir: Path | None = None,
    include_all: bool = False,
    filters: Mapping[str, str] | None = None,
    output_path: Path | None = None,
    record_export_event: Callable[..., None] | None = None,
    emit_warnings: bool = True,
) -> ExportResult:
    """Archive eligible finalized packages and record each export. Skip unchanged
    exports unless include_all is set. Fill missing source_lab in the archive only.
    PartialLedgerWriteError means the ZIP succeeded but the export record is
    incomplete.
    """
    workspace_root = Path(workspace_root)
    refuse_writing_into_ciliaml_workspace(workspace_root)
    annotator_identity = annotator_identity.strip()
    if not annotator_identity or is_unacceptable_annotator_identity(
        annotator_identity
    ):
        raise MissingAnnotatorIdentity("Annotator identity is required for export.")
    lab = named_source_lab(source_lab)
    if lab is None:
        raise MissingSourceLab(
            "The lab sending the export is required: each package names the lab it came "
            "from, so a model can be scored on a lab whose images it never trained on."
        )

    packages_dir = (
        Path(packages_dir) if packages_dir is not None else workspace_root / "packages"
    )
    if not packages_dir.is_dir():
        raise NoSamplesToExport(
            f"No packages directory found at {packages_dir}. Export zips "
            "finalized sample packages stored as "
            "<packages folder>/<slide_id>/<sample_id>/, where the packages "
            "folder is <workspace>/packages unless another was chosen; check "
            "that the path names the folder the packages were finalized into. "
            + _FINALIZE_FIRST
        )

    active_filters = dict(filters or {})

    try:
        from ciliascope.io.workspace.ledger import read_workspace_ledger

        read_workspace_ledger(workspace_root)
    except (OSError, ValueError) as exc:
        raise LedgerCorruptError(_ledger_path(workspace_root)) from exc

    if include_all:
        selection = _all_sample_selection(
            workspace_root, packages_dir, active_filters, emit_warnings=emit_warnings
        )
    else:
        selection = _new_sample_selection(
            workspace_root,
            packages_dir,
            active_filters,
            emit_warnings=emit_warnings,
        )
    sample_packages = list(selection.sample_packages)
    # Deterministic order keyed by (slide_id, sample_id). A slide-less
    # package sorts as an empty slide so None and str keys stay orderable.
    sample_packages = sorted(
        sample_packages, key=lambda pkg: (pkg[0] or "", pkg[1].name)
    )
    sample_ids = [sample_dir.name for _slide_id, sample_dir in sample_packages]

    if not sample_packages:
        flag_hint = "--new-only (default)" if not include_all else "--include-all"
        already_exported = (
            " Samples already exported are left out unless --include-all is given."
            if not include_all
            else ""
        )
        left_out = left_out_sentences(selection.skipped_packages)
        how_to_finalize = (
            " " + _FINALIZE_FIRST
            if finalizing_would_give_something_to_export(selection.skipped_packages)
            else ""
        )
        raise NoSamplesToExport(
            f"No finalized samples to export from {packages_dir} with "
            f"{flag_hint}.{' ' + left_out if left_out else ''}{already_exported}"
            f"{how_to_finalize}",
            skipped_packages=selection.skipped_packages,
        )

    now = datetime.now(UTC)
    utc_token = now.strftime("%Y%m%dT%H%M%SZ")
    safe_annotator = _sanitize_filename_component(annotator_identity)
    if not safe_annotator or is_unacceptable_annotator_identity(safe_annotator):
        # The original identity passed is_unacceptable_annotator_identity but
        # the filename sanitizer stripped enough characters to leave an empty
        # or unusable token (e.g. an identity of "///" survives the length-2
        # floor but reduces to "" after the illegal-character pass). Refuse
        # rather than write <empty>_annotated-data_<utc>.zip with no
        # recoverable provenance in the filename.
        raise MissingAnnotatorIdentity(
            "Annotator identity is required for export, but the supplied "
            f"identity {annotator_identity!r} contains only characters that "
            "are illegal in filenames. Set a name with at least two "
            "alphanumeric characters in Settings."
        )
    zip_name = f"{safe_annotator}_annotated-data_{utc_token}.zip"
    if output_path is not None:
        final_path = Path(output_path)
    else:
        final_path = _noncolliding_zip_path(workspace_root / "exports" / zip_name)
    with atomic_path(final_path) as tmp_path:
        _build_zip(
            [sample_dir for _slide_id, sample_dir in sample_packages],
            packages_dir,
            tmp_path,
            source_lab=lab,
        )

    size_bytes = final_path.stat().st_size

    from ciliascope.io.package.finalization_records import read_source_fingerprint_lenient
    from ciliascope.io.workspace.ledger import (
        append_ledger_event,
        read_workspace_ledger,
        utc_now_iso,
    )

    entries = read_workspace_ledger(workspace_root)
    fingerprint_by_key = {
        (e.source_fingerprint, e.sample_id): e
        for e in entries
        if e.source_fingerprint is not None
    }
    slide_by_key = {(e.slide_id, e.sample_id): e for e in entries}
    unrecorded_ids: list[str] = []
    warnings: list[str] = []
    first_ledger_error: BaseException | None = None
    slide_ids: list[str | None] = []
    for slide_id, sample_dir in sample_packages:
        sample_id = sample_dir.name
        try:
            package_fingerprint = read_source_fingerprint_lenient(sample_dir)
        except (OSError, ValueError):
            package_fingerprint = None
        # Resolve the record by the package's fingerprint first so two
        # slide-less packages sharing a sample id do not share a record.
        entry = None
        if package_fingerprint is not None:
            entry = fingerprint_by_key.get((package_fingerprint, sample_id))
        if entry is None:
            entry = slide_by_key.get((slide_id, sample_id))
        entry_batch_id = entry.batch_id if entry is not None else None
        slide_ids.append(slide_id)

        try:
            append_ledger_event(
                workspace_root,
                sample_id=sample_id,
                batch_id=entry_batch_id,
                slide_id=slide_id,
                source_fingerprint=package_fingerprint,
                event="export",
                exported_at_utc=utc_now_iso(),
                output_filename=final_path.name,
                included_all=include_all,
            )
        except (OSError, ValueError) as exc:
            # The zip is already on disk; the user has what they came for.
            # Continue the loop so that one transient failure (e.g. a single
            # locked manifest) does not mask additional failures further
            # down; the caller will be told about every sample whose ledger
            # entry never landed.
            unrecorded_ids.append(sample_id)
            if first_ledger_error is None:
                first_ledger_error = exc
            if emit_warnings:
                print(
                    f"warning: export ledger update failed for sample "
                    f"{sample_id!r}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    if record_export_event is not None:
        try:
            record_export_event(
                workspace_root,
                sample_ids=list(sample_ids),
                slide_ids=slide_ids if any(s is not None for s in slide_ids) else None,
                output_path=final_path,
                n_samples=len(sample_ids),
                size_bytes=size_bytes,
                included_all=include_all,
                filters=active_filters,
            )
        except Exception as exc:
            # audit-events.yaml is the dock's optional activity log, not the
            # authoritative export record. That role is held by the workspace
            # finalization ledger updated above. A failure to append to the
            # activity log does not affect the export itself: the zip is on
            # disk and the per-sample exported_history is recorded. The
            # failure travels on the result as a warning, and to stderr for
            # a caller with an attached console, so the export itself
            # returns unchanged.
            warnings.append(f"audit-events.yaml update failed: {exc}")
            if emit_warnings:
                print(f"warning: {warnings[-1]}", file=sys.stderr, flush=True)

    result = ExportResult(
        zip_path=final_path,
        sample_count=len(sample_ids),
        sample_ids=tuple(sample_ids),
        size_bytes=size_bytes,
        skipped_packages=selection.skipped_packages,
        warnings=tuple(warnings),
    )

    if unrecorded_ids:
        raise PartialLedgerWriteError(
            result=result,
            unrecorded_sample_ids=tuple(unrecorded_ids),
            cause=first_ledger_error,
        )

    return result


__all__ = [
    "ExportError",
    "ExportResult",
    "LedgerCorruptError",
    "MissingAnnotatorIdentity",
    "MissingSourceLab",
    "NoSamplesToExport",
    "PackageRejectionClass",
    "PartialLedgerWriteError",
    "SkippedPackage",
    "export_annotated_data",
    "finalizing_would_give_something_to_export",
    "left_out_because_not_finalized",
    "left_out_because_unreadable",
    "left_out_sentences",
    "package_named",
    "packages_in_need_of_repair",
    "repair_noun",
]
