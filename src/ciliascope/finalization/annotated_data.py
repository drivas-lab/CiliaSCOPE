"""Annotated-data folder assembly and transport ZIP helpers.

These helpers gate on the full finalize check (record conditions plus the
centerline-sanity probe) and the builder assembles a dataset manifest, so
the surface sits in the finalization tier above io, measurement, and data
rather than in pure io.

``create_annotated_data_zip`` differs from
``annotated_export.export_annotated_data``: it zips an already assembled,
self-describing ``annotated-data/`` folder (dataset manifest and folder
metadata included) as it stands, and records nothing in any workspace
ledger, whereas the annotator export selects finalized packages straight
out of a workspace and logs each one as exported.

Neither the builder nor the ZIP writer replaces anything CiliaSCOPE did not
make. A folder or ZIP already at the place they would write to is replaced
only when its record says CiliaSCOPE built it; anything else there may be an
export that was sent to someone and cannot be made again, so the write is
refused and what is there is left as it is.
"""

from __future__ import annotations

import os
import re
import shutil
import uuid
import zipfile
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ciliascope.io.atomic import atomic_path
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.provenance import is_placeholder_provenance_text
from ciliascope.datasets.dataset_manifest import assemble_dataset_manifest
from ciliascope.errors import InputRefusal
from ciliascope.finalization.finalized_packages import (
    FinalizedPackageVerdict,
    finalized_package_verdict,
)
from ciliascope.io.package.discovery import find_package_dirs
from ciliascope.io.workspace.working_annotations import WORKING_ANNOTATIONS_DIRNAME

ANNOTATED_DATA_DIRNAME = "annotated-data"
ANNOTATED_DATA_METADATA_FILENAME = f"{ANNOTATED_DATA_DIRNAME}.yaml"
ANNOTATED_DATA_SCHEMA = "ciliascope-annotated-data-folder-v1"
PACKAGES_DIRNAME = "packages"

PACKAGE_SCAN_IGNORED_DIRS = frozenset(
    {
        WORKING_ANNOTATIONS_DIRNAME,
        "drafts",
        "package-archive",
        "package-pending",
    }
)
"""Workspace subtrees a package scan never enters: the workspace creates them
to hold drafts, archived and pending packages, and working copies, none of
which is a finalized package."""

# The record's schema line as the builder wrote it, or as an editor saved it
# again: any line ends, a comment after the value, quotes around it.
_BUILT_BY_CILIASCOPE = re.compile(
    r"^[ \t]*schema[ \t]*:[ \t]*['\"]?" + re.escape(ANNOTATED_DATA_SCHEMA)
    + r"['\"]?[ \t]*(?:#.*?)?\r*$",
    re.MULTILINE,
)
_UNREADABLE_ARCHIVE = (OSError, zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError)


def _record_text(data: bytes) -> str:
    """The bytes of a record as text, in whichever encoding an editor saved them."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    if data[:3] == b"\xef\xbb\xbf":
        data = data[3:]
    return data.decode("utf-8", errors="replace")


def export_built_by_ciliascope(annotated_data_root: str | Path) -> bool:
    """Whether the annotated-data folder is one CiliaSCOPE built.

    Its record declares CiliaSCOPE's export schema. Only such a folder is
    replaced by a new build.
    """
    try:
        record = (Path(annotated_data_root) / ANNOTATED_DATA_METADATA_FILENAME).read_bytes()
    except OSError:
        return False
    return _BUILT_BY_CILIASCOPE.search(_record_text(record)) is not None


def archive_made_by_ciliascope(archive: str | Path) -> bool:
    """Whether the ZIP is one CiliaSCOPE made of an annotated-data folder it built.

    It holds exactly one export record, one folder deep as the ZIP writer
    puts it, and that record declares CiliaSCOPE's export schema. Only such a
    ZIP is replaced by a new one.
    """
    try:
        with zipfile.ZipFile(archive) as members:
            records = [
                (name, _record_text(members.read(name)))
                for name in members.namelist()
                if name == ANNOTATED_DATA_METADATA_FILENAME
                or name.endswith("/" + ANNOTATED_DATA_METADATA_FILENAME)
            ]
    except _UNREADABLE_ARCHIVE:
        return False
    return (
        len(records) == 1
        and records[0][0].count("/") == 1
        and _BUILT_BY_CILIASCOPE.search(records[0][1]) is not None
    )


@dataclass(frozen=True)
class InvalidPackage:
    """A package directory that failed the finalization gate, and why.

    ``reason`` opens with the name of the error the gate was given, for the
    log; :attr:`said` is the reason as a person reads it.
    """

    package_dir: Path
    reason: str

    @property
    def said(self) -> str:
        """The reason without the name of the error it opens with, or the folder it names.

        Each package is listed by its folder already; the package reader opens
        its refusal with the folder it read.
        """
        name, separator, rest = self.reason.partition(": ")
        text = rest if separator and name.isidentifier() else self.reason
        for folder in {str(self.package_dir), self.package_dir.as_posix()}:
            text = text.removeprefix(f"invalid sample package {folder}: ")
        return text


@dataclass(frozen=True)
class RepeatedImage:
    """A package whose image an earlier package of the same scan already holds."""

    package_dir: Path
    sample_id: str
    first_package_dir: Path
    first_sample_id: str

    def describe(self) -> str:
        return (
            f"{self.package_dir} (sample {self.sample_id}) holds the same image as "
            f"{self.first_package_dir} (sample {self.first_sample_id})"
        )


@dataclass(frozen=True)
class FinalizedPackageScan:
    """The finalization gate applied to a set of package directories.

    ``package_dirs`` and ``invalid_packages`` are sorted by directory name.
    Packages are told apart by the key of their image
    (:mod:`ciliascope.io.package.image_key`), not by sample id: two
    packages may share a sample id and hold different images. ``image_keys``
    is the set of image keys the valid packages hold; a package whose image
    an earlier one already holds is left out and named in
    ``repeated_images``. ``verdicts`` holds the gate's verdict on each of
    ``package_dirs``, with the package, payload fingerprint and image key its
    verified read produced, so a dataset manifest written for the scan need
    not read the packages again.
    """

    package_dirs: tuple[Path, ...]
    invalid_packages: tuple[InvalidPackage, ...]
    repeated_images: tuple[RepeatedImage, ...]
    image_keys: frozenset[str]
    verdicts: Mapping[Path, FinalizedPackageVerdict] = field(default_factory=dict)


def scan_finalized_packages(package_dirs: Iterable[Path]) -> FinalizedPackageScan:
    """Apply the full finalization gate to each package directory.

    Each package is read once, by the gate (see
    :func:`~ciliascope.finalization.finalized_packages.finalized_package_verdict`,
    which also answers again without reading a package whose files have not
    changed); its sample id comes from that read.
    """

    holders: dict[str, tuple[Path, str]] = {}
    repeated: list[RepeatedImage] = []
    valid_dirs: list[Path] = []
    invalid: list[InvalidPackage] = []
    verdicts: dict[Path, FinalizedPackageVerdict] = {}
    for package_dir in package_dirs:
        verdict = finalized_package_verdict(package_dir)
        if verdict.failure is not None:
            invalid.append(
                InvalidPackage(package_dir=package_dir, reason=_failure_reason(verdict.failure))
            )
            continue
        assert verdict.package is not None and verdict.image_key is not None
        sample_id = verdict.package.sample_id
        earlier = holders.get(verdict.image_key)
        if earlier is not None:
            repeated.append(
                RepeatedImage(
                    package_dir=package_dir,
                    sample_id=sample_id,
                    first_package_dir=earlier[0],
                    first_sample_id=earlier[1],
                )
            )
            continue
        holders[verdict.image_key] = (package_dir, sample_id)
        valid_dirs.append(package_dir)
        verdicts[package_dir] = verdict
    return FinalizedPackageScan(
        package_dirs=tuple(sorted(valid_dirs, key=lambda path: path.name)),
        invalid_packages=tuple(sorted(invalid, key=lambda item: item.package_dir.name)),
        repeated_images=tuple(repeated),
        image_keys=frozenset(holders),
        verdicts=verdicts,
    )


def _failure_reason(error: BaseException) -> str:
    message = str(error).strip()
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


@dataclass(frozen=True)
class AnnotatedDataBuildResult:
    root: Path
    dataset_manifest_path: Path
    package_count: int
    package_paths: tuple[Path, ...]


@dataclass(frozen=True)
class AnnotatedDataDiscovery:
    annotated_data_root: Path
    packages_root: Path
    package_dirs: tuple[Path, ...]
    invalid_packages: tuple[InvalidPackage, ...]
    repeated_images: tuple[RepeatedImage, ...]

    @property
    def invalid_package_dirs(self) -> tuple[Path, ...]:
        return tuple(item.package_dir for item in self.invalid_packages)


def build_annotated_data_folder(
    *,
    finalized_package_paths: Sequence[Path],
    output_root: Path,
    created_by: str | None,
    prepare_pending: Callable[[Path], None] | None = None,
    promote_alongside: Callable[[], Callable[[], None]] | None = None,
) -> AnnotatedDataBuildResult:
    """Copy finalized packages into ``packages/<image_key>/`` and atomically swap the
    staged ``annotated-data`` folder into place.

    Refuses with ``InputRefusal`` before writing on duplicate images or a
    non-CiliaSCOPE destination. Runs ``prepare_pending`` on the staged tree before
    promotion and rolls back via ``promote_alongside``'s callback if promotion fails,
    leaving abandoned temporary folders from killed processes untouched.
    """

    builder = _normalized_created_by(created_by)
    target_root = target_annotated_data_root(output_root)
    destination_issue = annotated_data_destination_issue(target_root)
    if destination_issue is not None:
        raise InputRefusal(destination_issue)
    source_packages = _validated_source_packages(finalized_package_paths)
    pending_root = target_root.parent / (
        f".{target_root.name}.pending-{os.getpid()}-{uuid.uuid4().hex}"
    )
    backup_root = target_root.parent / (
        f".{target_root.name}.backup-{os.getpid()}-{uuid.uuid4().hex}"
    )
    try:
        packages_root = pending_root / PACKAGES_DIRNAME
        packages_root.mkdir(parents=True)
        copied_paths: list[Path] = []
        package_records: list[dict[str, object]] = []
        for sample_id, image_key, source_path, finalization_block in source_packages:
            package_dir_name = image_key
            destination = packages_root / package_dir_name
            shutil.copytree(
                source_path,
                destination,
                ignore=_copy_ignore,
            )
            copied_paths.append(destination)
            package_records.append(
                {
                    "sample_id": sample_id,
                    "image_key": image_key,
                    "path": f"{PACKAGES_DIRNAME}/{package_dir_name}",
                    "finalization_fingerprint": finalization_block[
                        "finalization_fingerprint"
                    ],
                    "package_payload_fingerprint": finalization_block[
                        "package_payload_fingerprint"
                    ],
                }
            )

        manifest = assemble_dataset_manifest(
            dataset_root=pending_root,
            dataset_id=ANNOTATED_DATA_DIRNAME,
            sample_dirs=copied_paths,
        )
        metadata: dict[str, object] = {
            "schema": ANNOTATED_DATA_SCHEMA,
            "created_at": datetime.now(UTC).isoformat(),
            "package_count": len(copied_paths),
            "dataset_manifest_path": "dataset.yaml",
            "packages": package_records,
        }
        if builder is not None:
            metadata["created_by"] = builder
        tool_version = _ciliascope_version()
        if tool_version is not None:
            metadata["tool_version"] = tool_version
        write_yaml(pending_root / ANNOTATED_DATA_METADATA_FILENAME, metadata)
        if prepare_pending is not None:
            prepare_pending(pending_root)

        withdraw = promote_alongside() if promote_alongside is not None else None
        try:
            if target_root.exists():
                target_root.replace(backup_root)
            pending_root.replace(target_root)
        except BaseException:
            if withdraw is not None:
                withdraw()
            raise
    except Exception:
        if pending_root.exists():
            shutil.rmtree(pending_root, ignore_errors=True)
        if backup_root.exists() and not target_root.exists():
            backup_root.replace(target_root)
        elif backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)
        raise
    # The new folder and whatever came with it are in place, so the build has
    # succeeded; failing to remove the earlier folder does not undo that.
    if backup_root.exists():
        shutil.rmtree(backup_root, ignore_errors=True)
    final_package_paths = tuple(
        target_root / path.relative_to(pending_root) for path in copied_paths
    )
    return AnnotatedDataBuildResult(
        root=target_root,
        dataset_manifest_path=target_root / "dataset.yaml",
        package_count=len(manifest.entries),
        package_paths=final_package_paths,
    )


def discover_annotated_data_packages(root: str | Path) -> AnnotatedDataDiscovery:
    """Find finalized packages under an annotated-data root or packages folder."""

    requested_root = Path(root)
    packages_root, annotated_data_root = _resolve_packages_root(requested_root)
    package_dirs = tuple(
        path
        for path in find_package_dirs(
            packages_root,
            layout="direct_or_nested",
        )
        if not path_in_ignored_package_subtree(path.relative_to(packages_root))
    )
    scan = scan_finalized_packages(package_dirs)
    return AnnotatedDataDiscovery(
        annotated_data_root=annotated_data_root,
        packages_root=packages_root,
        package_dirs=scan.package_dirs,
        invalid_packages=scan.invalid_packages,
        repeated_images=scan.repeated_images,
    )


def annotated_data_destination_issue(
    target_root: str | Path, *, then: str = "build again"
) -> str | None:
    """Return a refusal naming the retry action for a file or nonempty foreign folder.
    Return None for an acceptable destination.
    """

    target_root = Path(target_root)
    if not target_root.exists() or export_built_by_ciliascope(target_root):
        return None
    if not target_root.is_dir():
        return (
            f"{target_root}, where the annotated-data folder goes, is a file; move that "
            f"file somewhere else, then {then}."
        )
    if not any(target_root.iterdir()):
        return None
    return (
        f"The folder {target_root} was not built by CiliaSCOPE (its record "
        "annotated-data.yaml does not say so), and CiliaSCOPE replaces only a folder it "
        f"built; move that folder somewhere else, then {then}."
    )


def annotated_data_zip_destination_issue(zip_path: str | Path) -> str | None:
    """Return a refusal message if ``zip_path`` exists and was not made by CiliaSCOPE
    from a built annotated-data folder, else ``None``.
    """

    zip_path = Path(zip_path)
    if not zip_path.exists() or archive_made_by_ciliascope(zip_path):
        return None
    return (
        f"{zip_path} was not made by CiliaSCOPE from an annotated-data folder it built, "
        "and CiliaSCOPE replaces only a ZIP it made; move that file somewhere else, then "
        "create the ZIP again."
    )


def create_annotated_data_zip(
    annotated_data_root: str | Path,
    *,
    output_zip_path: str | Path | None = None,
) -> Path:
    """Atomically write a transport ZIP rooted at ``annotated-data/``, skipping ignored
    workspace subtrees.

    Refuses with ``InputRefusal`` without writing if finalized packages are missing,
    invalid, or hold repeated images, if manifests are missing, or if
    ``output_zip_path`` is a non-CiliaSCOPE file.
    """

    root = Path(annotated_data_root)
    discovery = discover_annotated_data_packages(root)
    if not discovery.package_dirs:
        message = f"The annotated-data folder {root} has no valid finalized packages"
        if discovery.invalid_packages:
            # The reason a package is refused says what to do with it.
            first = discovery.invalid_packages[0]
            count = len(discovery.invalid_packages)
            which = "the one it holds" if count == 1 else f"the first of the {count} it holds"
            message += f"; {which}, {first.package_dir.name}, is not one because {first.said}"
        raise InputRefusal(f"{message}.")
    if discovery.repeated_images:
        repeated = "; ".join(item.describe() for item in discovery.repeated_images)
        raise InputRefusal(
            f"The annotated-data folder {root} holds an image more than once: {repeated}."
        )
    if discovery.invalid_packages:
        invalid = "; ".join(
            f"{item.package_dir} ({item.reason})" for item in discovery.invalid_packages
        )
        raise InputRefusal(
            f"The annotated-data folder {root} has invalid package directories: {invalid}."
        )
    if not (root / "dataset.yaml").exists():
        raise InputRefusal(f"The annotated-data folder {root} is missing dataset.yaml.")
    if not (root / ANNOTATED_DATA_METADATA_FILENAME).exists():
        raise InputRefusal(
            f"The annotated-data folder {root} is missing {ANNOTATED_DATA_METADATA_FILENAME}."
        )

    zip_path = Path(output_zip_path) if output_zip_path is not None else root.with_suffix(".zip")
    destination_issue = annotated_data_zip_destination_issue(zip_path)
    if destination_issue is not None:
        raise InputRefusal(destination_issue)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the destination and renamed into place, so an interrupted
    # write never leaves a truncated archive under the transport name.
    with atomic_path(zip_path) as partial_zip_path:
        with zipfile.ZipFile(partial_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file_path in sorted(
                path
                for path in root.rglob("*")
                if path.is_file() and not path_in_ignored_package_subtree(path.relative_to(root))
            ):
                archive.write(
                    file_path,
                    Path(root.name) / file_path.relative_to(root),
                )
    return zip_path


def target_annotated_data_root(output_root: Path | str) -> Path:
    """The annotated-data folder for ``output_root``: itself if already named so."""

    output_root = Path(output_root)
    if output_root.name == ANNOTATED_DATA_DIRNAME:
        return output_root
    return output_root / ANNOTATED_DATA_DIRNAME


def _validated_source_packages(
    package_paths: Sequence[Path],
) -> tuple[tuple[str, str, Path, dict[str, object]], ...]:
    """Each package's sample id, image key, directory and finalization block.

    Ordered by sample id and then image key. Two packages of one image
    refuse the build, whatever their sample ids.
    """

    if not package_paths:
        raise InputRefusal("at least one finalized package is required")
    records: list[tuple[str, str, Path, dict[str, object]]] = []
    seen: dict[str, tuple[str, Path]] = {}
    for raw_path in package_paths:
        package_dir = Path(raw_path)
        verdict = finalized_package_verdict(package_dir)
        finalization_block = verdict.require_finalized()
        assert verdict.package is not None and verdict.image_key is not None
        sample_id = verdict.package.sample_id
        earlier = seen.get(verdict.image_key)
        if earlier is not None:
            raise InputRefusal(
                f"{earlier[1]} (sample {earlier[0]}) and {package_dir} (sample {sample_id}) "
                "hold the same image, and an image enters the annotated data once"
            )
        seen[verdict.image_key] = (sample_id, package_dir)
        records.append((sample_id, verdict.image_key, package_dir, finalization_block))
    return tuple(sorted(records, key=lambda item: (item[0], item[1])))


def _copy_ignore(_directory: str, names: list[str]) -> set[str]:
    ignored = set(PACKAGE_SCAN_IGNORED_DIRS.intersection(names))
    ignored.update(name for name in names if name.endswith(".zip"))
    return ignored


def _resolve_packages_root(root: Path) -> tuple[Path, Path]:
    if root.name == PACKAGES_DIRNAME:
        return root, root.parent
    if (root / PACKAGES_DIRNAME).is_dir() and (root / "dataset.yaml").exists():
        return root / PACKAGES_DIRNAME, root
    nested = root / ANNOTATED_DATA_DIRNAME
    if (nested / PACKAGES_DIRNAME).is_dir():
        return nested / PACKAGES_DIRNAME, nested
    if (root / PACKAGES_DIRNAME).is_dir():
        return root / PACKAGES_DIRNAME, root
    return root, root


def path_in_ignored_package_subtree(path: Path) -> bool:
    """Return whether any part of a root-relative ``path`` is in
    ``PACKAGE_SCAN_IGNORED_DIRS`` or ends with ``.zip``.

    Callers must pass paths relative to the scan root so parent directory names above
    it are not matched.
    """

    for part in path.parts:
        if part in PACKAGE_SCAN_IGNORED_DIRS or part.endswith(".zip"):
            return True
    return False


def _normalized_created_by(created_by: str | None) -> str | None:
    if created_by is None:
        return None
    text = created_by.strip()
    if not text:
        return None
    if is_placeholder_provenance_text(text):
        raise ValueError(f"created_by must be real, got placeholder {text!r}")
    return text


def _ciliascope_version() -> str | None:
    try:
        return version("ciliascope")
    except PackageNotFoundError:
        return None
