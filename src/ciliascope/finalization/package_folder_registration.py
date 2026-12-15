"""Turn a folder of sample packages into one dataset manifest.

Both the training corpus surface and the cohort-analysis surface start from
the same place: a folder someone points at, holding sample packages and
nothing that describes them collectively. This module is the single producer
that turns such a folder into a dataset manifest. It carries no Qt, so a CLI
verb or a notebook reaches it on the same terms the plugin does.

Registration reads the packages and never modifies them. Everything that
changes what is in a corpus or what it says about itself is corpus curation
and lives elsewhere: annotator and condition stamping and re-review marking
in :mod:`ciliascope.datasets.package_batch_ops`, transport-ZIP intake in
:mod:`ciliascope.finalization.annotator_export_intake`, the annotated-data
builder in :mod:`ciliascope.finalization.annotated_data`, and prediction in
the inference layer.

Two discovery bars are supported, because the two callers legitimately need
different ones:

``require_finalized=True``
    Every package must clear the full finalization gate. This is the bar the
    training corpus surface applies to an annotated-data folder, and the bar
    the analysis surface applies before measuring. A directory that looks
    like a package but fails the gate is a refusal, not a silent omission:
    the caller declared the folder finalized, so an unreadable member of it
    is a problem the user has to see.

``require_finalized=False``
    Any directory carrying a ``sample.yaml`` counts, the looser bar for a
    corpus still being assembled, where stray sibling directories are
    ordinary and are reported without refusing. A ``sample.yaml`` that
    cannot be read raises rather than being skipped.

Both bars enumerate the same way: every ``sample.yaml`` under the folder, at
any depth, minus the workspace subtrees in
:data:`PACKAGE_SCAN_IGNORED_DIRS`. ``require_finalized`` decides what
happens to what the walk finds, not what the walk reaches. A package a user
filed beside or deeper inside a built annotated-data folder is still a
package, and passing it over in silence is the failure this walk exists to
prevent.

One shape refuses instead, and no evidence can settle it: a folder holding a
built annotated-data folder *and* sample packages outside it. The build is a
copy of packages like those, so registering everything would enter one
sample twice under one identity, while registering only the build would
describe a subset of the folder the user chose and report that subset's
count as the whole. Both readings are ordinary, so the caller is told which
two things were found and the user picks. Packages are told apart by the
key of their image (:mod:`ciliascope.io.package.image_key`), not by sample
id, so two packages that share a sample id but hold different images are both
registered. Two packages of the same image are refused: the finalized bar
names them from its scan, and under the loose bar, which reads no image while
scanning, the manifest refuses them when it is written.

A folder registered once keeps the manifest written for it, so returning to
it later is a different question: not *what is here* but *what changed*.
:func:`compare_folder_to_dataset_manifest` answers that without writing,
because a manifest already on disk may carry a ``dataset_id`` or a metadata
catalog the user set, and re-deriving it from the folder name would discard
them.

This sits in the finalization tier rather than beside the manifest writer in
``ciliascope.datasets`` because applying the finalization gate means
importing it, and ``ciliascope.finalization`` already imports
``ciliascope.datasets``; a finalization-aware producer under ``datasets``
would invert that edge.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ciliascope.contracts.sample_catalog import DatasetManifest
from ciliascope.datasets.dataset_manifest import (
    VerifiedPackageRead,
    assemble_dataset_manifest,
)
from ciliascope.errors import InputRefusal
from ciliascope.finalization.annotated_data import (
    ANNOTATED_DATA_DIRNAME,
    ANNOTATED_DATA_METADATA_FILENAME,
    PACKAGE_SCAN_IGNORED_DIRS,
    PACKAGES_DIRNAME,
    InvalidPackage,
    RepeatedImage,
    path_in_ignored_package_subtree,
    scan_finalized_packages,
)
from ciliascope.io.package.discovery import SAMPLE_MANIFEST_NAME, walk_package_dirs
from ciliascope.io.package.reader import load_sample_package


class DatasetManifestAssemblyError(RuntimeError):
    """The folder scanned cleanly but its manifest could not be written.

    Raised only for failures of the write itself: an unwritable
    destination, a tampered payload, a metadata catalog naming a sample
    that is not present. It is distinct from a scan failure because the
    two mean different things to a caller holding earlier state: a scan
    that raises has touched nothing, while an assembly that raises may
    have left a partly written dataset root behind.
    """

    def __init__(self, dataset_root: Path, cause: BaseException) -> None:
        self.dataset_root = dataset_root
        super().__init__(f"could not write a dataset manifest in {dataset_root}: {cause}")


@dataclass(frozen=True)
class PackageFolderRegistration:
    """What a folder scan found, and the manifest written for it.

    ``dataset_manifest_path`` is ``None`` exactly when no manifest was
    written, which is also exactly when the scan refused. A caller can
    branch on it without re-deriving the refusal rule.

    ``invalid_children`` carries different evidence per bar. Under
    ``require_finalized`` it names package directories that failed the
    finalization gate; otherwise it names top-level directories that hold no
    package at all. Both are things the user should be told about; only the
    first is a refusal. Under ``require_finalized``, ``invalid_packages``
    pairs each of those directories with the reason the gate gave.

    ``ambiguous_annotated_data_root`` is set on the one refusal no evidence
    can resolve: the chosen folder holds a built annotated-data folder *and*
    sample packages outside it. Registering the build would describe a subset
    of what the user pointed at; registering both would enter one sample
    twice under one identity. Naming the build is what lets the caller ask
    the user which of the two they meant.
    """

    registered_package_dirs: tuple[Path, ...]
    invalid_children: tuple[Path, ...]
    repeated_images: tuple[RepeatedImage, ...]
    dataset_manifest_path: Path | None
    annotated_data_root: Path | None
    ambiguous_annotated_data_root: Path | None = None
    invalid_packages: tuple[InvalidPackage, ...] = ()

    @property
    def registered(self) -> bool:
        return self.dataset_manifest_path is not None


def register_package_folder(
    folder: str | Path,
    *,
    dataset_root: str | Path,
    dataset_id: str,
    sample_metadata_path: str | Path | None = None,
    require_finalized: bool = True,
) -> PackageFolderRegistration:
    """Write dataset.yaml after checking manifest readability or, when required, full
    finalization. A refused scan writes nothing. DatasetManifestAssemblyError signals
    failure assembling the manifest.
    """

    root = Path(folder)
    if not root.is_dir():
        raise InputRefusal(
            f"{root} is not a folder. Choose the folder that holds the "
            "sample packages."
        )

    scan = (
        _scan_finalized_packages(root)
        if require_finalized
        else _scan_any_packages(root)
    )
    if scan.refused:
        return PackageFolderRegistration(
            registered_package_dirs=(),
            invalid_children=scan.invalid_children,
            repeated_images=scan.repeated_images,
            dataset_manifest_path=None,
            annotated_data_root=scan.annotated_data_root,
            ambiguous_annotated_data_root=scan.ambiguous_annotated_data_root,
            invalid_packages=scan.invalid_packages,
        )

    try:
        assemble_dataset_manifest(
            dataset_root=dataset_root,
            dataset_id=dataset_id,
            sample_dirs=list(scan.package_dirs),
            sample_metadata_path=sample_metadata_path,
            verified_reads=scan.verified_reads,
        )
    except Exception as error:
        raise DatasetManifestAssemblyError(Path(dataset_root), error) from error
    return PackageFolderRegistration(
        registered_package_dirs=scan.package_dirs,
        invalid_children=scan.invalid_children,
        repeated_images=(),
        dataset_manifest_path=Path(dataset_root) / "dataset.yaml",
        annotated_data_root=scan.annotated_data_root,
        invalid_packages=scan.invalid_packages,
    )


@dataclass(frozen=True)
class DatasetManifestDrift:
    """How a folder's packages differ from the manifest describing them.

    A folder registered once keeps its ``dataset.yaml``, so a package added
    afterwards is on disk but absent from the manifest, and a package moved
    away is named by the manifest but no longer there. Neither is visible
    from the manifest alone, which is why the comparison exists: a user
    returning to a folder they registered last week should be told what
    changed rather than shown a stale sample list as though it were current.

    Reporting is all this does. Rewriting the manifest would change a file
    the caller did not ask to have rewritten, and a manifest carries a
    ``dataset_id`` and a metadata catalog the user may have set by hand.
    """

    manifest_path: Path
    added_package_dirs: tuple[Path, ...]
    missing_package_dirs: tuple[Path, ...]
    unfinalized_package_dirs: tuple[Path, ...]

    @property
    def drifted(self) -> bool:
        return bool(
            self.added_package_dirs
            or self.missing_package_dirs
            or self.unfinalized_package_dirs
        )


def compare_folder_to_dataset_manifest(folder: str | Path) -> DatasetManifestDrift:
    """Compare finalized packages under ``folder`` against ``folder/dataset.yaml`` by
    ``image_key`` without modifying files.

    Reports added, unfinalized, and missing package directories (checking only
    manifest entries that resolve under ``folder``). Raises ``InputRefusal`` if
    ``folder`` is not a directory, lacks ``dataset.yaml``, or mixes a built
    ``annotated-data`` folder with outside packages.
    """

    root = Path(folder)
    if not root.is_dir():
        raise InputRefusal(
            f"{root} is not a folder. Choose the folder that holds the "
            "sample packages."
        )
    manifest_path = root / "dataset.yaml"
    if not manifest_path.is_file():
        raise InputRefusal(
            f"{root} holds no dataset.yaml, so there is nothing to compare "
            "its packages against."
        )

    scan = _scan_finalized_packages(root)
    if scan.ambiguous_annotated_data_root is not None:
        raise InputRefusal(
            f"{root} holds both sample packages and the built annotated-data "
            f"folder {scan.ambiguous_annotated_data_root}, so what it describes "
            "cannot be determined and neither can what has changed in it."
        )

    entries = DatasetManifest.read_yaml(manifest_path).entries
    described = {entry.image_key for entry in entries}
    present = {
        read.image_key: package_dir for package_dir, read in scan.verified_reads.items()
    }
    return DatasetManifestDrift(
        manifest_path=manifest_path,
        added_package_dirs=tuple(
            sorted(
                (package_dir for key, package_dir in present.items() if key not in described),
                key=lambda path: path.name,
            )
        ),
        missing_package_dirs=tuple(
            sorted(
                (
                    Path(entry.package_dir)
                    for entry in entries
                    if _is_under(Path(entry.package_dir), root)
                    and entry.image_key not in present
                ),
                key=lambda path: path.name,
            )
        ),
        unfinalized_package_dirs=scan.invalid_children,
    )


def _is_under(path: Path, root: Path) -> bool:
    """Say whether ``path`` names something inside ``root``.

    Resolved on both sides so a manifest recording ``../packages/sample-a``
    and a folder reached by a different but equivalent path agree.
    """

    try:
        resolved = path.resolve()
        resolved_root = root.resolve()
    except OSError:
        return False
    return resolved == resolved_root or resolved_root in resolved.parents


@dataclass(frozen=True)
class _FolderScan:
    """What one discovery bar saw, before any manifest is written.

    ``refused`` is carried explicitly rather than inferred from an empty
    package list, because the two bars refuse on different evidence: the
    finalized bar refuses on an unreadable member, the loose bar reports the
    same shape and continues.

    ``repeated_images`` names, under the finalized bar, each package whose
    image an earlier package of the walk already holds; the loose bar reads
    no image and leaves that to the manifest writer.

    ``invalid_packages`` carries the finalization gate's reason for each
    member of ``invalid_children`` under the finalized bar, and is empty under
    the loose bar, whose invalid children hold no package at all.

    ``verified_reads`` carries, under the finalized bar, what the gate's
    verified read of each registered package found: the package, the
    fingerprint of its arrays and the key of its image. The manifest is written from these, so a
    registration reads each package's arrays once. The loose bar reads no
    arrays while scanning, and leaves the manifest writer to read them.
    """

    package_dirs: tuple[Path, ...]
    invalid_children: tuple[Path, ...]
    repeated_images: tuple[RepeatedImage, ...]
    annotated_data_root: Path | None
    refused: bool
    ambiguous_annotated_data_root: Path | None = None
    invalid_packages: tuple[InvalidPackage, ...] = ()
    verified_reads: Mapping[Path, VerifiedPackageRead] = field(default_factory=dict)


def _built_annotated_data_root(root: Path) -> Path | None:
    """Return the built ``annotated-data`` root containing ``annotated-data.yaml`` if
    ``root`` is its ``packages`` dir, the root itself, or its parent, else ``None``.
    """

    metadata_name = ANNOTATED_DATA_METADATA_FILENAME
    if root.name == PACKAGES_DIRNAME and (root.parent / metadata_name).exists():
        return root.parent
    if (root / PACKAGES_DIRNAME).is_dir() and (root / metadata_name).exists():
        return root
    if (root / ANNOTATED_DATA_DIRNAME / metadata_name).exists():
        return root / ANNOTATED_DATA_DIRNAME
    return None


def _scan_finalized_packages(root: Path) -> _FolderScan:
    annotated_data_root = _built_annotated_data_root(root)
    walked = _package_dirs_under(root)
    if annotated_data_root is not None:
        outside_the_build = tuple(
            package_dir
            for package_dir in walked
            if not _is_under(package_dir, annotated_data_root)
        )
        inside_the_build = tuple(
            package_dir
            for package_dir in walked
            if _is_under(package_dir, annotated_data_root)
        )
        if outside_the_build and inside_the_build:
            return _FolderScan(
                package_dirs=(),
                invalid_children=(),
                repeated_images=(),
                annotated_data_root=annotated_data_root,
                ambiguous_annotated_data_root=annotated_data_root,
                refused=True,
            )

    scan = scan_finalized_packages(walked)
    return _FolderScan(
        package_dirs=scan.package_dirs,
        invalid_children=tuple(item.package_dir for item in scan.invalid_packages),
        repeated_images=scan.repeated_images,
        annotated_data_root=annotated_data_root,
        refused=(
            bool(scan.repeated_images)
            or bool(scan.invalid_packages)
            or not scan.package_dirs
        ),
        invalid_packages=scan.invalid_packages,
        verified_reads={
            package_dir: VerifiedPackageRead(
                package=verdict.package,
                payload_fingerprint=verdict.payload_fingerprint,
                image_key=verdict.image_key,
            )
            for package_dir, verdict in scan.verdicts.items()
            if verdict.package is not None
            and verdict.payload_fingerprint is not None
            and verdict.image_key is not None
        },
    )


def _package_dirs_under(root: Path) -> tuple[Path, ...]:
    """Return every package directory at any depth under ``root``, skipping paths whose
    ``root``-relative parts match ``path_in_ignored_package_subtree``.
    """

    return tuple(
        package_dir
        for package_dir in walk_package_dirs(root)
        if not path_in_ignored_package_subtree(package_dir.relative_to(root))
    )


def _scan_any_packages(root: Path) -> _FolderScan:
    valid_dirs: list[Path] = []
    for package_dir in _package_dirs_under(root):
        # Read so that a sample.yaml that cannot be read raises here, as a
        # scan failure; which packages hold the same image is the manifest
        # writer's to find, since it reads the images.
        load_sample_package(package_dir / SAMPLE_MANIFEST_NAME)
        valid_dirs.append(package_dir)

    invalid_children = tuple(
        child
        for child in sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )
        if child.name not in PACKAGE_SCAN_IGNORED_DIRS
        and not child.name.endswith(".zip")
        and not any(
            child == package_dir or child in package_dir.parents
            for package_dir in valid_dirs
        )
    )

    return _FolderScan(
        package_dirs=tuple(sorted(valid_dirs, key=lambda path: path.name)),
        invalid_children=invalid_children,
        repeated_images=(),
        annotated_data_root=None,
        refused=not valid_dirs,
    )
