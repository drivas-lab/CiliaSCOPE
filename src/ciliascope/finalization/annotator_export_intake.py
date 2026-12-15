"""Direct intake for annotator export ZIPs into training-ready corpora.

An import reads each package's arrays a bounded number of times: the
finalization gate reads every package once (and the builder and the
received-package verdict reuse that read while the package's files are
unchanged), the received-package verdict reads it once more for its
structural checks, the key of its image is taken on the gate's read and
kept in the delivery record, the builder
reads each copy once to write the dataset manifest, and the manifest
enrichment and the readiness report share one further read of each copy.
Packages kept from earlier deliveries are read again by the gate and the
verdict on every import. Every one of those reads checks every array
against the hash its manifest records.
"""

from __future__ import annotations

import io
import os
import shutil
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import numpy as np

from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.sample_catalog import (
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.contracts.training_datasets import SampleMetadataEntry
from ciliascope.contracts.provenance import named_source_lab
from ciliascope.errors import InputRefusal
from ciliascope.finalization.annotated_data import (
    ANNOTATED_DATA_METADATA_FILENAME,
    annotated_data_destination_issue,
    build_annotated_data_folder,
    target_annotated_data_root,
)
from ciliascope.datasets.dataset_manifest import (
    VerifiedPackageRead,
    read_package_for_manifest,
)
from ciliascope.finalization.finalized_packages import finalized_package_verdict
from ciliascope.finalization.received_package_qc import (
    PackageValidationReport,
    validate_received_packages,
)
from ciliascope.io.package.finalization_records import FinalizedPackagePixelSizeOutOfRange
from ciliascope.io.package.discovery import (
    SAMPLE_MANIFEST_NAME,
    find_package_dirs,
    package_dirs_in_archive_members,
)
from ciliascope.io.formats.safe_zip import SafeZipLimits, extract_zip_archive
from ciliascope.io.package.image_key import image_key_of
from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.io.package.reader import load_sample_payload
from ciliascope.contracts.sample_package_errors import CILIAML_PACKAGE_REFUSAL
from ciliascope.io.workspace.ciliaml_workspace import package_bytes_written_by_ciliaml
from ciliascope.knowledge.declared_markers import DeclaredMarkers, local_declared_markers, package_declared_markers
from ciliascope.knowledge.markers import MarkerLibrary

READINESS_REPORT_FILENAME = "intake-readiness.yaml"
# Every annotator export ZIP an import accepted is kept here, unpacked, one
# folder per ZIP named by the SHA-256 of its bytes, beside the annotated-data
# folder. The annotated-data folder is built from all of them, so a later
# import adds to what earlier ones accepted instead of replacing it.
DELIVERIES_DIRNAME = "annotator-deliveries"
DELIVERY_RECORD_FILENAME = "delivery.yaml"
DELIVERY_RECORD_SCHEMA = "ciliascope-annotator-delivery-v1"
# The folder the ZIPs are unpacked in while an import runs, beside its
# destination; removed when the import ends.
_PENDING_PREFIX = ".annotator-export-intake-"
# Where an unpacked ZIP holds its packages: by sample, or by slide and sample.
# The import reads them there, and asking for the sending lab looks there too.
_PACKAGE_LAYOUT = "direct_or_nested"
READINESS_REPORT_SCHEMA = "ciliascope-training-intake-readiness-v2"
_SUPPORTED_FOREGROUND_BY_SCHEMA = {
    "cilium-instance": "cilium",
    "cilium-semantic-binary": "cilium",
    "nucleus-semantic-binary": "nucleus",
}
_PIXEL_SIZE_RTOL = 1e-6
_PIXEL_SIZE_ATOL = 1e-9
_BATCH_METADATA_FIELDS = ("microscope", "cell_line", "protocol")
_MAX_ZIP_MEMBERS = 100_000
_MAX_ZIP_MEMBER_BYTES = 5 * 1024 * 1024 * 1024
_MAX_ZIP_TOTAL_BYTES = 20 * 1024 * 1024 * 1024
_MAX_ZIP_COMPRESSION_RATIO = 10_000
# A package's records are a few kilobytes; a member under a record's name
# larger than this is not read in place, and the unpacking that follows
# meets it under the archive limits instead.
_MAX_RECORD_READ_IN_PLACE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class IntakeSourceArchive:
    path: Path
    sha256: str
    package_count: int


@dataclass(frozen=True)
class AnnotatorExportIntakeResult:
    """What an import built.

    ``source_archives`` names every ZIP the annotated-data folder is built
    from, those earlier imports accepted first, in the order they were
    received; ``received_archives`` names those this import added. A ZIP
    whose bytes were received before is in the first and not the second.
    ``package_count`` counts the packages of all of them.
    """

    annotated_data_root: Path
    dataset_manifest_path: Path
    readiness_report_path: Path
    package_count: int
    source_archives: tuple[IntakeSourceArchive, ...]
    received_archives: tuple[IntakeSourceArchive, ...] = ()


@dataclass(frozen=True)
class _ReceivedPackage:
    """One package of a received ZIP, with what identifies its sample and its image.

    ``image_identity`` is the canonical decoded-stack digest of the image
    channels, the identity the private corpus compares images by: equal for
    the same pixel values whatever number type stores them.
    """

    package_dir: Path
    sample_id: str
    slide_id: str | None
    image_identity: str
    archive_name: str
    # The lab that sent the package: its own, or the one the receiver named
    # for its delivery. ``None`` only for a package an earlier import kept
    # before packages named their lab.
    source_lab: str | None = None

    @property
    def named(self) -> str:
        slide = f", slide {self.slide_id}" if self.slide_id else ""
        return f"sample {self.sample_id}{slide} in {self.archive_name}"


@dataclass(frozen=True)
class _Delivery:
    """A received ZIP: its unpacked folder and the packages found in it."""

    source: IntakeSourceArchive
    root: Path
    received_at: str
    # Position among all received ZIPs: ZIPs of one import share a time.
    receipt_index: int
    packages: tuple[_ReceivedPackage, ...]
    # The lab the receiver named for the packages of this ZIP that named
    # none; ``None`` when every package named its own.
    source_lab_named_at_intake: str | None = None


@dataclass(frozen=True)
class TrainingReadinessReport:
    payload: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return self.payload


def intake_annotator_export_zips(
    *,
    zip_paths: Sequence[Path],
    output_root: Path,
    created_by: str | None,
    source_lab: str | None = None,
) -> AnnotatorExportIntakeResult:
    """Rebuild annotated-data from new deliveries, skipping previously received ZIP
    digests. Require an identified source lab, accepted QC and unique images.
    Distinct images may share a sample ID. Restore prior deliveries and data on
    failure.
    """

    archives = tuple(Path(path) for path in zip_paths)
    if not archives:
        raise InputRefusal("At least one annotator export ZIP is required.")
    lab = named_source_lab(source_lab)
    if source_lab is not None and lab is None:
        raise InputRefusal(
            f"{source_lab!r} does not name a lab. Name the lab that sent these exports. "
            "Nothing was imported."
        )

    # A package CiliaML wrote is refused by the package reader whatever else
    # is true of its ZIP, so it is looked for first: before a lab is asked
    # for or written into any manifest, and before the ZIP of a built folder
    # is sent to be registered, where the same reader would refuse it.
    _refuse_packages_ciliaml_wrote(
        [
            (archive_path.name, package_name)
            for archive_path in archives
            for package_name in _packages_ciliaml_wrote_in_archive(archive_path)
        ]
    )
    for archive_path in archives:
        if _is_built_data_folder_archive(archive_path):
            raise InputRefusal(
                f"{archive_path.name} is the ZIP of a built annotated-data folder, not an "
                "annotator export. Unzip it and register the unzipped annotated-data folder. "
                "Nothing was imported."
            )

    output_root = Path(output_root)
    final_annotated_data_root = target_annotated_data_root(output_root)
    destination_issue = annotated_data_destination_issue(
        final_annotated_data_root, then="import again"
    )
    if destination_issue is not None:
        raise InputRefusal(destination_issue)
    # The ZIPs are unpacked beside the annotated-data folder, never inside it:
    # the folder there is replaced only as a whole, by the build.
    work_root = final_annotated_data_root.parent
    deliveries_root = work_root / DELIVERIES_DIRNAME
    earlier = _kept_deliveries(deliveries_root)
    # The folders that have to be created to hold the work folder, outermost
    # first, so that a refused import can take away exactly those again.
    created_folders = [
        folder for folder in (*reversed(work_root.parents), work_root) if not folder.exists()
    ]
    pending_root = work_root / f"{_PENDING_PREFIX}{os.getpid()}-{uuid.uuid4().hex}"
    pending_root.mkdir(parents=True)
    try:
        received_digests = {delivery.source.sha256 for delivery in earlier}
        received_at = datetime.now(UTC).isoformat()
        extracted: list[tuple[Path, str, Path, tuple[Path, ...]]] = []
        for archive_path in archives:
            digest = sha256_of_file(archive_path)
            if digest in received_digests:
                continue
            received_digests.add(digest)
            archive_root = pending_root / digest
            archive_root.mkdir()
            extract_zip_archive(
                archive_path,
                archive_root,
                limits=_safe_zip_limits(),
            )
            extracted.append(
                (archive_path, digest, archive_root, _packages_naming_no_lab(archive_root))
            )
        # Every package names its lab before the finalization gate reads it,
        # so the gate's verdict is on the bytes the annotated data will hold.
        _refuse_packages_naming_no_lab(
            [(archive_path, unnamed) for archive_path, _d, _r, unnamed in extracted], lab
        )
        unpacked: list[tuple[Path, str, Path, tuple[Path, ...]]] = []
        named_at_intake: dict[str, str] = {}
        for archive_path, digest, archive_root, unnamed in extracted:
            for package_dir in unnamed:
                _name_sending_lab(package_dir, lab)
            if unnamed:
                named_at_intake[digest] = lab
            discovered = _discover_valid_package_dirs(
                archive_root,
                archive_name=archive_path.name,
            )
            unpacked.append((archive_path, digest, archive_root, discovered))

        # One verdict on every package the annotated data will hold, the
        # one ciliascope-qc gives: a package that is not accepted refuses
        # the import, and training eligibility goes to the readiness report.
        archive_name_by_dir = {
            package.package_dir: package.archive_name
            for delivery in earlier
            for package in delivery.packages
        }
        for archive_path, _digest, _root, discovered in unpacked:
            archive_name_by_dir.update(dict.fromkeys(discovered, archive_path.name))
        verdicts = validate_received_packages(list(archive_name_by_dir))
        _refuse_packages_not_accepted(verdicts, archive_name_by_dir)

        new = [
            _Delivery(
                source=IntakeSourceArchive(
                    path=archive_path,
                    sha256=digest,
                    package_count=len(discovered),
                ),
                root=archive_root,
                received_at=received_at,
                receipt_index=len(earlier) + index,
                packages=tuple(
                    _received_package(package_dir, archive_name=archive_path.name)
                    for package_dir in discovered
                ),
                source_lab_named_at_intake=named_at_intake.get(digest),
            )
            for index, (archive_path, digest, archive_root, discovered) in enumerate(unpacked)
        ]
        deliveries = (*earlier, *new)
        _refuse_repeated_images(
            [package for delivery in deliveries for package in delivery.packages]
        )
        verdict_by_image_key = {
            verdict.image_key: verdict for verdict in verdicts if verdict.image_key is not None
        }
        source_archives = tuple(delivery.source for delivery in deliveries)
        for delivery in new:
            _write_delivery_record(delivery)
        with redirect_stdout(io.StringIO()):
            build_result = build_annotated_data_folder(
                finalized_package_paths=tuple(
                    package.package_dir
                    for delivery in deliveries
                    for package in delivery.packages
                ),
                output_root=output_root,
                created_by=created_by,
                prepare_pending=lambda root: _prepare_intake_outputs(
                    root,
                    source_archives=source_archives,
                    reported_annotated_data_root=final_annotated_data_root,
                    verdicts=verdict_by_image_key,
                ),
                promote_alongside=lambda: _keep_deliveries(
                    new, deliveries_root=deliveries_root
                ),
            )
        readiness_report_path = build_result.root / READINESS_REPORT_FILENAME
        return AnnotatorExportIntakeResult(
            annotated_data_root=build_result.root,
            dataset_manifest_path=build_result.dataset_manifest_path,
            readiness_report_path=readiness_report_path,
            package_count=build_result.package_count,
            source_archives=source_archives,
            received_archives=tuple(delivery.source for delivery in new),
        )
    finally:
        shutil.rmtree(pending_root, ignore_errors=True)
        # A refused import leaves none of the folders it created behind. After
        # an import that succeeded they hold the corpus and stay: a folder
        # that is not empty is not removed.
        for folder in reversed(created_folders):
            try:
                folder.rmdir()
            except OSError:
                break


def archives_needing_a_lab_named(
    zip_paths: Sequence[Path], *, output_root: Path
) -> tuple[Path, ...]:
    """Return not-yet-received ``zip_paths`` whose in-place ``sample.yaml`` scan finds
    any package missing ``source_lab``.

    Skips unreadable files, CiliaML archives, and built annotated-data ZIPs so
    ``intake_annotator_export_zips`` reports those errors.
    """

    from ciliascope.io.yaml_files import read_yaml_bytes

    deliveries_root = target_annotated_data_root(Path(output_root)).parent / DELIVERIES_DIRNAME
    try:
        received = {delivery.source.sha256 for delivery in _kept_deliveries(deliveries_root)}
    except InputRefusal:
        # The import refuses such a deliveries folder before it asks anything.
        received = set()
    needing: list[Path] = []
    for archive_path in (Path(path) for path in zip_paths):
        try:
            if sha256_of_file(archive_path) in received:
                continue
            if _packages_ciliaml_wrote_in_archive(archive_path):
                continue
            if _is_built_data_folder_archive(archive_path):
                continue
            with zipfile.ZipFile(archive_path) as members:
                for package_dir in package_dirs_in_archive_members(members.namelist(), layout=_PACKAGE_LAYOUT):
                    name = f"{package_dir.as_posix()}/{SAMPLE_MANIFEST_NAME}"
                    manifest = read_yaml_bytes(members.read(name), source=f"{archive_path.name}:{name}")
                    if manifest.get("source_lab") is None:
                        needing.append(archive_path)
                        break
        except (OSError, ValueError, zipfile.BadZipFile):
            continue
    return tuple(needing)


def _packages_ciliaml_wrote_in_archive(archive_path: Path) -> tuple[str, ...]:
    """Inspect non-hidden ``sample.yaml`` and sibling
    ``sample.zarr/{zarr.json,.zattrs}`` members in place and return folder names
    matching ``package_bytes_written_by_ciliaml``.

    Skips members larger than ``_MAX_RECORD_READ_IN_PLACE_BYTES`` and returns ``()``
    if the archive cannot be opened.
    """
    try:
        with zipfile.ZipFile(archive_path) as members:
            infos = {info.filename: info for info in members.infolist()}

            def record(name: str) -> bytes:
                info = infos.get(name)
                if info is None or info.file_size > _MAX_RECORD_READ_IN_PLACE_BYTES:
                    return b""
                return members.read(info)

            found = []
            for name in sorted(infos):
                path = PurePosixPath(name)
                if path.name != SAMPLE_MANIFEST_NAME or name.endswith("/"):
                    continue
                if any(part.startswith(".") for part in path.parent.parts):
                    continue
                prefix = "" if path.parent == PurePosixPath(".") else f"{path.parent.as_posix()}/"
                store = (record(f"{prefix}sample.zarr/{meta}") for meta in ("zarr.json", ".zattrs"))
                if package_bytes_written_by_ciliaml(record(name), store):
                    found.append(path.parent.name or Path(archive_path).stem)
            return tuple(found)
    except (OSError, zipfile.BadZipFile):
        return ()


def _refuse_packages_ciliaml_wrote(found: Sequence[tuple[str, str]]) -> None:
    """Refuse the import when a ZIP holds a package CiliaML wrote, naming each with its ZIP.

    ``found`` pairs a ZIP's name with a package folder's name. The reason is
    the package reader's own sentence for such a package.
    """
    if not found:
        return
    if len(found) == 1:
        archive_name, package_name = found[0]
        raise InputRefusal(
            f"{package_name} in {archive_name} cannot be imported: {CILIAML_PACKAGE_REFUSAL}. "
            "Nothing was imported."
        )
    listed = "; ".join(f"{package_name} in {archive_name}" for archive_name, package_name in found)
    raise InputRefusal(
        f"{len(found)} packages cannot be imported: {listed}. For each, "
        f"{CILIAML_PACKAGE_REFUSAL}. Nothing was imported."
    )


def _is_built_data_folder_archive(archive_path: Path) -> bool:
    """Whether the ZIP holds a built annotated-data folder, told by the folder's record.

    Such a ZIP holds one folder with the record ``annotated-data.yaml`` in
    it and the packages below. An annotator export holds packages by slide
    and sample and no such record. A file that cannot be opened as a ZIP is
    not taken for one; unpacking it says what is wrong with it.
    """
    try:
        with zipfile.ZipFile(archive_path) as members:
            return any(
                name.count("/") == 1 and name.endswith("/" + ANNOTATED_DATA_METADATA_FILENAME)
                for name in members.namelist()
            )
    except (OSError, zipfile.BadZipFile):
        return False


def build_training_readiness_report(
    *,
    annotated_data_root: Path,
    source_archives: Sequence[IntakeSourceArchive],
    readiness_report_path: Path | None = None,
    reported_annotated_data_root: Path | None = None,
    verified_reads: Mapping[Path, VerifiedPackageRead] | None = None,
    verdicts: Mapping[str, PackageValidationReport] | None = None,
) -> TrainingReadinessReport:
    """Classify whether ``annotated_data_root`` satisfies training-export constraints
    and return a ``TrainingReadinessReport``. Reuses supplied ``verified_reads`` (by
    package directory) and QC ``verdicts`` (by ``image_key``), computing any missing
    ones once. Packages failing training eligibility are blocked from all targets.
    """

    annotated_data_root = Path(annotated_data_root)
    dataset_manifest_path = annotated_data_root / "dataset.yaml"
    output_root = (
        annotated_data_root
        if reported_annotated_data_root is None
        else Path(reported_annotated_data_root)
    )
    output_report_path = (
        output_root / READINESS_REPORT_FILENAME
        if readiness_report_path is None
        else output_root / Path(readiness_report_path).name
    )
    manifest = DatasetManifest.read_yaml(dataset_manifest_path)
    reads = _verified_reads_for(manifest, verified_reads)
    manifest = _manifest_with_package_metadata(manifest, reads)
    if verdicts is None:
        verdicts = {
            verdict.image_key: verdict
            for verdict in validate_received_packages(
                [entry.package_dir for entry in manifest.entries]
            )
            if verdict.image_key is not None
        }
    local_markers = local_declared_markers()
    records = [
        _readiness_record(
            entry,
            read=reads[_key(entry.package_dir)],
            marker_library=_package_marker_library(local_markers, reads[_key(entry.package_dir)].package,
                                                   entry.package_dir),
            verdict=verdicts[entry.image_key],
        )
        for entry in manifest.entries
    ]
    constraints = _dataset_constraints(records)
    payload = {
        "schema": READINESS_REPORT_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "source_archives": [_source_archive_entry(source) for source in source_archives],
        "accepted_packages": [
            _accepted_package_entry(
                package_dir=record["package_dir"],
                read=reads[_key(record["package_dir"])],
                annotated_data_root=annotated_data_root,
                verdict=record["verdict"],
            )
            for record in records
        ],
        "trainable_targets": {
            target: _target_readiness(records, target=target)
            for target in ("cilium", "nucleus")
        },
        "dataset_constraints": constraints,
        "batch_metadata": _batch_metadata_report(manifest),
        "outputs": {
            "annotated_data_root": str(output_root),
            "dataset_manifest_path": str(output_root / dataset_manifest_path.name),
            "readiness_report_path": str(output_report_path),
        },
    }
    return TrainingReadinessReport(payload=payload)


def _safe_zip_limits() -> SafeZipLimits:
    return SafeZipLimits(
        max_members=_MAX_ZIP_MEMBERS,
        max_member_bytes=_MAX_ZIP_MEMBER_BYTES,
        max_total_bytes=_MAX_ZIP_TOTAL_BYTES,
        max_compression_ratio=_MAX_ZIP_COMPRESSION_RATIO,
    )


def _discover_valid_package_dirs(
    root: Path,
    *,
    archive_name: str,
) -> tuple[Path, ...]:
    package_dirs = find_package_dirs(root, layout=_PACKAGE_LAYOUT)
    if not package_dirs:
        raise InputRefusal(f"{archive_name} holds no sample packages.")
    for package_dir in package_dirs:
        # The verdict is kept, so the builder that takes these packages next
        # does not run the gate on them a second time.
        failure = finalized_package_verdict(package_dir).failure
        if isinstance(failure, FinalizedPackagePixelSizeOutOfRange):
            # Named, so the person knows which package of the ZIP to put
            # right; nothing of the ZIP is imported while it holds one.
            raise InputRefusal(
                f"Nothing in {archive_name} was imported because of its package "
                f"{package_dir.name}: {failure}"
            ) from failure
    return package_dirs


def _packages_naming_no_lab(root: Path) -> tuple[Path, ...]:
    """The unpacked packages under ``root`` whose manifest names no sending lab.

    A manifest that cannot be read is left to the finalization gate, which
    says what is wrong with it.
    """

    unnamed = []
    for package_dir in find_package_dirs(root, layout=_PACKAGE_LAYOUT):
        try:
            manifest = read_package_manifest(package_dir)
        except (OSError, ValueError):
            continue
        if manifest.get("source_lab") is None:
            unnamed.append(package_dir)
    return tuple(unnamed)


def _refuse_packages_naming_no_lab(
    unnamed_by_archive: Sequence[tuple[Path, tuple[Path, ...]]], lab: str | None
) -> None:
    """Refuse an import whose packages name no lab when the receiver named none."""

    if lab is not None:
        return
    unnamed = [(archive.name, len(dirs)) for archive, dirs in unnamed_by_archive if dirs]
    if not unnamed:
        return
    listed = "; ".join(
        f"{name} ({count} package{'' if count == 1 else 's'})" for name, count in unnamed
    )
    raise InputRefusal(
        f"Packages in {listed} do not say which lab sent them. Name the lab that sent "
        "these exports, and it is recorded in each of those packages. Nothing was imported."
    )


def _name_sending_lab(package_dir: Path, lab: str) -> None:
    """Record ``lab`` as the sender in a received package's manifest."""

    manifest_path = package_dir / "sample.yaml"
    manifest = read_package_manifest(manifest_path)
    manifest["source_lab"] = lab
    write_yaml(manifest_path, manifest)


def _received_package(package_dir: Path, *, archive_name: str) -> _ReceivedPackage:
    """Identify one unpacked package by its sample and by the key of its image."""

    # The gate has read the package already, and took the key of its image
    # on that read; a package it could not read is read again here so that
    # what is wrong with it is raised as the reader words it.
    verdict = finalized_package_verdict(package_dir)
    if verdict.package is None or verdict.image_key is None:
        payload = load_sample_payload(package_dir)
        package, image_key = payload.package, image_key_of(payload.image)
    else:
        package, image_key = verdict.package, verdict.image_key
    return _ReceivedPackage(
        package_dir=package_dir,
        sample_id=package.sample_id,
        slide_id=package.slide_id,
        image_identity=image_key,
        archive_name=archive_name,
        source_lab=package.source_lab,
    )


def _refuse_repeated_images(packages: Sequence[_ReceivedPackage]) -> None:
    """Refuse two packages of one image, whatever each calls its sample.

    A second annotation of an image already received is named as the same
    image. Packages that share a sample id and hold different images are
    different samples, and pass.
    """

    by_image: dict[str, _ReceivedPackage] = {}
    for package in packages:
        earlier = by_image.get(package.image_identity)
        if earlier is not None:
            raise InputRefusal(
                f"{earlier.named} and {package.named} hold the same image, and an image "
                "enters the annotated data once. Leave one of them out of the import. "
                "Nothing was imported."
            )
        by_image[package.image_identity] = package


def _refuse_packages_not_accepted(
    verdicts: Sequence[PackageValidationReport],
    archive_name_by_dir: Mapping[Path, str],
) -> None:
    """Refuse the import when a package is not structurally valid and finalized.

    Each such package is named with the ZIP it came in and the reasons
    ``ciliascope-qc`` gives for it.
    """

    refused = [verdict for verdict in verdicts if not verdict.accepted]
    if not refused:
        return
    details = "; ".join(
        f"{verdict.sample_id or verdict.package_dir.name} in "
        f"{archive_name_by_dir[verdict.package_dir]} ("
        + "; ".join(verdict.acceptance_reasons())
        + ")"
        for verdict in refused
    )
    if len(refused) == 1:
        opening = "1 package is not accepted, because it is"
    else:
        opening = f"{len(refused)} packages are not accepted, because they are"
    raise InputRefusal(
        f"{opening} not structurally valid and finalized: {details}. Nothing was imported."
    )


def _kept_deliveries(deliveries_root: Path) -> tuple[_Delivery, ...]:
    """The deliveries earlier imports kept, in the order they were received."""

    if not deliveries_root.is_dir():
        return ()
    deliveries: list[_Delivery] = []
    for folder in sorted(deliveries_root.iterdir()):
        record_path = folder / DELIVERY_RECORD_FILENAME
        record = read_yaml(record_path) if record_path.is_file() else None
        if record is None or record.get("schema") != DELIVERY_RECORD_SCHEMA:
            raise InputRefusal(
                f"{folder} is in the folder of received annotator exports, but it holds "
                f"no {DELIVERY_RECORD_FILENAME} saying which ZIP it came from. Move it out "
                f"of {deliveries_root}, then import again. Nothing was imported."
            )
        source = record["source_archive"]
        archive_name = Path(source["path"]).name
        deliveries.append(
            _Delivery(
                source=IntakeSourceArchive(
                    path=Path(source["path"]),
                    sha256=str(source["sha256"]),
                    package_count=len(record["packages"]),
                ),
                root=folder,
                received_at=str(record["received_at"]),
                receipt_index=int(record["receipt_index"]),
                packages=tuple(
                    _ReceivedPackage(
                        package_dir=folder / str(item["path"]),
                        sample_id=str(item["sample_id"]),
                        slide_id=item.get("slide_id"),
                        image_identity=str(item["image_canonical_stack_sha256"]),
                        archive_name=archive_name,
                        source_lab=item.get("source_lab"),
                    )
                    for item in record["packages"]
                ),
                source_lab_named_at_intake=record.get("source_lab_named_at_intake"),
            )
        )
    return tuple(sorted(deliveries, key=lambda item: item.receipt_index))


def _write_delivery_record(delivery: _Delivery) -> None:
    """Record a received ZIP beside its unpacked packages, still in the temporary folder."""

    record: dict[str, object] = {
        "schema": DELIVERY_RECORD_SCHEMA,
        "received_at": delivery.received_at,
        "receipt_index": delivery.receipt_index,
        "source_archive": {
            "path": str(delivery.source.path),
            "sha256": delivery.source.sha256,
        },
    }
    # Written only when the receiver named the lab for some of the ZIP's
    # packages; each package's own lab is on its line below.
    if delivery.source_lab_named_at_intake is not None:
        record["source_lab_named_at_intake"] = delivery.source_lab_named_at_intake
    record["packages"] = [
        {
            "path": package.package_dir.relative_to(delivery.root).as_posix(),
            "sample_id": package.sample_id,
            "slide_id": package.slide_id,
            "image_canonical_stack_sha256": package.image_identity,
            **({} if package.source_lab is None else {"source_lab": package.source_lab}),
        }
        for package in delivery.packages
    ]
    write_yaml(delivery.root / DELIVERY_RECORD_FILENAME, record)


def _keep_deliveries(
    deliveries: Sequence[_Delivery], *, deliveries_root: Path
) -> Callable[[], None]:
    """Move each new delivery's folder among the kept ones; return what moves them back.

    A move that fails moves back the folders moved before it, and removes the
    deliveries folder again if this call created it, before the failure is
    raised: the deliveries folder is then as it was.
    """

    created_root = bool(deliveries) and not deliveries_root.exists()
    moved: list[_Delivery] = []

    def withdraw() -> None:
        while moved:
            delivery = moved[-1]
            (deliveries_root / delivery.source.sha256).replace(delivery.root)
            moved.pop()
        if created_root:
            deliveries_root.rmdir()

    if not deliveries:
        return withdraw
    deliveries_root.mkdir(exist_ok=True)
    try:
        for delivery in deliveries:
            delivery.root.replace(deliveries_root / delivery.source.sha256)
            moved.append(delivery)
    except BaseException:
        withdraw()
        raise
    return withdraw


def _prepare_intake_outputs(
    annotated_data_root: Path,
    *,
    source_archives: Sequence[IntakeSourceArchive],
    reported_annotated_data_root: Path,
    verdicts: Mapping[str, PackageValidationReport],
) -> None:
    dataset_manifest_path = annotated_data_root / "dataset.yaml"
    manifest = DatasetManifest.read_yaml(dataset_manifest_path)
    # One verified read of each copied package serves both the manifest
    # written here and the readiness report.
    reads = _verified_reads_for(manifest, None)
    _manifest_with_package_metadata(manifest, reads).write_yaml(dataset_manifest_path)
    readiness_report_path = annotated_data_root / READINESS_REPORT_FILENAME
    report = build_training_readiness_report(
        annotated_data_root=annotated_data_root,
        source_archives=source_archives,
        readiness_report_path=readiness_report_path,
        reported_annotated_data_root=reported_annotated_data_root,
        verified_reads=reads,
        verdicts=verdicts,
    )
    write_yaml(readiness_report_path, report.to_dict())


def _key(package_dir: Path | str) -> Path:
    return Path(package_dir).expanduser().resolve()


def _verified_reads_for(
    manifest: DatasetManifest,
    known: Mapping[Path, VerifiedPackageRead] | None,
) -> dict[Path, VerifiedPackageRead]:
    """A verified read of every package the manifest names, reusing ``known``."""

    reads = {_key(path): read for path, read in (known or {}).items()}
    for entry in manifest.entries:
        key = _key(entry.package_dir)
        if key not in reads:
            reads[key] = read_package_for_manifest(entry.package_dir)
    return reads


def _manifest_with_package_metadata(
    manifest: DatasetManifest,
    reads: Mapping[Path, VerifiedPackageRead],
) -> DatasetManifest:
    entries: list[DatasetEntry] = []
    for entry in manifest.entries:
        read = reads[_key(entry.package_dir)]
        package = read.package
        entries.append(
            DatasetEntry.from_sample_package(
                package,
                package_dir=entry.package_dir,
                payload_fingerprint=read.payload_fingerprint,
                image_key=read.image_key,
                metadata=SampleMetadataEntry(
                    sample_id=package.sample_id,
                    microscope=entry.microscope or package.microscope,
                    protocol=entry.protocol or package.protocol,
                    cell_line=entry.cell_line or package.cell_line,
                    extra=dict(entry.extra),
                ),
            )
        )
    return DatasetManifest(
        dataset_id=manifest.dataset_id,
        entries=entries,
        named_by=manifest.named_by,
        root_dir=manifest.root_dir,
    )


def _accepted_package_entry(
    *,
    package_dir: Path,
    read: VerifiedPackageRead,
    annotated_data_root: Path,
    verdict: PackageValidationReport,
) -> dict[str, object]:
    package = read.package
    return {
        "sample_id": package.sample_id,
        "image_key": read.image_key,
        "slide_id": package.slide_id,
        "annotator": package.annotator,
        "source_lab": package.source_lab,
        "package_dir": package_dir.relative_to(annotated_data_root).as_posix(),
        "payload_fingerprint": read.payload_fingerprint,
        "verdict": {
            "structurally_valid": verdict.structurally_valid,
            "finalized": verdict.finalized,
            "training_eligible": verdict.training_eligible,
            "reasons": list(verdict.failing_reasons()),
        },
    }


def _source_archive_entry(source: IntakeSourceArchive) -> dict[str, object]:
    return {
        "path": str(source.path),
        "sha256": source.sha256,
        "package_count": source.package_count,
    }


def _readiness_record(
    entry,
    *,
    read: VerifiedPackageRead,
    marker_library: MarkerLibrary,
    verdict: PackageValidationReport,
) -> dict[str, object]:
    package = read.package
    channel_marker_ids = tuple(
        assignment.marker_id
        for assignment in sorted(package.channels.assignments, key=lambda item: item.index)
    )
    return {
        "sample_id": entry.sample_id,
        "image_key": entry.image_key,
        "package_dir": entry.package_dir,
        "package": package,
        "channel_marker_ids": channel_marker_ids,
        "unexportable_channel_marker_ids": _unexportable_channel_marker_ids(
            channel_marker_ids,
            marker_library=marker_library,
        ),
        "pixel_size_um": float(package.pixel_size_um),
        "foreground_class": _foreground_class_for_schema(package.mask_schema),
        "mask_schema": package.mask_schema,
        "verdict": verdict,
    }


def _package_marker_library(local: DeclaredMarkers, package, package_dir) -> MarkerLibrary:
    """This machine's library plus the package's own marker definitions.

    A package whose definitions differ from this machine's fails the
    provenance check of its verdict; its markers are then read with this
    machine's library alone.
    """

    try:
        return package_declared_markers(local, package, package_dir).library
    except ValueError:
        return local.library


def _unexportable_channel_marker_ids(
    marker_ids: Sequence[str],
    *,
    marker_library: MarkerLibrary,
) -> tuple[str, ...]:
    blocked: list[str] = []
    for marker_id in marker_ids:
        entry = marker_library.get(marker_id)
        if entry is None or not entry.bindable:
            blocked.append(marker_id)
    return tuple(blocked)


def _foreground_class_for_schema(mask_schema: str) -> str | None:
    return _SUPPORTED_FOREGROUND_BY_SCHEMA.get(mask_schema)


def _dataset_constraints(records: Sequence[dict[str, object]]) -> dict[str, object]:
    return {
        "channel_marker_ids": _channel_marker_constraint(records),
        "pixel_size_um": _pixel_size_constraint(records),
        "foreground_class": _foreground_class_constraint(records),
    }


def _channel_marker_constraint(records: Sequence[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"status": "blocked", "reason": "no accepted packages"}
    baseline = records[0]["channel_marker_ids"]
    assert isinstance(baseline, tuple)
    if not baseline:
        return {
            "status": "blocked",
            "reason": "channel marker_ids are missing",
            "blocked_image_keys": [str(record["image_key"]) for record in records],
        }
    unexportable_records = [
        record
        for record in records
        if record["unexportable_channel_marker_ids"]
    ]
    if unexportable_records:
        blocked_image_keys = [
            str(record["image_key"]) for record in unexportable_records
        ]
        blocked_marker_ids = sorted(
            {
                str(marker_id)
                for record in unexportable_records
                for marker_id in record["unexportable_channel_marker_ids"]
            }
        )
        return {
            "status": "blocked",
            "value": list(baseline),
            "reason": "channel marker_ids include unregistered or non-bindable markers",
            "blocked_image_keys": blocked_image_keys,
            "blocked_marker_ids": blocked_marker_ids,
        }
    blocked = [
        str(record["image_key"])
        for record in records
        if record["channel_marker_ids"] != baseline
    ]
    payload: dict[str, object] = {"status": "ok", "value": list(baseline)}
    if blocked:
        payload["status"] = "blocked"
        payload["blocked_image_keys"] = blocked
    return payload


def _pixel_size_constraint(records: Sequence[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"status": "blocked", "reason": "no accepted packages"}
    baseline = float(records[0]["pixel_size_um"])
    blocked = [
        str(record["image_key"])
        for record in records
        if not np.isclose(
            float(record["pixel_size_um"]),
            baseline,
            rtol=_PIXEL_SIZE_RTOL,
            atol=_PIXEL_SIZE_ATOL,
        )
    ]
    payload: dict[str, object] = {"status": "ok", "value": baseline}
    if blocked:
        payload["status"] = "blocked"
        payload["blocked_image_keys"] = blocked
    return payload


def _foreground_class_constraint(records: Sequence[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"status": "blocked", "reason": "no accepted packages"}
    baseline = records[0]["foreground_class"]
    blocked = [
        str(record["image_key"])
        for record in records
        if record["foreground_class"] is None or record["foreground_class"] != baseline
    ]
    payload: dict[str, object] = {"status": "ok", "value": baseline}
    if baseline is None:
        payload["status"] = "blocked"
        payload["reason"] = f"unsupported mask_schema {records[0]['mask_schema']!r}"
    if blocked:
        payload["status"] = "blocked"
        payload["blocked_image_keys"] = blocked
    return payload


def _target_readiness(
    records: Sequence[dict[str, object]],
    *,
    target: str,
) -> dict[str, object]:
    ready: list[str] = []
    blocked: list[dict[str, object]] = []
    deferred: list[dict[str, object]] = []
    candidate_records: list[dict[str, object]] = []
    base_blockers: dict[str, list[str]] = {}
    for record in records:
        image_key = str(record["image_key"])
        reasons = _target_blockers(record, target=target)
        if reasons:
            base_blockers[image_key] = reasons
        else:
            candidate_records.append(record)
    constraints = _dataset_constraints(candidate_records)
    constraint_blockers = _constraint_blockers_by_image_key(
        constraints,
        target=target,
    )
    blocked_by_image_key = {
        image_key: list(reasons) for image_key, reasons in base_blockers.items()
    }
    for image_key, reasons in constraint_blockers.items():
        blocked_by_image_key.setdefault(image_key, []).extend(reasons)
    materializable_candidates = [
        record
        for record in candidate_records
        if str(record["image_key"]) not in blocked_by_image_key
    ]
    materializable_group = _materializable_group(
        materializable_candidates,
        target=target,
    )
    materializable_group_ids = {
        str(record["image_key"]) for record in materializable_group
    }
    materializable_group_key = (
        _uniformity_key(materializable_group[0]) if materializable_group else None
    )
    materializable_group_path = (
        _record_materializable_path(materializable_group[0], target=target)
        if materializable_group
        else _fallback_materializable_path(candidate_records, target=target)
    )
    for record in records:
        image_key = str(record["image_key"])
        sample_id = str(record["sample_id"])
        reasons = list(blocked_by_image_key.get(image_key, ()))
        if reasons:
            blocked.append({"image_key": image_key, "sample_id": sample_id, "reasons": reasons})
        elif image_key not in materializable_group_ids:
            record_path = _record_materializable_path(record, target=target)
            deferred_entry = {
                "image_key": image_key,
                "sample_id": sample_id,
                "reasons": _uniformity_deferred_reasons(
                    record,
                    materializable_group_key=materializable_group_key,
                    materializable_group_path=materializable_group_path,
                    target=target,
                ),
                "uniformity_key": _uniformity_key(record),
            }
            if record_path != materializable_group_path:
                deferred_entry["materializable_path"] = record_path
            deferred.append(
                deferred_entry
            )
        else:
            ready.append(image_key)
    return {
        "materializable_path": materializable_group_path,
        "materializable_group_key": materializable_group_key,
        "ready_image_keys": ready,
        "deferred": deferred,
        "blocked": blocked,
    }


def _materializable_group(
    records: Sequence[dict[str, object]],
    *,
    target: str,
) -> tuple[dict[str, object], ...]:
    groups: list[list[dict[str, object]]] = []
    for record in records:
        for group in groups:
            if _same_materializable_group(record, group[0], target=target):
                group.append(record)
                break
        else:
            groups.append([record])
    if not groups:
        return ()
    return tuple(max(groups, key=len))


def _same_materializable_group(
    left: dict[str, object],
    right: dict[str, object],
    *,
    target: str,
) -> bool:
    return (
        _record_materializable_path(left, target=target)
        == _record_materializable_path(right, target=target)
        and _same_uniformity_group(left, right)
    )


def _same_uniformity_group(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    left_marker_ids, left_pixel_size = _uniformity_key_tuple(left)
    right_marker_ids, right_pixel_size = _uniformity_key_tuple(right)
    return left_marker_ids == right_marker_ids and bool(
        np.isclose(
            left_pixel_size,
            right_pixel_size,
            rtol=_PIXEL_SIZE_RTOL,
            atol=_PIXEL_SIZE_ATOL,
        )
    )


def _fallback_materializable_path(
    records: Sequence[dict[str, object]],
    *,
    target: str,
) -> str:
    paths = {
        _record_materializable_path(record, target=target)
        for record in records
    }
    paths.discard("unavailable")
    if len(paths) == 1:
        return next(iter(paths))
    return "unavailable"


def _uniformity_key_tuple(record: dict[str, object]) -> tuple[tuple[str, ...], float]:
    marker_ids = tuple(str(marker_id) for marker_id in record["channel_marker_ids"])
    return (marker_ids, float(record["pixel_size_um"]))


def _uniformity_key(record: dict[str, object]) -> dict[str, object]:
    marker_ids, pixel_size_um = _uniformity_key_tuple(record)
    return {
        "channel_marker_ids": list(marker_ids),
        "pixel_size_um": pixel_size_um,
    }


def _uniformity_deferred_reasons(
    record: dict[str, object],
    *,
    materializable_group_key: dict[str, object] | None,
    materializable_group_path: str,
    target: str,
) -> list[str]:
    if materializable_group_key is None:
        return ["no materializable uniform group"]
    reasons: list[str] = []
    path = _record_materializable_path(record, target=target)
    if path != materializable_group_path:
        reasons.append(
            f"materializable_path {path} differs from materializable group"
        )
    key = _uniformity_key(record)
    if key["channel_marker_ids"] != materializable_group_key["channel_marker_ids"]:
        reasons.append("channel_marker_ids differ from materializable group")
    if not np.isclose(
        float(key["pixel_size_um"]),
        float(materializable_group_key["pixel_size_um"]),
        rtol=_PIXEL_SIZE_RTOL,
        atol=_PIXEL_SIZE_ATOL,
    ):
        reasons.append("pixel_size_um differs from materializable group")
    return reasons or ["uniformity key differs from materializable group"]


def _record_materializable_path(record: dict[str, object], *, target: str) -> str:
    # nnU-Net export trains a target from the package's primary mask only, so a
    # target is materializable exactly when that mask's foreground class is it.
    if target in {"cilium", "nucleus"} and record["foreground_class"] == target:
        return "primary-mask"
    return "unavailable"


def _target_blockers(record: dict[str, object], *, target: str) -> list[str]:
    package = record["package"]
    status = package.annotation_status
    status_field = f"{target}_mask"
    reasons: list[str] = []
    if status is None:
        reasons.append("annotation_status is missing")
    else:
        value = getattr(status, status_field)
        if value != "complete":
            reasons.append(f"annotation_status.{status_field} is {value}")
    reasons.extend(record["verdict"].eligibility_reasons())
    if target in {"cilium", "nucleus"}:
        # The nucleus target needs a nucleus-semantic-binary primary mask. A
        # nucleus companion on a cilium-instance package is not a nnU-Net
        # target: nothing converts it into one.
        foreground_class = record["foreground_class"]
        if foreground_class != target:
            reasons.append(
                f"mask_schema {record['mask_schema']!r} maps to "
                f"foreground class {foreground_class!r}, expected {target!r}"
            )
    else:
        reasons.append(
            f"unsupported training target {target!r}"
        )
    return reasons


def _constraint_blockers_by_image_key(
    constraints: dict[str, object],
    *,
    target: str,
) -> dict[str, list[str]]:
    applicable_constraints = ("channel_marker_ids", "pixel_size_um")
    if target == "cilium":
        applicable_constraints = (*applicable_constraints, "foreground_class")
    blockers: dict[str, list[str]] = {}
    for name, payload in constraints.items():
        if name not in applicable_constraints:
            continue
        if not isinstance(payload, dict):
            continue
        reason = payload.get("reason")
        if not isinstance(reason, str):
            continue
        for image_key in payload.get("blocked_image_keys", ()):
            blockers.setdefault(str(image_key), []).append(f"{name}: {reason}")
    return blockers


def _batch_metadata_report(manifest: DatasetManifest) -> dict[str, object]:
    report: dict[str, object] = {}
    for field in _BATCH_METADATA_FIELDS:
        missing = [
            entry.image_key
            for entry in manifest.entries
            if getattr(entry, field) is None
        ]
        if missing:
            report[field] = {"status": "missing", "missing_image_keys": missing}
        else:
            values = sorted({str(getattr(entry, field)) for entry in manifest.entries})
            report[field] = {"status": "ok", "values": values}
    return report
