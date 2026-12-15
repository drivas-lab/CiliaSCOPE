"""Helpers for assembling dataset manifests from sample packages."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.sample_catalog import (
    NAMED_BY_IMAGE_KEY,
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.contracts.training_datasets import SampleMetadataCatalog
from ciliascope.io.package.image_key import image_key_of
from ciliascope.io.package.reader import load_sample_payload

_ANNOTATION_STATUS_FIELDS = (
    "cilium_mask",
    "nucleus_mask",
    "parent_nucleus_links",
    "basal_bodies",
)


@dataclass(frozen=True)
class AnnotationStatusReport:
    """Annotation completion summary across sample packages.

    Attributes
    ----------
    sample_count : int
        Total number of packages.
    missing_status_sample_ids : tuple[str, ...]
        Sorted sample ids without annotation status.
    incomplete_sample_ids_by_layer : dict[str, tuple[str, ...]]
        Sorted sample ids explicitly marked incomplete, by layer.
    """

    sample_count: int
    missing_status_sample_ids: tuple[str, ...]
    incomplete_sample_ids_by_layer: dict[str, tuple[str, ...]]

    def format_text(self) -> str:
        """Format counts of missing status and each incomplete annotation layer against
        ``sample_count``.
        """
        parts = [
            f"missing status {len(self.missing_status_sample_ids)}/{self.sample_count}"
        ]
        for layer in _ANNOTATION_STATUS_FIELDS:
            sample_ids = self.incomplete_sample_ids_by_layer[layer]
            parts.append(f"{layer} incomplete {len(sample_ids)}/{self.sample_count}")
        return "Annotation status: " + ", ".join(parts)


def assemble_dataset_manifest(
    *,
    dataset_root: str | Path,
    dataset_id: str,
    sample_dirs: list[str | Path],
    sample_metadata_path: str | Path | None = None,
    summary_sink: Callable[[str], None] | None = None,
    verified_reads: Mapping[Path, VerifiedPackageRead] | None = None,
) -> DatasetManifest:
    """Verify packages in directory-name order, write ``dataset_root/dataset.yaml``
    named by image key, and optionally emit summaries to ``summary_sink``.

    Reuses ``verified_reads`` when supplied, records same-anchor paths relative to
    ``dataset_root`` and cross-drive/UNC paths absolute, and raises ``ValueError`` on
    duplicate images or catalog rows naming unknown or shared ``sample_id`` values.
    """

    dataset_root = Path(dataset_root).expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)

    metadata_by_sample_id: dict[str, object] = {}
    if sample_metadata_path is not None:
        metadata_catalog = SampleMetadataCatalog.read_yaml(sample_metadata_path)
        metadata_by_sample_id = {
            entry.sample_id: entry for entry in metadata_catalog.entries
        }

    entries = []
    matched_sample_ids: list[str] = []
    packages: list[SamplePackage] = []
    reads_by_dir = {
        Path(path).expanduser().resolve(): read
        for path, read in (verified_reads or {}).items()
    }
    resolved_sample_dirs = [
        Path(path).expanduser().resolve() for path in sample_dirs
    ]
    for sample_dir in sorted(resolved_sample_dirs, key=lambda path: path.name):
        read = reads_by_dir.get(sample_dir) or read_package_for_manifest(sample_dir)
        package = read.package
        packages.append(package)
        metadata = metadata_by_sample_id.get(package.sample_id)
        if metadata is not None:
            matched_sample_ids.append(package.sample_id)
        entries.append(
            DatasetEntry.from_sample_package(
                package,
                package_dir=_path_relative_to_dataset(sample_dir, dataset_root),
                payload_fingerprint=read.payload_fingerprint,
                metadata=metadata,
                image_key=read.image_key,
            )
        )

    shared = sorted(
        {sample_id for sample_id in matched_sample_ids if matched_sample_ids.count(sample_id) > 1}
    )
    if shared:
        raise ValueError(
            "sample metadata catalog rows are matched by sample id, and several packages "
            f"share the sample id(s) {', '.join(shared)}; a row cannot say which image it "
            "describes"
        )
    unknown = sorted(set(metadata_by_sample_id) - set(matched_sample_ids))
    if unknown:
        raise ValueError(
            "sample metadata catalog contains entries for unknown sample_id(s): "
            f"{', '.join(unknown)}"
        )

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        entries=entries,
        named_by=NAMED_BY_IMAGE_KEY,
        root_dir=dataset_root,
    )
    manifest.write_yaml(dataset_root / "dataset.yaml")
    if summary_sink is not None:
        summary_sink(_format_coverage_line(manifest))
        summary_sink(annotation_status_report_for_packages(packages).format_text())
    return manifest


@dataclass(frozen=True)
class VerifiedPackageRead:
    """A package as one verified read of its arrays found it.

    Attributes
    ----------
    package : SamplePackage
        Metadata from the verified read.
    payload_fingerprint : str
        Fingerprint of the verified array hashes, as in
        :func:`~ciliascope.io.package.reader.current_payload_fingerprint`.
    image_key : str
        Key of the decoded image.
    """

    package: SamplePackage
    payload_fingerprint: str
    image_key: str


def read_package_for_manifest(sample_dir: str | Path) -> VerifiedPackageRead:
    """Load ``sample_dir`` with per-array hash verification and return its package,
    recorded ``payload_fingerprint``, and decoded ``image_key``.
    """

    payload = load_sample_payload(sample_dir)
    as_recorded = payload.stored_package or payload.package
    return VerifiedPackageRead(
        package=payload.package,
        payload_fingerprint=as_recorded.payload_fingerprint,
        image_key=image_key_of(payload.image),
    )


def _path_relative_to_dataset(path: PurePath, dataset_root: PurePath) -> PurePath:
    """Return ``path`` relative to ``dataset_root`` when anchors match, or ``path``
    unchanged across drives or UNC shares.
    """

    if path.anchor != dataset_root.anchor:
        return path
    return Path(os.path.relpath(path, dataset_root))


def annotation_status_report_for_packages(
    packages: list[SamplePackage],
) -> AnnotationStatusReport:
    """Count packages missing ``annotation_status`` separately from those marked
    ``"incomplete"`` per layer, with sorted ``sample_id`` tuples.
    """
    incomplete: dict[str, list[str]] = {
        field: [] for field in _ANNOTATION_STATUS_FIELDS
    }
    missing_status: list[str] = []
    for package in packages:
        status = package.annotation_status
        if status is None:
            missing_status.append(package.sample_id)
            continue
        for field in _ANNOTATION_STATUS_FIELDS:
            if getattr(status, field) == "incomplete":
                incomplete[field].append(package.sample_id)
    return AnnotationStatusReport(
        sample_count=len(packages),
        missing_status_sample_ids=tuple(sorted(missing_status)),
        incomplete_sample_ids_by_layer={
            field: tuple(sorted(sample_ids))
            for field, sample_ids in incomplete.items()
        },
    )


def _format_coverage_line(manifest: DatasetManifest) -> str:
    total = len(manifest.entries)
    counts = {"microscope": 0, "protocol": 0, "cell_line": 0}
    for entry in manifest.entries:
        if entry.microscope is not None:
            counts["microscope"] += 1
        if entry.protocol is not None:
            counts["protocol"] += 1
        if entry.cell_line is not None:
            counts["cell_line"] += 1
    parts = [
        f"{name} {counts[name]}/{total}" for name in ("microscope", "protocol", "cell_line")
    ]
    return "Batch metadata coverage: " + ", ".join(parts)
