"""Check dataset identity before training or scoring.

Manifest metadata can outlive a package edit or move. Read each package
again so the run identifies the data it actually receives.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.contracts.sample_catalog import (
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.io.package.reader import current_payload_fingerprint, load_sample_package
from ciliascope.io.package.image_key import image_key_of, package_image_key


def resolve_live_dataset_manifest(dataset_manifest: DatasetManifest) -> DatasetManifest:
    """Reload and verify each package in ``dataset_manifest`` and return a new manifest
    with refreshed payload fingerprints.

    Preserves ``dataset_id``, ``named_by``, and ``root_dir``. Raises ``ValueError``
    if any package disagrees with its manifest entry.
    """
    live_entries: list[DatasetEntry] = []
    for entry in dataset_manifest.entries:
        package = load_sample_package(entry.manifest_path)
        require_entry_matches_live_package(entry, package)
        live_entries.append(
            entry.with_payload_fingerprint(current_payload_fingerprint(entry.manifest_path))
        )
    return DatasetManifest(
        dataset_id=dataset_manifest.dataset_id,
        entries=live_entries,
        named_by=dataset_manifest.named_by,
        root_dir=dataset_manifest.root_dir,
    )


def require_entry_matches_live_package(entry: DatasetEntry, package, *, image=None) -> None:
    """Raise ``ValueError`` if a live package disagrees with ``entry`` on identity,
    paths, calibration, annotator, or mask schema. Checks ``pixel_size_um`` within
    ``1e-12`` µm/px, optional ``sample_fingerprint``, and optional ``image_key``
    (using ``image`` if given instead of reading disk). Deliberately ignores
    ``slide_id``.
    """
    expected_payload_path = Path(entry.package_dir) / package.payload_path
    checks = {
        "sample_id": (entry.sample_id, package.sample_id),
        "package_dir": (
            Path(entry.package_dir).resolve(),
            Path(package.root_dir).resolve(),
        ),
        "payload_path": (Path(entry.payload_path).resolve(), expected_payload_path.resolve()),
        "pixel_size_um_source": (entry.pixel_size_um_source, package.pixel_size_um_source),
        "annotator": (entry.annotator, package.annotator),
        "mask_schema": (entry.mask_schema, package.mask_schema),
    }
    # The row's slide is deliberately not compared: it is the split identity
    # the release's corrected layer assigns, which may replace the recorded
    # field, and the split validator checks that identity in its own terms.
    for field, (declared, live) in checks.items():
        if declared != live:
            raise ValueError(
                f"dataset manifest entry {entry.sample_id!r} does not match "
                f"live sample package field {field!r}: {declared!r} != {live!r}"
            )
    if abs(float(entry.pixel_size_um) - float(package.pixel_size_um)) > 1e-12:
        raise ValueError(
            f"dataset manifest entry {entry.sample_id!r} does not match live "
            "sample package field 'pixel_size_um': "
            f"{entry.pixel_size_um!r} != {package.pixel_size_um!r}"
        )
    if (
        entry.sample_fingerprint is not None
        and entry.sample_fingerprint != package.fingerprint()
    ):
        raise ValueError(
            f"dataset manifest entry {entry.sample_id!r} does not match live "
            "sample package field 'sample_fingerprint': "
            f"{entry.sample_fingerprint!r} != {package.fingerprint()!r}"
        )
    if entry.image_key is not None:
        live_key = package_image_key(entry.package_dir) if image is None else image_key_of(image)
        if entry.image_key != live_key:
            raise ValueError(
                f"dataset manifest entry {entry.sample_id!r} does not match live "
                f"sample package field 'image_key': {entry.image_key!r} != {live_key!r}"
            )
