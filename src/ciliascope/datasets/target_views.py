"""Derived training-target views from canonical sample packages."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath

import numpy as np

from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.contracts.serde import require_schema, fingerprint_payload
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.validators import (
    require_sha256,
    require_text,
    require_exact_keys,
)
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import (
    SamplePackage,
)
from ciliascope.contracts.sample_payload import SamplePayload

# Derived views recheck the records of a source already finalized in full.
from ciliascope.io.package.finalization_records import (
    validate_finalized_sample_package_records,
)
from ciliascope.io.package.reader import (
    load_sample_payload,
)
from ciliascope.io.package.writer import write_sample_package

CILIUM_INSTANCE_TO_SEMANTIC_DERIVATION_ID = "cilium-instance-to-cilium-semantic-binary"
NUCLEUS_OBJECTS_TO_SEMANTIC_DERIVATION_ID = (
    "nucleus-objects-to-nucleus-semantic-binary-v1"
)
DERIVED_TARGET_SOURCE_FINALIZATION_SCHEMA = "ciliascope-derived-target-source-v1"
COMPANION_DERIVED_TARGET_SCHEMA = "ciliascope-companion-derived-target-v1"
NUCLEUS_COMPANION_ROLE = "nucleus"
NUCLEUS_COMPANION_SCHEMA_ID = "nucleus-instance"


def derive_cilium_semantic_mask(instance_mask: np.ndarray) -> np.ndarray:
    """Convert a 2-D nonnegative cilium instance mask to a ``uint8`` binary mask (``1``
    for positive, ``0`` for background).

    Raises ``ValueError`` if not 2-D or if any label is negative.
    """

    mask = np.asarray(instance_mask)
    if mask.ndim != 2:
        raise ValueError(f"expected 2-D cilium instance mask, got shape {mask.shape}")
    if np.any(mask < 0):
        raise ValueError("cilium instance mask must not contain negative labels")
    return (mask > 0).astype(np.uint8)


def write_cilium_semantic_target_package(
    *,
    source_package_dir: str | Path,
    target_package_dir: str | Path,
) -> SamplePackage:
    """Derive a ``cilium-semantic-binary`` package into absent or empty
    ``target_package_dir`` from a canonical finalized ``cilium-instance`` source.

    Uses ``cilium_binary_training_mask`` when ``cilium_objects`` exist or thresholds
    ``payload.mask``, preserves calibration, markers, ``source_lab``, and provenance,
    and attaches ``derived_source_finalization``. Raises ``ValueError`` on invalid
    source, overlapping/non-empty target, or cross-drive relative path (after writing
    the target).
    """

    payload = load_sample_payload(source_package_dir)
    source = payload.package
    if source.root_dir is None:
        raise ValueError("source package must have root_dir when loaded from disk")
    target_package_dir = Path(target_package_dir)
    _require_disjoint_package_dirs(
        source_package_dir=source.root_dir,
        target_package_dir=target_package_dir,
    )
    if target_package_dir.exists() and any(target_package_dir.iterdir()):
        raise ValueError(f"target_package_dir must be empty, got {target_package_dir}")
    if source.mask_schema != "cilium-instance":
        raise ValueError(
            "cilium semantic targets require source mask_schema "
            f"'cilium-instance', got {source.mask_schema!r}"
        )
    if source.derived_from_sample_id is not None:
        raise ValueError(
            "cilium semantic targets must be derived from a canonical source "
            f"package, got already-derived sample {source.sample_id!r}"
        )
    source_finalization = validate_finalized_sample_package_records(source.root_dir)

    if source.cilium_objects:
        from ciliascope.training.objectives.target_masks import cilium_binary_training_mask

        semantic_mask = cilium_binary_training_mask(
            payload,
            method_id="cilium_semantic_target_view",
            sample_id=source.sample_id,
        ).astype(np.uint8, copy=False)
    else:
        semantic_mask = derive_cilium_semantic_mask(payload.mask)
    # Forward the source package's per-channel marker assignments
    # verbatim. Each ChannelAssignment already carries its
    # marker_id_source so the derived package and the canonical source
    # agree on provenance without the writer having to interpret it.
    target = write_sample_package(
        package_dir=target_package_dir,
        sample_id=source.sample_id,
        carried_marker_entries=source.marker_entries,
        # A derived training target comes from the same lab as its source, so
        # held-out evaluation by lab keeps the two on one side.
        source_lab=source.source_lab,
        image=payload.image,
        mask=semantic_mask,
        pixel_size_um=source.pixel_size_um,
        pixel_size_um_source=source.pixel_size_um_source,
        pixel_size_um_cross_checked_sources=source.pixel_size_um_cross_checked_sources,
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            source.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        ),
        pixel_size_um_cross_checked_stated_um_per_px=(
            source.pixel_size_um_cross_checked_stated_um_per_px
        ),
        pixel_size_um_stated_by_channel=source.pixel_size_um_stated_by_channel,
        annotator=source.annotator,
        slide_id=source.slide_id,
        sample_id_source=source.sample_id_source,
        sample_id_source_recipe_id=source.sample_id_source_recipe_id,
        annotator_source=source.annotator_source,
        annotator_source_recipe_id=source.annotator_source_recipe_id,
        slide_id_source=source.slide_id_source,
        slide_id_source_recipe_id=source.slide_id_source_recipe_id,
        metadata_slots=_derived_target_metadata_slots(source),
        source_fingerprint=source.source_fingerprint,
        plugin_version=source.plugin_version,
        mask_schema="cilium-semantic-binary",
        channels=source.channels,
        annotation_status_override=source.annotation_status,
        derived_from_sample_id=source.sample_id,
        derived_from_sample_fingerprint=source.fingerprint(),
        derivation_id=CILIUM_INSTANCE_TO_SEMANTIC_DERIVATION_ID,
    )
    _write_derived_source_finalization_block(
        target.root_dir,
        source=source,
        source_finalization=source_finalization,
        derivation_id=CILIUM_INSTANCE_TO_SEMANTIC_DERIVATION_ID,
    )
    return load_sample_payload(target.root_dir).package


def annotated_cilium_instances(payload: SamplePayload) -> np.ndarray:
    """Return the per-cilium instance label array directly or from the verified
    canonical source for semantic target views.

    Raises ``ValueError`` if the mask lacks instance identity and supported
    derivation or source verification fails.
    """

    package = payload.package
    if package.mask_schema == "cilium-instance":
        return np.asarray(payload.mask)
    if package.derivation_id == CILIUM_INSTANCE_TO_SEMANTIC_DERIVATION_ID:
        block = validate_derived_source_finalization_block(
            package.root_dir,
            expected_source_sample_id=str(package.derived_from_sample_id),
            expected_source_package_fingerprint=str(package.derived_from_sample_fingerprint),
            expected_derivation_id=CILIUM_INSTANCE_TO_SEMANTIC_DERIVATION_ID,
        )
        source_dir = (Path(package.root_dir) / str(block["source_package_dir"]).replace("\\", "/")).resolve()
        return np.asarray(load_sample_payload(source_dir).mask)
    raise ValueError(
        f"{package.sample_id}: a {package.mask_schema} mask does not record which pixels belong to which cilium"
    )


def _write_derived_source_finalization_block(
    target_package_dir: Path,
    *,
    source: SamplePackage,
    source_finalization: dict[str, object],
    derivation_id: str,
) -> None:
    block: dict[str, object] = {
        "schema": DERIVED_TARGET_SOURCE_FINALIZATION_SCHEMA,
        "source_sample_id": source.sample_id,
        "source_package_dir": os.path.relpath(source.root_dir, target_package_dir),
        "source_package_fingerprint": source.fingerprint(),
        "source_package_payload_fingerprint": str(
            source_finalization["package_payload_fingerprint"]
        ),
        "source_finalization_fingerprint": str(
            source_finalization["finalization_fingerprint"]
        ),
        "derivation_id": derivation_id,
    }
    block["fingerprint"] = fingerprint_payload(block)
    manifest_path = target_package_dir / "sample.yaml"
    manifest = read_package_manifest(manifest_path)
    manifest["derived_source_finalization"] = block
    write_yaml(manifest_path, manifest)


def _derived_target_metadata_slots(source: SamplePackage) -> dict[str, MetadataSlot]:
    return {
        "sample_id": MetadataSlot(
            source.sample_id,
            source.sample_id_source,
            source.sample_id_source_recipe_id,
        ),
        "pixel_size_um": MetadataSlot(
            source.pixel_size_um,
            source.pixel_size_um_source,
        ),
        "annotator": MetadataSlot(
            source.annotator,
            source.annotator_source,
            source.annotator_source_recipe_id,
        ),
        "slide_id": MetadataSlot(
            source.slide_id,
            source.slide_id_source,
            source.slide_id_source_recipe_id,
        ),
    }


def validate_derived_source_finalization_block(
    target_package_dir: str | Path,
    *,
    expected_source_sample_id: str,
    expected_source_package_fingerprint: str,
    expected_derivation_id: str,
) -> dict[str, object]:
    """Read and verify ``derived_source_finalization`` in
    ``target_package_dir/sample.yaml`` against expected ids, digests, and the live
    canonical finalized source.

    Rejects absolute or drive-qualified ``source_package_dir``, non-canonical
    sources, or any identity or fingerprint mismatch with ``ValueError``.
    """

    manifest_path = Path(target_package_dir) / "sample.yaml"
    manifest = read_package_manifest(manifest_path)
    return _validate_derived_source_finalization_payload(
        manifest, target_package_dir=Path(target_package_dir),
        expected_source_sample_id=expected_source_sample_id,
        expected_source_package_fingerprint=expected_source_package_fingerprint,
        expected_derivation_id=expected_derivation_id,
        source_loader=_load_finalized_derived_source,
    )


def _load_finalized_derived_source(source_dir: Path) -> tuple[SamplePayload, dict[str, object]]:
    source_dir = source_dir.resolve()
    source_finalization = validate_finalized_sample_package_records(source_dir)
    return load_sample_payload(source_dir), source_finalization


def _validate_derived_source_finalization_payload(
    manifest: Mapping[str, object], *, target_package_dir: Path,
    expected_source_sample_id: str,
    expected_source_package_fingerprint: str,
    expected_derivation_id: str,
    source_loader: Callable[[Path], tuple[SamplePayload, dict[str, object]]],
) -> dict[str, object]:
    """Validate a supplied manifest against an explicitly loaded finalized source."""
    manifest_path = Path(target_package_dir) / "sample.yaml"
    raw_block = manifest.get("derived_source_finalization")
    if not isinstance(raw_block, dict):
        raise ValueError(
            f"{manifest_path} is missing derived_source_finalization block"
        )
    block = dict(raw_block)
    require_exact_keys(block, required={
        "schema", "source_sample_id", "source_package_dir", "source_package_fingerprint",
        "source_package_payload_fingerprint", "source_finalization_fingerprint", "derivation_id", "fingerprint",
    }, field_name="derived_source_finalization")
    schema = require_text(block.get("schema"), "derived_source_finalization.schema")
    require_schema({"schema": schema}, DERIVED_TARGET_SOURCE_FINALIZATION_SCHEMA, source=f"{manifest_path}: derived_source_finalization")
    source_sample_id = require_text(
        block.get("source_sample_id"),
        "derived_source_finalization.source_sample_id",
    )
    if source_sample_id != expected_source_sample_id:
        raise ValueError(
            "derived_source_finalization source_sample_id mismatch: "
            f"expected {expected_source_sample_id!r}, got {source_sample_id!r}"
        )
    source_package_dir_text = require_text(
        block.get("source_package_dir"),
        "derived_source_finalization.source_package_dir",
    )
    source_package_dir = Path(source_package_dir_text.replace("\\", "/"))
    if source_package_dir.is_absolute() or PureWindowsPath(source_package_dir_text).drive:
        raise ValueError("derived_source_finalization.source_package_dir must be relative")
    source_package_fingerprint = require_text(
        block.get("source_package_fingerprint"),
        "derived_source_finalization.source_package_fingerprint",
    )
    if source_package_fingerprint != expected_source_package_fingerprint:
        raise ValueError(
            "derived_source_finalization source_package_fingerprint mismatch"
        )
    source_payload_fingerprint = require_text(
        block.get("source_package_payload_fingerprint"),
        "derived_source_finalization.source_package_payload_fingerprint",
    )
    require_sha256(source_payload_fingerprint, "source_package_payload_fingerprint")
    source_finalization_fingerprint = require_text(
        block.get("source_finalization_fingerprint"),
        "derived_source_finalization.source_finalization_fingerprint",
    )
    require_sha256(
        source_finalization_fingerprint,
        "source_finalization_fingerprint",
    )
    derivation_id = require_text(
        block.get("derivation_id"),
        "derived_source_finalization.derivation_id",
    )
    if derivation_id != expected_derivation_id:
        raise ValueError(
            "derived_source_finalization derivation_id mismatch: "
            f"expected {expected_derivation_id!r}, got {derivation_id!r}"
        )
    fingerprint = require_text(
        block.get("fingerprint"),
        "derived_source_finalization.fingerprint",
    )
    require_sha256(fingerprint, "derived_source_finalization.fingerprint")
    expected_block = dict(block)
    expected_block.pop("fingerprint", None)
    actual_fingerprint = fingerprint_payload(expected_block)
    if actual_fingerprint != fingerprint:
        raise ValueError("derived_source_finalization fingerprint mismatch")
    source_dir = Path(target_package_dir) / source_package_dir
    source_payload, source_finalization = source_loader(source_dir)
    source = source_payload.package
    if source.derived_from_sample_id is not None:
        raise ValueError("derived source must be a canonical finalized package")
    if source.sample_id != source_sample_id:
        raise ValueError(
            "derived_source_finalization source package sample_id mismatch: "
            f"expected {source_sample_id!r}, got {source.sample_id!r}"
        )
    actual_source_package_fingerprint = source.fingerprint()
    if actual_source_package_fingerprint != source_package_fingerprint:
        raise ValueError(
            "derived_source_finalization live source_package_fingerprint mismatch"
        )
    if (
        str(source_finalization["package_payload_fingerprint"])
        != source_payload_fingerprint
    ):
        raise ValueError(
            "derived_source_finalization live source package payload fingerprint mismatch"
        )
    if (
        str(source_finalization["finalization_fingerprint"])
        != source_finalization_fingerprint
    ):
        raise ValueError(
            "derived_source_finalization live source finalization fingerprint mismatch"
        )
    return block


def _require_disjoint_package_dirs(
    *,
    source_package_dir: Path,
    target_package_dir: Path,
) -> None:
    source = source_package_dir.resolve()
    target = target_package_dir.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError(
            "target_package_dir must not overlap source_package_dir "
            f"({target_package_dir} overlaps {source_package_dir})"
        )
