"""Cellpose-SAM nucleus fine-tuning data from annotated packages.

Each case pairs a nuclear stain plane with the confirmed instance mask.
The cohort manifest carries calibration and grouping provenance for
cross-validation.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile

from ciliascope.data.labels import label_ids
from ciliascope.data.pixel_identity import plane_sha256
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.datasets.cohort_grouping import (
    cohort_grouping_for_folder,
    require_cohort_groups,
)
from ciliascope.contracts.sample_catalog import NAMED_BY_IMAGE_KEY, NAMED_BY_SAMPLE_ID
from ciliascope.io.package.image_key import image_key_of, package_image_key
from ciliascope.io.package.reader import load_sample_package, load_sample_payload

_NUCLEUS_INSTANCE_SCHEMA = "nucleus-instance"
_MANIFEST_NAME = "cohort_manifest.yaml"
_IMAGES_SUBDIR = "images"
COHORT_GROUP_FIELD = "cohort_group"


def cohort_group_required(group_field: str | None) -> bool:
    """Return ``True`` only when ``group_field == "cohort_group"``."""

    return group_field == COHORT_GROUP_FIELD


def check_export_inputs(
    package_dirs: Iterable[str | Path],
    *,
    group_field: str | None,
    dapi_planes_supplied: bool = False,
    nucleus_marker_by_case: Mapping[str, str] | None = None,
    named_by: str = NAMED_BY_IMAGE_KEY,
) -> None:
    """Preflight ``package_dirs`` for nucleus companion schema, complete annotation,
    nuclear stain channel, and required cohort keys.

    Skips stain lookup when ``dapi_planes_supplied`` is true. Reads images only when
    ``nucleus_marker_by_case`` is given in ``NAMED_BY_IMAGE_KEY`` mode. Fails
    immediately on unknown ``named_by`` or missing marker-map entries, and collects
    per-package errors before checking cohort keys.
    """

    if named_by not in (NAMED_BY_IMAGE_KEY, NAMED_BY_SAMPLE_ID):
        raise ValueError(f"unknown sample identity {named_by!r}")
    failures: list[str] = []
    sample_ids: list[str] = []
    for package_dir in package_dirs:
        package = load_sample_package(package_dir)
        sample_ids.append(package.sample_id)
        name = (package_image_key(package_dir)
                if nucleus_marker_by_case is not None and named_by == NAMED_BY_IMAGE_KEY
                else package.sample_id)
        marker = _nucleus_marker(name, nucleus_marker_by_case)
        rules = [nucleus_companion_schema, require_nucleus_annotation_complete]
        if not dapi_planes_supplied:
            rules.append(lambda package, marker=marker: dapi_channel_index(package, marker))
        for rule in rules:
            try:
                rule(package)
            except ValueError as error:
                failures.append(f"  {package.sample_id}: {error}")
    if failures:
        raise ValueError(
            f"{len(failures)} package(s) cannot be exported for nucleus "
            "fine-tuning:\n" + "\n".join(failures)
        )
    if cohort_group_required(group_field):
        require_cohort_groups(sample_ids)


@dataclass(frozen=True)
class CpsamNucleusSample:
    """Identify an exported image and nucleus mask by relative paths and digests. Record
    calibration, nucleus count, annotator and stain. Optional grouping metadata stays
    unset when unavailable.
    """

    sample_id: str
    case_id: str
    image_key: str
    image_file: str
    mask_file: str
    image_sha256: str
    mask_sha256: str
    pixel_size_um: float
    n_nuclei: int
    # Absent (``None``) only for an export whose study does not hold out by
    # cohort and whose sample id yields no key under the active recipes.
    cohort_group: str | None
    cohort_group_source: str | None
    microscope: str | None
    microscope_source: str | None
    operator: str | None
    operator_source: str | None
    # Packages retain the annotator name but cannot attest how it was assigned.
    annotator: str
    # The marker the nucleus plane was read from, and that plane's pixel digest
    # as the package stores it, which name the image in a model's lineage.
    nucleus_marker: str = "dapi"
    plane_sha256: str | None = None


@dataclass(frozen=True)
class CpsamNucleusDataset:
    """Cellpose-SAM training files and dataset identity.

    Attributes
    ----------
    dataset_id : str
        Dataset name.
    samples : tuple[CpsamNucleusSample, ...]
        Exported samples sorted by case id.
    images_dir : Path
        Directory holding paired images and instance masks.
    manifest_path : Path
        Path to the cohort manifest.
    dataset_fingerprint : str
        SHA-256 over case ids and image and mask file digests in sample order.
    """
    dataset_id: str
    samples: tuple[CpsamNucleusSample, ...]
    images_dir: Path
    manifest_path: Path
    dataset_fingerprint: str


def dapi_plane_from_payload(payload: SamplePayload, marker: str = "dapi") -> np.ndarray:
    """Return the native-resolution 2-D plane for the unique channel matching ``marker``
    (default ``"dapi"``), raising ``ValueError`` if zero or multiple match.
    """

    return np.asarray(payload.image[dapi_channel_index(payload.package, marker)])


def dapi_channel_index(package: SamplePackage, marker: str = "dapi") -> int:
    """Return the channel index for the unique channel matching ``marker`` (default
    ``"dapi"``) from metadata, raising ``ValueError`` if zero or multiple match.
    """

    channels = package.channels.for_marker(marker)
    if len(channels) != 1:
        raise ValueError(f"expected exactly one {marker!r} channel, found {len(channels)}")
    return channels[0].index


def require_nucleus_annotation_complete(package: SamplePackage) -> None:
    """Raise ``ValueError`` unless ``package.annotation_status.nucleus_mask ==
    "complete"``, preventing unannotated nuclei from training as background.
    """

    status = package.annotation_status
    value = None if status is None else status.nucleus_mask
    if value != "complete":
        raise ValueError(f"annotation_status.nucleus_mask is {value!r}, not complete")


def _nucleus_marker(case_id: str, nucleus_marker_by_case: Mapping[str, str] | None) -> str:
    if nucleus_marker_by_case is None:
        return "dapi"
    try:
        return nucleus_marker_by_case[case_id]
    except KeyError:
        raise ValueError(f"no nucleus marker named for case {case_id!r}") from None


def nucleus_instance_mask_from_payload(payload: SamplePayload) -> np.ndarray:
    """Return the ``nucleus`` companion instance mask from ``payload``, raising
    ``ValueError`` if absent or not ``nucleus-instance``.
    """

    nucleus_companion_schema(payload.package)
    mask = payload.companion_masks.get("nucleus")
    if mask is None:
        raise ValueError("package has no nucleus companion mask to train on")
    return np.asarray(mask)


def nucleus_companion_schema(package: SamplePackage) -> str:
    """Verify from metadata alone that the ``nucleus`` companion has schema
    ``nucleus-instance`` and return it, raising ``ValueError`` otherwise.
    """

    entry = package.companion_masks.get("nucleus")
    if entry is None:
        raise ValueError("package has no nucleus companion mask to train on")
    schema_id = getattr(entry, "schema_id", None)
    if schema_id != _NUCLEUS_INSTANCE_SCHEMA:
        raise ValueError(
            "nucleus companion is not an instance mask "
            f"(schema {schema_id!r}); cannot recover nucleus instances"
        )
    return schema_id


def export_cpsam_nucleus_dataset(
    package_dirs: Iterable[str | Path],
    output_dir: str | Path,
    *,
    dataset_id: str,
    default_microscope: str | None,
    default_microscope_source: str | None,
    dapi_planes_by_sample: Mapping[str, np.ndarray] | None = None,
    group_field: str | None = COHORT_GROUP_FIELD,
    nucleus_marker_by_case: Mapping[str, str] | None = None,
    named_by: str = NAMED_BY_IMAGE_KEY,
) -> CpsamNucleusDataset:
    """Export native-resolution TIFF pairs with int32 labels, calibration and SHA-256
    fingerprints in cohort_manifest.yaml. Check cohort keys before writing. A later
    failure can leave earlier TIFFs on disk.
    """

    if named_by not in (NAMED_BY_IMAGE_KEY, NAMED_BY_SAMPLE_ID):
        raise ValueError(f"unknown sample identity {named_by!r}")
    output_dir = Path(output_dir)
    require_cohort_group = cohort_group_required(group_field)
    images_dir = output_dir / _IMAGES_SUBDIR
    images_dir.mkdir(parents=True, exist_ok=True)

    samples: list[CpsamNucleusSample] = []
    used_stems: set[str] = set()
    seen_image_keys: set[str] = set()
    package_dirs = list(package_dirs)
    if require_cohort_group:
        require_cohort_groups(load_sample_package(package_dir).sample_id for package_dir in package_dirs)
    # One package's image and masks at a time: a corpus of ~200 full fields
    # held together is over 10 GB.
    for package_dir in package_dirs:
        payload = load_sample_payload(package_dir)
        image_key = image_key_of(payload.image)
        case_id = image_key if named_by == NAMED_BY_IMAGE_KEY else payload.package.sample_id
        if named_by == NAMED_BY_IMAGE_KEY and image_key in seen_image_keys:
            raise ValueError(f"several packages hold the same image {image_key}")
        seen_image_keys.add(image_key)
        if (
            dapi_planes_by_sample is not None
            and case_id not in dapi_planes_by_sample
        ):
            raise ValueError(f"no frozen DAPI plane for sample {payload.package.sample_id!r}")
        nucleus_companion_schema(payload.package)
        require_nucleus_annotation_complete(payload.package)
        sample = _export_one(
            payload,
            images_dir,
            nucleus_marker=_nucleus_marker(case_id, nucleus_marker_by_case),
            case_id=case_id,
            image_key=image_key,
            used_stems=used_stems,
            default_microscope=default_microscope,
            default_microscope_source=default_microscope_source,
            require_cohort_group=require_cohort_group,
            dapi_override=(
                None
                if dapi_planes_by_sample is None
                else dapi_planes_by_sample.get(case_id)
            ),
        )
        samples.append(sample)

    samples.sort(key=lambda item: item.case_id)
    dataset_fingerprint = _dataset_fingerprint(samples)
    manifest_path = output_dir / _MANIFEST_NAME
    _write_manifest(
        manifest_path,
        dataset_id=dataset_id,
        samples=samples,
        dataset_fingerprint=dataset_fingerprint,
    )
    return CpsamNucleusDataset(
        dataset_id=dataset_id,
        samples=tuple(samples),
        images_dir=images_dir,
        manifest_path=manifest_path,
        dataset_fingerprint=dataset_fingerprint,
    )


def _export_one(
    payload: SamplePayload,
    images_dir: Path,
    *,
    used_stems: set[str],
    case_id: str,
    image_key: str,
    default_microscope: str | None,
    default_microscope_source: str | None,
    require_cohort_group: bool,
    dapi_override: np.ndarray | None = None,
    nucleus_marker: str = "dapi",
) -> CpsamNucleusSample:
    sample_id = payload.package.sample_id
    dapi = (
        dapi_plane_from_payload(payload, nucleus_marker)
        if dapi_override is None
        else np.asarray(dapi_override)
    )
    nucleus = nucleus_instance_mask_from_payload(payload)
    grouping = cohort_grouping_for_folder(
        sample_id,
        default_microscope=default_microscope,
        default_microscope_source=default_microscope_source,
        require_cohort_group=require_cohort_group,
    )

    stem = _safe_stem(case_id, used_stems)
    image_file = f"{stem}.tif"
    mask_file = f"{stem}_masks.tif"
    image_path = images_dir / image_file
    mask_path = images_dir / mask_file
    tifffile.imwrite(image_path, dapi)
    tifffile.imwrite(mask_path, _as_label_image(nucleus))

    return CpsamNucleusSample(
        sample_id=sample_id,
        case_id=case_id,
        image_key=image_key,
        image_file=image_file,
        mask_file=mask_file,
        image_sha256=sha256_of_file(image_path),
        mask_sha256=sha256_of_file(mask_path),
        pixel_size_um=float(payload.package.pixel_size_um),
        n_nuclei=len(label_ids(nucleus)),
        cohort_group=grouping.cohort_group,
        cohort_group_source=grouping.cohort_group_source,
        microscope=grouping.microscope,
        microscope_source=grouping.microscope_source,
        operator=grouping.operator,
        operator_source=grouping.operator_source,
        annotator=payload.package.annotator,
        nucleus_marker=nucleus_marker,
        plane_sha256=plane_sha256(dapi),
    )


def _as_label_image(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.dtype == np.int32:
        return array
    if array.max(initial=0) <= np.iinfo(np.int32).max:
        return array.astype(np.int32, copy=False)
    raise ValueError("nucleus instance labels exceed int32 range")


def _safe_stem(sample_id: str, used_stems: set[str]) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).replace(".", "_")
    if stem in used_stems:
        raise ValueError(
            f"sample id {sample_id!r} collides with another after filename "
            f"sanitization (stem {stem!r}); export needs unique file stems"
        )
    used_stems.add(stem)
    return stem


def _dataset_fingerprint(samples: list[CpsamNucleusSample]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample.case_id.encode("utf-8"))
        digest.update(sample.image_sha256.encode("utf-8"))
        digest.update(sample.mask_sha256.encode("utf-8"))
    return digest.hexdigest()


def _write_manifest(
    path: Path,
    *,
    dataset_id: str,
    samples: list[CpsamNucleusSample],
    dataset_fingerprint: str,
) -> None:
    payload = {
        "dataset_id": dataset_id,
        "channel": "dapi",
        "images_subdir": _IMAGES_SUBDIR,
        "mask_filter": "_masks",
        "n_samples": len(samples),
        "dataset_fingerprint": dataset_fingerprint,
        "pixel_size_note": (
            "pixel size is recorded per sample, not enforced uniform: "
            "Cellpose fine-tuning reads each image at native resolution"
        ),
        "samples": [asdict(sample) for sample in samples],
    }
    write_yaml(path, payload)
