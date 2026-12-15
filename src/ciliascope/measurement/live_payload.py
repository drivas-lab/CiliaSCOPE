"""Build an in-memory ``SamplePayload`` from live editing arrays without writing to
disk.

Produces an unfinalized payload (``root_dir=None``, ``stored_package=None``, so
centerline write-back is skipped) whose ``source_fingerprint`` hashes the image bytes
in a domain separate from persisted-file fingerprints.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from ciliascope import provenance_version
from ciliascope.contracts.annotation_status import derive_annotation_status
from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.provenance import MetadataSource, PixelSizeSource
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    MaskEntry,
    ParentLink,
    SamplePackage,
)
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.data.labels import foreground_labels
from ciliascope.data.validation import validate_mask, validate_sample_image
from ciliascope.hashing import hash_sample_array
from ciliascope.io.package.source_fingerprints import source_fingerprint_for_bytes

__all__ = ["build_live_measurement_payload"]


def build_live_measurement_payload(
    *,
    image: np.ndarray,
    cilium_instance_mask: np.ndarray,
    nucleus_mask: np.ndarray | None,
    pixel_size_um: float,
    pixel_size_um_source: PixelSizeSource,
    sample_id: str,
    sample_id_source: MetadataSource,
    annotator: str | None,
    annotator_source: MetadataSource | None,
    slide_id: str | None,
    slide_id_source: MetadataSource | None,
    channels: SampleChannels | None = None,
    pixel_size_um_cross_checked_sources: tuple[str, ...] = (),
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None,
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
    basal_body_annotations: Iterable[BasalBodyAnnotation] = (),
    parent_links: Iterable[ParentLink] = (),
) -> SamplePayload:
    """Validate live ``(C, Y, X)`` image and ``(Y, X)`` masks and return an in-memory
    ``SamplePayload``. Applies package-writer array validation and SHA-256 hashing.
    ``pixel_size_um`` is in µm/px. Drops basal-body annotations for erased cilia and
    parent links referencing erased cilia or nuclei (keeping orphan calls for live
    cilia). Raises ``ValueError`` if ``image`` is not 3-D, array validation fails, or
    a declared channel index is out of bounds.
    """

    image_array = np.asarray(image)
    if image_array.ndim != 3:
        raise ValueError(f"expected image shape (C, Y, X), got {image_array.shape}")
    validated_image = validate_sample_image(
        image_array,
        expected_channels=int(image_array.shape[0]),
    )
    image_shape_hw = tuple(validated_image.shape[-2:])

    mask = np.asarray(cilium_instance_mask)
    validate_mask(
        mask,
        valid_labels=set(np.unique(mask).tolist()),
        image_shape_hw=image_shape_hw,
    )

    companion_arrays: dict[str, np.ndarray] = {}
    companion_entries: dict[str, MaskEntry] = {}
    if nucleus_mask is not None:
        nucleus_array = np.asarray(nucleus_mask)
        validate_mask(
            nucleus_array,
            valid_labels=set(np.unique(nucleus_array).tolist()),
            image_shape_hw=image_shape_hw,
        )
        companion_arrays["nucleus"] = nucleus_array
        companion_entries["nucleus"] = MaskEntry(
            role="nucleus",
            schema_id="nucleus-instance",
            sha256=hash_sample_array(nucleus_array),
            payload_name="nucleus",
        )

    cilium_labels = foreground_labels(mask)
    # A basal-body record orients the cilium it names. One whose cilium has
    # been erased from the mask since it was placed has nothing to orient.
    present = set(int(label) for label in cilium_labels)
    basal_records = tuple(
        record for record in basal_body_annotations if int(record.cilium_id) in present
    )
    # Likewise a link whose cilium, or whose parent nucleus, has been erased
    # names nothing on the canvas. A link with no parent (an orphan call)
    # stands while its cilium does.
    nucleus_labels = (
        set(int(label) for label in foreground_labels(companion_arrays["nucleus"]))
        if "nucleus" in companion_arrays
        else set()
    )
    links = tuple(
        link
        for link in parent_links
        if int(link.cilium_id) in present
        and (link.parent_nucleus_id is None or int(link.parent_nucleus_id) in nucleus_labels)
    )
    channels = channels if channels is not None else SampleChannels()
    plane_count = int(validated_image.shape[0])
    for assignment in channels:
        if not 0 <= int(assignment.index) < plane_count:
            raise ValueError(
                f"channel assignment index {assignment.index} for marker "
                f"{assignment.marker_id!r} is outside the {plane_count}-plane image"
            )
    annotation_status = derive_annotation_status(
        cilium_labels=cilium_labels,
        cilium_ids=cilium_labels,
        companion_masks=companion_arrays,
        parent_links=links,
        basal_body_annotations=basal_records,
    )

    # The source of a live measurement is the image bytes themselves, not a
    # file on disk. Fingerprint those bytes so the measured pixels are
    # traceable, domain-separated from the disk-path fingerprints a written
    # package records.
    source_fingerprint = source_fingerprint_for_bytes(
        {"image": np.ascontiguousarray(validated_image).tobytes()},
        fov_identity=sample_id,
    )

    package = SamplePackage(
        sample_id=sample_id,
        payload_path=Path("sample.zarr"),
        pixel_size_um=float(pixel_size_um),
        pixel_size_um_source=pixel_size_um_source,
        sample_id_source=sample_id_source,
        annotator=annotator,
        annotator_source=annotator_source,
        slide_id=slide_id,
        slide_id_source=slide_id_source,
        image_sha256=hash_sample_array(validated_image),
        mask_sha256=hash_sample_array(mask),
        source_fingerprint=source_fingerprint,
        plugin_version=provenance_version,
        mask_schema="cilium-instance",
        companion_masks=companion_entries,
        annotation_status=annotation_status,
        channels=channels,
        basal_body_annotations=basal_records,
        parent_links=links,
        root_dir=None,
        pixel_size_um_cross_checked_sources=tuple(pixel_size_um_cross_checked_sources),
        pixel_size_um_cross_checked_stated_um_per_px=dict(
            pixel_size_um_cross_checked_stated_um_per_px or {}
        ),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        ),
        pixel_size_um_stated_by_channel=dict(pixel_size_um_stated_by_channel or {}),
    )

    return SamplePayload(
        package=package,
        image=validated_image,
        mask=mask,
        companion_masks=companion_arrays,
        stored_package=None,
    )
