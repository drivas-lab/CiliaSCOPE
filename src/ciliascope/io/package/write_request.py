"""Structured request dataclass mirroring every keyword argument of
``write_sample_package`` so request-path writes preserve all provenance fields.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.nucleus_size_filter import NucleusSizeFilterRecord
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.provenance import (
    MetadataSource,
    PixelSizeSource,
)
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    CiliumObject,
    CiliumPolyline,
    DerivedMetadataEntry,
    ImportedPredictionSource,
    NucleusInstanceProvenance,
    NucleusObject,
    ObjectCardinality,
    ParentLink,
    ProducingModelIdentity,
    SampleAnnotationStatus,
    SamplePackage,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.knowledge.markers import MarkerLibraryEntry


@dataclass(frozen=True)
class SamplePackageWriteRequest:
    """Immutable keyword-argument bundle forwarded verbatim to
    :func:`~ciliascope.io.package.writer.write_sample_package`.
    """

    package_dir: str | Path
    sample_id: str
    image: np.ndarray
    mask: np.ndarray
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    annotator: str
    slide_id: str | None
    source_fingerprint: str
    plugin_version: str | None
    mask_schema: str
    sample_id_source: MetadataSource | None = None
    sample_id_source_recipe_id: str | None = None
    annotator_source: MetadataSource | None = None
    annotator_source_recipe_id: str | None = None
    slide_id_source: MetadataSource | None = None
    slide_id_source_recipe_id: str | None = None
    payload_path: str | Path = Path("sample.zarr")
    metadata_slots: Mapping[str, MetadataSlot] | None = None
    companion_masks: Mapping[str, tuple[np.ndarray, str]] | None = None
    parent_links: Iterable[ParentLink] | None = None
    cilium_polylines: Iterable[CiliumPolyline] | None = None
    cilium_objects: Iterable[CiliumObject] | None = None
    cilium_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None
    nucleus_objects: Iterable[NucleusObject] | None = None
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None
    basal_body_annotations: Iterable[BasalBodyAnnotation] | None = None
    channels: SampleChannels | None = None
    spec_overrides: SpecOverrides | None = None
    overlay_derived: bool = False
    overlay_source_planes: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    annotation_status_override: SampleAnnotationStatus | None = None
    prediction_source_model_ids: Mapping[str, str | None] | None = None
    prediction_source_model_identities: Mapping[str, ProducingModelIdentity] | None = None
    imported_prediction_sources: (
        Mapping[str, ImportedPredictionSource | Mapping[str, object]] | None
    ) = None
    nucleus_instance_provenance: Iterable[NucleusInstanceProvenance] | None = None
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    nucleus_size_filter: NucleusSizeFilterRecord | None = None
    derived_from_sample_id: str | None = None
    derived_from_sample_fingerprint: str | None = None
    derivation_id: str | None = None
    derived_metadata: Mapping[str, DerivedMetadataEntry] | None = None
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = ()
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] | None = None
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    object_cardinality: ObjectCardinality = "one_per_nucleus"
    # Marker definitions the package being saved again carried.
    carried_marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    # The lab the package being saved again names as its sender.
    source_lab: str | None = None


def write_sample_package_from_request(
    request: SamplePackageWriteRequest,
) -> SamplePackage:
    """Pass the request to ``write_sample_package`` without copying image or mask arrays."""
    from ciliascope.io.package.writer import write_sample_package

    return write_sample_package(
        **{field.name: getattr(request, field.name) for field in fields(request)}
    )


__all__ = [
    "SamplePackageWriteRequest",
    "write_sample_package_from_request",
]
