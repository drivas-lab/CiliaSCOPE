"""Build a package write request from a snapshot. The exporter handles hashing, disk
writes and finalization.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
from ciliascope.data.labels import foreground_labels
from ciliascope.instance_edit.prediction_import import (
    align_imported_prediction_mask,
)
from ciliascope.knowledge.markers import MarkerLibraryEntry

if TYPE_CHECKING:  # pragma: no cover -- typing only
    from ciliascope.contracts.channels import SampleChannels, SpecOverrides
    from ciliascope.contracts.provenance import PixelSizeSource
    from ciliascope.contracts.sample_package import (
        BasalBodyAnnotation,
        CiliumObject,
        CiliumPolyline,
        ImportedPredictionSource,
        NucleusInstanceProvenance,
        NucleusObject,
        ObjectCardinality,
        ParentLink,
        ProducingModelIdentity,
    )
    from ciliascope.data.bbox_mask import BBoxMask


# ---- Channel-stack assembly --------------------------------------------


@dataclass(frozen=True)
class ChannelLayerSnapshot:
    """One image layer as read by export assembly, without colormap or contrast limits.

    ``data`` is normally a 2-D channel array, or an already-detached 3-D ``(C, H,
    W)`` snapshot passed as the sole entry for reuse without restacking.
    """

    data: np.ndarray


def assemble_channel_stack(
    layers: tuple[ChannelLayerSnapshot, ...],
) -> np.ndarray:
    """Stack ``layers`` into a ``(C, H, W)`` array in the given file-layout order.

    A single 2-D array becomes ``(1, H, W)`` and an already-stacked sole array is
    returned as-is. Preserves layer order so channel identity matches file layout.
    Raises ``ValueError`` if ``layers`` is empty.
    """

    if not layers:
        raise ValueError(
            "no image layers available; cannot build channel stack"
        )
    arrays = [np.asarray(layer.data) for layer in layers]
    if len(arrays) == 1:
        arr = arrays[0]
        if arr.ndim == 2:
            return arr[np.newaxis, :, :]
        return arr
    return np.stack(arrays, axis=0)


def align_imported_mask_to_target_shape(
    *,
    imported_mask: np.ndarray | None,
    current_mask: np.ndarray,
) -> np.ndarray | None:
    """Filter ``imported_mask`` against ``current_mask`` via
    :func:`ciliascope.instance_edit.prediction_import.align_imported_prediction_mask`
    without cropping or resampling.

    Returns ``current_mask`` where both arrays are non-zero and ``0`` elsewhere, or
    ``None`` when ``imported_mask`` is ``None``. Raises ``ValueError`` if shapes
    differ.
    """

    return align_imported_prediction_mask(
        imported_mask=imported_mask,
        current_mask=current_mask,
    )


def filter_prediction_source_model_ids(
    *,
    full_ids: Mapping[str, str | None],
    companion_role_ids: frozenset[str],
) -> dict[str, str | None] | None:
    """Keep only entries of ``full_ids`` whose role is in ``companion_role_ids``,
    returning ``None`` when none survive.
    """

    filtered = {
        role: model_id
        for role, model_id in full_ids.items()
        if role in companion_role_ids
    }
    return filtered or None


def filter_prediction_source_model_identities(
    *,
    full_identities: Mapping[str, ProducingModelIdentity],
    companion_role_ids: frozenset[str],
) -> dict[str, ProducingModelIdentity] | None:
    """Drop model identities whose role is not represented in companion masks.

    As :func:`filter_prediction_source_model_ids`, for producing-model
    identities; ``None`` when no entry survives.
    """

    filtered = {
        role: identity
        for role, identity in full_identities.items()
        if role in companion_role_ids
    }
    return filtered or None


def filter_imported_prediction_sources(
    *,
    full_sources: Mapping[str, ImportedPredictionSource],
    companion_role_ids: frozenset[str],
) -> dict[str, ImportedPredictionSource] | None:
    """Drop imported source tokens whose imported companion is not exported.

    As :func:`filter_prediction_source_model_ids`, for imported prediction
    sources; ``None`` when no entry survives.
    """

    filtered = {
        role: source
        for role, source in full_sources.items()
        if role in companion_role_ids
    }
    return filtered or None


def cilium_polylines_sorted_by_id(
    polylines: Iterable[object],
) -> tuple[object, ...]:
    """Return ``polylines`` as a tuple sorted by ascending ``int(cilium_id)`` for
    deterministic on-disk manifest ordering.
    """

    return tuple(
        sorted(polylines, key=lambda polyline: int(polyline.cilium_id))
    )


def filter_nucleus_instance_provenance(
    *,
    records: Iterable[NucleusInstanceProvenance],
    companion_masks: Mapping[str, tuple[np.ndarray, str]] | None,
    accepted_nucleus_object_ids: Iterable[int] | None = None,
) -> tuple[NucleusInstanceProvenance, ...] | None:
    """Keep only nucleus provenance records whose ``nucleus_id`` is exported, or return
    ``None`` if none survive. When ``accepted_nucleus_object_ids`` is non-empty,
    filters against those ids (since overlapping objects can be hidden by the
    companion-mask projection). Otherwise, filters against foreground labels in
    ``companion_masks["nucleus"]``.
    """

    materialized = tuple(records)
    if not materialized:
        return None
    accepted_ids = frozenset(
        int(object_id) for object_id in (accepted_nucleus_object_ids or ())
    )
    if accepted_ids:
        survivors = tuple(
            record for record in materialized if record.nucleus_id in accepted_ids
        )
        return survivors or None
    if companion_masks is None:
        return None
    nucleus_entry = companion_masks.get("nucleus")
    if nucleus_entry is None:
        return None
    nucleus_mask = np.asarray(nucleus_entry[0])
    exported_ids = foreground_labels(nucleus_mask)
    survivors = tuple(
        record for record in materialized if record.nucleus_id in exported_ids
    )
    return survivors or None


# ---- SectionState snapshot --------------------------------------------


@dataclass(frozen=True)
class SectionState:
    """Frozen pre-assembly snapshot of ``AnnotationState`` export fields plus resolved
    provenance, cohort metadata, and mask schema.

    Gathered once per save so :func:`assemble_export_input` and the exporter never
    read mutable ``AnnotationState``.
    """

    sample_id: str
    slide_id: str
    annotator: str
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...]
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None
    source_fingerprint: str
    plugin_version: str | None
    mask_schema: str
    channel_layers: tuple[ChannelLayerSnapshot, ...]
    cilium_mask_data: np.ndarray
    companion_masks: dict[str, tuple[np.ndarray, str]] | None
    parent_links: tuple[ParentLink, ...]
    cilium_polylines: tuple[CiliumPolyline, ...]
    cilium_objects: tuple[CiliumObject, ...]
    cilium_object_masks: dict[int, BBoxMask | np.ndarray] | None
    nucleus_objects: tuple[NucleusObject, ...]
    nucleus_object_masks: dict[int, BBoxMask | np.ndarray] | None
    basal_body_annotations: tuple[BasalBodyAnnotation, ...]
    channels: SampleChannels
    spec_overrides: SpecOverrides | None
    prediction_source_model_ids: dict[str, str | None]
    prediction_source_model_identities: dict[str, ProducingModelIdentity]
    imported_prediction_sources: dict[str, ImportedPredictionSource]
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...]
    microscope: str | None
    protocol: str | None
    cell_line: str | None
    experiment_id: str | None = None
    overlay_derived: bool = False
    overlay_source_planes: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    # Annotator confirmed this field of view genuinely contains no cilia.
    # Carried so a true-negative export records the explicit confirmation
    # rather than an ambiguous empty cilium mask.
    confirmed_no_cilia: bool = False
    # Annotator stated this field of view holds no nuclei, so its empty
    # nucleus mask is complete and every cilium is an orphan.
    confirmed_no_nuclei: bool = False
    # The operator's declared object type for this material, taken from
    # the Settings declaration that also governs how linking resolves two
    # cilia claiming one nucleus. Carried so the export stamps the same
    # declaration the links were resolved under.
    object_cardinality: ObjectCardinality = "one_per_nucleus"
    # Contested channel indices the user acknowledged as not measured.
    # The export writes them as ``unknown-stain`` marked deferred, which
    # is a soft warning on reopen, rather than as unidentified channels,
    # which block reopen. The export gate requires every contested
    # channel to be acknowledged before finalize.
    deferred_contested_indices: tuple[int, ...] = ()
    top_level_metadata_slots: Mapping[str, MetadataSlot] = field(default_factory=dict)
    cohort_metadata_slots: Mapping[str, MetadataSlot] = field(default_factory=dict)
    # The value each cross-checked source states, keyed by source.
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    # What each channel file of the image states, by the channel's position
    # in the image's channel stack, for channel files that do not state one
    # pixel size; empty when they do.
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )
    # The length-bound record of the prediction the cilia came from, and
    # whether they were edited by hand since; both ``None`` when the cilia
    # came from no bounded prediction.
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    # Marker definitions the package this field was opened from carried, so
    # the package written from it carries them again.
    carried_marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    # The lab the package this field was opened from names as its sender,
    # so the package written from it names that lab again.
    source_lab: str | None = None


# ---- SamplePackageInput -----------------------------------------------


@dataclass(frozen=True)
class SamplePackageInput:
    """Resolved manifest payload consumed by
    :meth:`~ciliascope.io.package.export.SamplePackageExporter.export_sample`,
    excluding controller action options and ``derived_metadata``.

    :meth:`as_export_kwargs` merges ``top_level_metadata_slots`` and
    ``cohort_metadata_slots`` into one ``metadata_slots`` mapping instead of emitting
    flat cohort fields.
    """

    sample_id: str
    image: np.ndarray
    mask: np.ndarray
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...]
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None
    annotator: str
    slide_id: str
    source_fingerprint: str
    plugin_version: str | None
    mask_schema: str
    companion_masks: dict[str, tuple[np.ndarray, str]] | None
    parent_links: tuple[ParentLink, ...]
    cilium_polylines: tuple[CiliumPolyline, ...]
    cilium_objects: tuple[CiliumObject, ...]
    cilium_object_masks: dict[int, BBoxMask | np.ndarray] | None
    nucleus_objects: tuple[NucleusObject, ...]
    nucleus_object_masks: dict[int, BBoxMask | np.ndarray] | None
    basal_body_annotations: tuple[BasalBodyAnnotation, ...]
    channels: SampleChannels
    spec_overrides: SpecOverrides | None
    prediction_source_model_ids: dict[str, str | None] | None
    prediction_source_model_identities: dict[str, ProducingModelIdentity] | None
    imported_prediction_sources: dict[str, ImportedPredictionSource] | None
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] | None
    microscope: str | None
    protocol: str | None
    cell_line: str | None
    experiment_id: str | None = None
    overlay_derived: bool = False
    overlay_source_planes: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    object_cardinality: ObjectCardinality = "one_per_nucleus"
    top_level_metadata_slots: Mapping[str, MetadataSlot] = field(default_factory=dict)
    cohort_metadata_slots: Mapping[str, MetadataSlot] = field(default_factory=dict)
    # The value each cross-checked source states, keyed by source.
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    # What each channel file states, by the channel's position in the package.
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    carried_marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    source_lab: str | None = None

    def as_export_kwargs(self) -> dict[str, object]:
        """Return keyword arguments for ``export_sample``, merging
        ``top_level_metadata_slots`` and ``cohort_metadata_slots`` into
        ``metadata_slots`` when any slot is present.

        A populated slot for ``sample_id``, ``pixel_size_um``, ``annotator``, or
        ``slide_id`` overrides the corresponding flat field.
        """

        kwargs: dict[str, object] = {}
        metadata_only_fields = {
            "cohort_metadata_slots",
            "top_level_metadata_slots",
            "microscope",
            "protocol",
            "cell_line",
            "experiment_id",
        }
        for f in fields(self):
            if f.name in metadata_only_fields:
                continue
            kwargs[f.name] = getattr(self, f.name)
        metadata_slots = dict(self.top_level_metadata_slots)
        metadata_slots.update(self.cohort_metadata_slots)
        for field_name in (
            "sample_id",
            "pixel_size_um",
            "annotator",
            "slide_id",
        ):
            slot = metadata_slots.get(field_name)
            if slot is not None and slot.has_value:
                kwargs[field_name] = slot.value
        if metadata_slots:
            kwargs["metadata_slots"] = metadata_slots
        return kwargs


def _stated_by_package_channel(
    stated_by_channel: Mapping[int, Mapping[str, float]], channel_count: int
) -> dict[int, dict[str, float]]:
    """Validate and copy ``stated_by_channel`` so it names channel indices
    ``0..channel_count - 1`` exactly once, or return ``{}`` when empty.

    Raises ``ValueError`` if the channel positions disagree with ``channel_count``.
    """

    if not stated_by_channel:
        return {}
    positions = sorted(int(channel) for channel in stated_by_channel)
    if positions != list(range(channel_count)):
        raise ValueError(
            "what each channel file states names channels "
            f"{positions}, but the image has {channel_count} channels"
        )
    return {int(channel): dict(stated) for channel, stated in stated_by_channel.items()}


# ---- assemble_export_input -------------------------------------------


def assemble_export_input(snapshot: SectionState) -> SamplePackageInput:
    """Stack channels in file order (C, H, W), mark deferred stains unknown and sort
    objects by ID. Keep provenance only for exported roles and nuclei. Omit cilium
    polylines. Per-channel calibration must cover every channel when supplied.
    """

    from ciliascope.io.source.channel_role_patching import fill_unidentified_channels

    image_stack = assemble_channel_stack(snapshot.channel_layers)
    # A channel the loader deferred as contested (a measurement marker the
    # user has not defined) carries no live assignment. The package records
    # one binding per image channel, so the deferred channel is written as
    # ``unknown-stain`` rather than dropped: the channels list stays the
    # length the writer requires, with the channel marked unidentified.
    package_channels = fill_unidentified_channels(
        snapshot.channels,
        int(image_stack.shape[0]),
        deferred_contested_indices=snapshot.deferred_contested_indices,
    )
    sorted_cilium_objects: tuple[CiliumObject, ...] = tuple(
        sorted(snapshot.cilium_objects, key=lambda obj: int(obj.cilium_id))
    )
    sorted_nucleus_objects: tuple[NucleusObject, ...] = tuple(
        sorted(snapshot.nucleus_objects, key=lambda obj: int(obj.nucleus_id))
    )
    companion_role_ids = (
        frozenset(snapshot.companion_masks.keys())
        if snapshot.companion_masks is not None
        else frozenset()
    )
    filtered_model_ids = filter_prediction_source_model_ids(
        full_ids=snapshot.prediction_source_model_ids,
        companion_role_ids=companion_role_ids,
    )
    filtered_model_identities = filter_prediction_source_model_identities(
        full_identities=snapshot.prediction_source_model_identities,
        companion_role_ids=companion_role_ids,
    )
    filtered_imported_sources = filter_imported_prediction_sources(
        full_sources=snapshot.imported_prediction_sources,
        companion_role_ids=companion_role_ids,
    )
    filtered_nucleus_provenance = filter_nucleus_instance_provenance(
        records=snapshot.nucleus_instance_provenance,
        companion_masks=snapshot.companion_masks,
        accepted_nucleus_object_ids=(
            nucleus_object.nucleus_id
            for nucleus_object in sorted_nucleus_objects
            if (
                nucleus_object.review_status
                == ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
            )
        ),
    )

    return SamplePackageInput(
        sample_id=snapshot.sample_id,
        image=image_stack,
        mask=snapshot.cilium_mask_data,
        pixel_size_um=snapshot.pixel_size_um,
        pixel_size_um_source=snapshot.pixel_size_um_source,
        pixel_size_um_cross_checked_sources=(
            snapshot.pixel_size_um_cross_checked_sources
        ),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            snapshot.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        ),
        pixel_size_um_cross_checked_stated_um_per_px=snapshot.pixel_size_um_cross_checked_stated_um_per_px,
        pixel_size_um_stated_by_channel=_stated_by_package_channel(
            snapshot.pixel_size_um_stated_by_channel, int(image_stack.shape[0])
        ),
        annotator=snapshot.annotator,
        slide_id=snapshot.slide_id,
        source_fingerprint=snapshot.source_fingerprint,
        plugin_version=snapshot.plugin_version,
        mask_schema=snapshot.mask_schema,
        companion_masks=snapshot.companion_masks,
        parent_links=snapshot.parent_links,
        cilium_polylines=(),
        cilium_objects=sorted_cilium_objects,
        cilium_object_masks=snapshot.cilium_object_masks,
        nucleus_objects=sorted_nucleus_objects,
        nucleus_object_masks=snapshot.nucleus_object_masks,
        basal_body_annotations=snapshot.basal_body_annotations,
        channels=package_channels,
        spec_overrides=snapshot.spec_overrides,
        prediction_source_model_ids=filtered_model_ids,
        prediction_source_model_identities=filtered_model_identities,
        imported_prediction_sources=filtered_imported_sources,
        nucleus_instance_provenance=filtered_nucleus_provenance,
        microscope=snapshot.microscope,
        protocol=snapshot.protocol,
        cell_line=snapshot.cell_line,
        experiment_id=snapshot.experiment_id,
        overlay_derived=snapshot.overlay_derived,
        overlay_source_planes=snapshot.overlay_source_planes,
        overlay_source_plane_count=snapshot.overlay_source_plane_count,
        confirmed_no_cilia=snapshot.confirmed_no_cilia,
        confirmed_no_nuclei=snapshot.confirmed_no_nuclei,
        object_cardinality=snapshot.object_cardinality,
        top_level_metadata_slots=snapshot.top_level_metadata_slots,
        cohort_metadata_slots=snapshot.cohort_metadata_slots,
        cilium_length_bounds=snapshot.cilium_length_bounds,
        cilium_length_bounds_objects_edited_by_hand=(
            snapshot.cilium_length_bounds_objects_edited_by_hand
        ),
        carried_marker_entries=tuple(snapshot.carried_marker_entries),
        source_lab=snapshot.source_lab,
    )


__all__ = (
    "ChannelLayerSnapshot",
    "SamplePackageInput",
    "SectionState",
    "align_imported_mask_to_target_shape",
    "assemble_channel_stack",
    "assemble_export_input",
    "cilium_polylines_sorted_by_id",
    "filter_nucleus_instance_provenance",
    "filter_imported_prediction_sources",
    "filter_prediction_source_model_identities",
    "filter_prediction_source_model_ids",
)
