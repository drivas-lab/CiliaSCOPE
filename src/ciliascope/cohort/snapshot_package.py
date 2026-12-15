"""Sample-package requests from working annotation snapshots.

Companion masks use the same roles as batch predictions. Explicit imports
retain their raw source records. Full-field predictions remain prediction
companions. The filtered nucleus prediction, filter settings and cohort
metadata sidecar belong to the working state and are omitted.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.contracts.companion_roles import get_companion_role
from ciliascope.contracts.provenance import MetadataSource, PixelSizeSource
from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    NucleusObject,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.object_projection import lift_projection_to_object_masks
from ciliascope.io.source.channel_role_patching import fill_unidentified_channels
from ciliascope.io.package.write_request import SamplePackageWriteRequest
from ciliascope.io.workspace.working_annotations import WorkingAnnotationSnapshot
from ciliascope.knowledge.declared_markers import local_declared_markers


def snapshot_channels(snapshot: WorkingAnnotationSnapshot) -> SampleChannels:
    """Build ``SampleChannels`` for all planes of ``snapshot.image``, resolving display
    names from local and carried markers and filling unidentified channels.

    Raises ``ValueError`` if ``snapshot.image`` is not 3-D ``(C, Y, X)`` or a channel
    key is not an integer.
    """

    image = np.asarray(snapshot.image)
    if image.ndim != 3:
        raise ValueError(f"snapshot image must have shape (C, Y, X), got {image.shape}")
    channel_count = int(image.shape[0])
    marker_items = tuple(snapshot.channel_marker_ids.items())
    raw_sources = snapshot.channel_marker_sources
    sources: Mapping[str, str]
    if isinstance(raw_sources, str):
        sources = {str(key): raw_sources for key, _marker_id in marker_items}
    elif isinstance(raw_sources, Mapping):
        sources = {str(key): str(value) for key, value in raw_sources.items()}
    else:
        sources = {}
    # The channels are named from this machine's marker library and the
    # definitions the opened package carried.
    library = local_declared_markers().with_package_entries(
        snapshot.marker_entries, package=f"sample {snapshot.sample_id}"
    ).library
    source_plane_indices = {
        int(index): source_plane
        for index, source_plane in snapshot.channel_source_plane_indices.items()
    }
    assignments: list[ChannelAssignment] = []
    for raw_index, raw_marker_id in marker_items:
        try:
            index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"snapshot channel index must be an integer, got {raw_index!r}"
            ) from exc
        key = str(raw_index)
        marker_id = str(raw_marker_id)
        entry = library.get(marker_id)
        assignments.append(
            ChannelAssignment(
                index=index,
                marker_id=marker_id,
                marker_id_source=sources.get(key),
                display_name=(entry.display_name if entry is not None else marker_id.upper()),
                source_plane_index=source_plane_indices.get(index),
            )
        )
    return fill_unidentified_channels(
        SampleChannels(assignments=tuple(assignments)),
        channel_count,
        deferred_contested_indices=snapshot.deferred_contested_indices,
        source_plane_indices=source_plane_indices,
    )


def snapshot_to_write_request(
    snapshot: WorkingAnnotationSnapshot,
    *,
    package_dir: str | Path,
    sample_id: str,
    sample_id_source: MetadataSource,
    sample_id_source_recipe_id: str | None,
    annotator: str,
    annotator_source: MetadataSource,
    slide_id: str | None,
    slide_id_source: MetadataSource | None,
    source_fingerprint: str,
    plugin_version: str | None,
    mask_schema: str,
    pixel_size_um: float,
    pixel_size_um_source: PixelSizeSource,
    annotator_source_recipe_id: str | None = None,
    slide_id_source_recipe_id: str | None = None,
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = (),
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None,
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
) -> SamplePackageWriteRequest:
    """Build a ``SamplePackageWriteRequest`` from ``snapshot`` without writing to disk.
    Caller supplies identity provenance and calibration cross-checks (in µm/px)
    absent from the snapshot. Inferred identifiers require a ``*_recipe_id`` while
    verbatim or entered values take ``None``. Companion masks use their role schemas
    (retaining imported cilium masks only when
    ``cilium_imported_from_prediction_preserves_on_rerun`` is set), and
    projection-only nuclei are backed as objects whenever any ``nucleus_objects``
    exist. Raises ``ValueError`` on invalid image shape or channel indices.
    """

    # ``mask_schema`` is the cilium mask's schema; a nucleus companion is
    # written under the nucleus schema its role requires, or the manifest
    # contract refuses the package and a live save of a field carrying both
    # masks fails.
    companion_masks: dict[str, tuple] = {}
    if snapshot.nucleus_mask is not None:
        companion_masks["nucleus"] = (
            snapshot.nucleus_mask,
            get_companion_role("nucleus").schema_id,
        )
    if snapshot.predicted_nucleus_mask is not None:
        companion_masks["nucleus_predicted"] = (
            snapshot.predicted_nucleus_mask,
            get_companion_role("nucleus_predicted").schema_id,
        )
    if snapshot.predicted_cilium_mask is not None:
        companion_masks["cilium_predicted"] = (
            snapshot.predicted_cilium_mask,
            mask_schema,
        )
    imported_prediction_sources: dict[str, Mapping[str, object]] = {}
    imported_nucleus = snapshot.imported_nucleus_masks.get("from_prediction")
    if imported_nucleus is not None and np.any(np.asarray(imported_nucleus)):
        role = "nucleus_imported_from_prediction"
        companion_masks[role] = (
            imported_nucleus,
            get_companion_role(role).schema_id,
        )
        if snapshot.nucleus_imported_from_prediction_source is not None:
            imported_prediction_sources[role] = (
                snapshot.nucleus_imported_from_prediction_source
            )
    imported_cilium = snapshot.imported_cilium_masks.get("from_prediction")
    if (
        snapshot.cilium_imported_from_prediction_preserves_on_rerun
        and imported_cilium is not None
        and np.any(np.asarray(imported_cilium))
    ):
        role = "cilium_imported_from_prediction"
        companion_masks[role] = (
            imported_cilium,
            get_companion_role(role).schema_id,
        )
        if snapshot.cilium_imported_from_prediction_source is not None:
            imported_prediction_sources[role] = (
                snapshot.cilium_imported_from_prediction_source
            )

    nucleus_objects, nucleus_object_masks = _complete_nucleus_object_backing(
        snapshot.nucleus_mask,
        snapshot.nucleus_objects,
        snapshot.nucleus_object_masks,
    )

    return SamplePackageWriteRequest(
        package_dir=package_dir,
        sample_id=sample_id,
        sample_id_source=sample_id_source,
        sample_id_source_recipe_id=sample_id_source_recipe_id,
        image=snapshot.image,
        mask=snapshot.cilium_mask,
        pixel_size_um=pixel_size_um,
        pixel_size_um_source=pixel_size_um_source,
        annotator=annotator,
        annotator_source=annotator_source,
        annotator_source_recipe_id=annotator_source_recipe_id,
        slide_id=slide_id,
        slide_id_source=slide_id_source,
        slide_id_source_recipe_id=slide_id_source_recipe_id,
        source_fingerprint=source_fingerprint,
        plugin_version=plugin_version,
        mask_schema=mask_schema,
        companion_masks=companion_masks or None,
        parent_links=snapshot.parent_links or None,
        cilium_polylines=snapshot.cilium_polylines or None,
        cilium_objects=snapshot.cilium_objects or None,
        cilium_object_masks=snapshot.cilium_object_masks or None,
        nucleus_objects=nucleus_objects or None,
        nucleus_object_masks=nucleus_object_masks or None,
        basal_body_annotations=snapshot.basal_body_annotations or None,
        channels=snapshot_channels(snapshot),
        overlay_derived=snapshot.overlay_derived,
        overlay_source_planes=snapshot.overlay_source_planes,
        overlay_source_plane_count=snapshot.overlay_source_plane_count,
        prediction_source_model_ids=snapshot.prediction_source_model_ids or None,
        prediction_source_model_identities=(snapshot.prediction_source_model_identities or None),
        imported_prediction_sources=imported_prediction_sources or None,
        nucleus_instance_provenance=(snapshot.nucleus_instance_provenance or None),
        pixel_size_um_cross_checked_sources=tuple(pixel_size_um_cross_checked_sources),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        ),
        pixel_size_um_cross_checked_stated_um_per_px=dict(
            pixel_size_um_cross_checked_stated_um_per_px or {}
        ),
        pixel_size_um_stated_by_channel=dict(pixel_size_um_stated_by_channel or {}),
        confirmed_no_cilia=snapshot.confirmed_no_cilia,
        confirmed_no_nuclei=snapshot.confirmed_no_nuclei,
        object_cardinality=snapshot.object_cardinality,
        spec_overrides=snapshot.spec_overrides,
        cilium_length_bounds=snapshot.cilium_length_bounds,
        cilium_length_bounds_objects_edited_by_hand=(
            snapshot.cilium_length_bounds_objects_edited_by_hand
        ),
        carried_marker_entries=tuple(snapshot.marker_entries),
        source_lab=snapshot.source_lab,
    )


__all__ = ["snapshot_channels", "snapshot_to_write_request"]


def _complete_nucleus_object_backing(
    nucleus_mask: np.ndarray | None,
    nucleus_objects: tuple[NucleusObject, ...],
    nucleus_object_masks: Mapping[int, BBoxMask],
) -> tuple[tuple[NucleusObject, ...], dict[int, BBoxMask]]:
    """Back every projection-only label in ``nucleus_mask`` as an accepted
    ``NucleusObject`` once any nucleus object record exists. Packages enforce
    all-or-nothing nucleus objects (measurement ignores projection-only labels once
    object masks exist). When ``nucleus_objects`` is empty, nothing is manufactured.
    """

    objects = tuple(nucleus_objects)
    masks = {int(nucleus_id): mask for nucleus_id, mask in nucleus_object_masks.items()}
    if not objects or nucleus_mask is None:
        return objects, masks
    lifted = lift_projection_to_object_masks(np.asarray(nucleus_mask), masks)
    if not lifted:
        return objects, masks
    from ciliascope.hashing import hash_sample_array

    completed = list(objects)
    for nucleus_id, bbox in sorted(lifted.items()):
        masks[nucleus_id] = bbox
        completed.append(
            NucleusObject(
                nucleus_id=nucleus_id,
                mask_sha256=hash_sample_array(bbox.to_full_canvas()),
                review_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
            )
        )
    completed.sort(key=lambda record: record.nucleus_id)
    return tuple(completed), masks
