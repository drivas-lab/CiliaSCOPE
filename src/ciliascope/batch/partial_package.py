"""Replace only missing or stale model-produced types in a copied image package.

The other type keeps its stored mask bytes, model provenance and annotations.
A new prediction replaces machine geometry and links only for the types it finds.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import zarr

from ciliascope.contracts.annotation_status import derive_annotation_status
from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.sample_package import (
    MaskEntry, ObjectCardinality, SamplePackage, parent_links_for_a_field_without_nuclei,
)
from ciliascope.data.labels import foreground_labels
from ciliascope.hashing import hash_sample_array
from ciliascope.io.package.manifest_rewrite import rewrite_package_manifest
from ciliascope.io.package.reader import load_sample_package, load_sample_payload
from ciliascope.io.package.verification import load_verified_companion_masks, load_verified_payload
from ciliascope.knowledge.declared_markers import local_declared_markers, package_marker_entries_to_carry
from ciliascope.knowledge.markers import MarkerLibraryEntry


@dataclass(frozen=True)
class SavedMasks:
    """The stored labels, before any load-time splitting or filtering."""

    package: SamplePackage
    image: np.ndarray
    mask: np.ndarray
    companion_masks: dict[str, np.ndarray]


def load_saved_masks(package_dir: Path) -> SavedMasks:
    """Read verified mask bytes without changing the labels a saved annotation names."""
    package = load_sample_package(package_dir)
    image, mask, _, _ = load_verified_payload(package)
    companions = load_verified_companion_masks(package, image_shape_hw=tuple(image.shape[-2:]))
    return SavedMasks(package, image, mask, companions)


def add_missing_predictions(
    package_dir: Path, payload: SavedMasks, prediction, pairing,
    targets: tuple[str, ...], *, plugin_version: str | None,
    channels: SampleChannels, object_cardinality: ObjectCardinality,
    carried_marker_entries: tuple[MarkerLibraryEntry, ...] = (),
) -> int:
    """Update selected predictions in a private package copy and return the parent-link
    count. Preserve unselected masks, annotations and provenance. Reject nucleus
    changes that would alter a saved parent of retained cilia.
    """
    package = payload.package
    companions = dict(package.companion_masks)
    arrays = dict(payload.companion_masks)
    model_ids = dict(package.prediction_source_model_ids)
    identities = dict(package.prediction_source_model_identities)
    imported_sources = dict(package.imported_prediction_sources)
    for target in targets:
        role = f"{target}_imported_from_prediction"
        companions.pop(role, None)
        arrays.pop(role, None)
        imported_sources.pop(role, None)
    labels = zarr.open_group(str(package_dir / package.payload_path), mode="a")["labels"]
    for target in targets:
        role = f'{target}_imported_from_prediction'
        if role in labels:
            del labels[role]
    changes = {}

    def write_companion(role, array, schema):
        array = np.asarray(array)
        labels.create_array(role, data=array, overwrite=True)
        companions[role] = MaskEntry(role, schema, hash_sample_array(array), role)
        arrays[role] = array

    mask = payload.mask
    if "nucleus" in targets:
        write_companion("nucleus", prediction.nucleus_labels, "nucleus-instance")
        write_companion("nucleus_predicted", prediction.nucleus_predicted_labels, "nucleus-instance")
        model_ids["nucleus_predicted"] = pairing.nucleus_profile_id
        identities["nucleus_predicted"] = pairing.nucleus_model_identity
        changes.update(
            nucleus_objects=(), nucleus_object_projection_policy=None,
            nucleus_instance_provenance=prediction.nucleus_instance_provenance,
            nucleus_size_filter=prediction.nucleus_size_filter,
        )
    if "cilium" in targets:
        mask = prediction.cilium_labels
        labels.create_array("mask", data=np.asarray(mask), overwrite=True)
        write_companion("cilium_predicted", mask, "cilium-instance")
        model_ids["cilium_predicted"] = prediction.cilium_source_model_id
        identities["cilium_predicted"] = pairing.cilium_model_identity
        changes.update(
            cilium_objects=(), cilium_object_projection_policy=None, cilium_polylines=(),
            mask_sha256=hash_sample_array(mask),
            cilium_length_bounds=prediction.cilium_length_bounds,
            cilium_length_bounds_objects_edited_by_hand=(
                None if prediction.cilium_length_bounds is None else False
            ),
            basal_body_annotations=(
                prediction.base_side.basal_body_annotations(
                    source_model_profile_id=prediction.cilium_source_model_id
                ) if prediction.base_side is not None else ()
            ),
        )
    retained_links = () if "cilium" in targets else tuple(
        link for link in package.parent_links if link.assignment_source in ("annotator", "orphan")
    )
    if "nucleus" in targets:
        old_nuclei = payload.companion_masks.get("nucleus")
        for link in retained_links:
            if link.parent_nucleus_id is not None and (
                old_nuclei is None or not np.array_equal(
                    old_nuclei == link.parent_nucleus_id,
                    prediction.nucleus_labels == link.parent_nucleus_id,
                )
            ):
                raise ValueError("Finding nuclei would change a reviewed parent assignment; keep or revise that assignment first.")
    linked = {link.cilium_id for link in retained_links}
    links = retained_links + tuple(
        link for link in prediction.parent_links if link.cilium_id not in linked
    )
    cilium_ids = foreground_labels(mask) | {obj.cilium_id for obj in changes.get("cilium_objects", package.cilium_objects)}
    if package.confirmed_no_nuclei:
        links = parent_links_for_a_field_without_nuclei(links, cilium_ids)
    status = derive_annotation_status(
        cilium_labels=foreground_labels(mask),
        cilium_ids=cilium_ids,
        companion_masks=arrays, parent_links=links,
        basal_body_annotations=changes.get("basal_body_annotations", package.basal_body_annotations),
        confirmed_no_nuclei=package.confirmed_no_nuclei,
    )
    updated = replace(
        package, root_dir=package_dir, plugin_version=plugin_version, companion_masks=companions,
        prediction_source_model_ids=model_ids, prediction_source_model_identities=identities,
        imported_prediction_sources=imported_sources,
        parent_links=links, annotation_status=status,
        channels=channels, object_cardinality=object_cardinality,
        marker_entries=package_marker_entries_to_carry(
            (assignment.marker_id for assignment in channels.assignments),
            local_declared_markers().with_package_entries(
                (*package.marker_entries, *carried_marker_entries),
                package=f"sample {package.sample_id}",
            ),
        ),
        **changes,
    )
    rewrite_package_manifest(updated, package_dir)
    load_sample_payload(package_dir, lift_projection_object_masks=False)
    return len(links)
