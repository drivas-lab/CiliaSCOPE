"""Load-time package-validation helpers.

Cross-checks a loaded package's stored records against its verified masks when
it is read off disk, including confirming the stored annotation-status summary
matches the one derived from the verified content. The derivation itself lives
in ``contracts.annotation_status``; this loader calls it downward, alongside
the reader.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.contracts.annotation_status import derive_annotation_status
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.sample_package_errors import SamplePackageSemanticError
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels
from ciliascope.io.package.verification import (
    accepted_cilium_object_id_set,
    accepted_nucleus_object_id_set,
    validate_basal_body_annotations,
    validate_cilium_object_projection,
    validate_cilium_polylines,
    validate_nucleus_instance_provenance,
    validate_nucleus_object_projection,
    validate_parent_links,
)


def _validate_loaded_package_semantics(
    package: SamplePackage,
    *,
    mask: np.ndarray,
    companion_masks: Mapping[str, np.ndarray],
    cilium_object_masks: Mapping[int, BBoxMask],
    nucleus_object_masks: Mapping[int, BBoxMask],
    image_shape_hw: tuple[int, int],
) -> None:
    """Refuse a loaded package whose records disagree with its verified masks.

    Every failed check, including a missing or mismatched
    ``annotation_status`` on a package not derived from another sample, is
    raised as :class:`SamplePackageSemanticError`.
    """
    cilium_labels = foreground_labels(mask)
    cilium_ids = (
        frozenset(polyline.cilium_id for polyline in package.cilium_polylines)
        if package.cilium_polylines
        else cilium_labels
    )
    if package.cilium_objects:
        cilium_ids = frozenset(cilium_ids) | accepted_cilium_object_id_set(package.cilium_objects)
    try:
        validate_cilium_polylines(
            package.cilium_polylines,
            mask_schema=package.mask_schema,
            cilium_labels=cilium_labels,
            mask=mask,
            image_shape_hw=image_shape_hw,
            pixel_size_um=float(package.pixel_size_um),
        )
        validate_parent_links(
            package.parent_links,
            cilium_ids=cilium_ids,
            companion_masks=companion_masks,
            nucleus_object_ids=accepted_nucleus_object_id_set(package.nucleus_objects),
        )
        validate_basal_body_annotations(
            package.basal_body_annotations,
            cilium_ids=cilium_ids,
            image_shape_hw=image_shape_hw,
        )
        validate_nucleus_instance_provenance(
            package.nucleus_instance_provenance,
            companion_masks=companion_masks,
            nucleus_object_ids=accepted_nucleus_object_id_set(package.nucleus_objects),
        )
        validate_cilium_object_projection(
            package,
            mask=mask,
            cilium_object_masks=cilium_object_masks,
            image_shape_hw=image_shape_hw,
        )
        validate_nucleus_object_projection(
            package,
            companion_masks=companion_masks,
            nucleus_object_masks=nucleus_object_masks,
            image_shape_hw=image_shape_hw,
        )
    except ValueError as err:
        raise SamplePackageSemanticError(
            package_path=package.root_dir or package.payload_path,
            message=str(err),
        ) from err
    if package.derived_from_sample_id is not None:
        return
    expected_status = derive_annotation_status(
        cilium_labels=cilium_labels,
        cilium_ids=cilium_ids,
        companion_masks=companion_masks,
        parent_links=package.parent_links,
        basal_body_annotations=package.basal_body_annotations,
        confirmed_no_nuclei=package.confirmed_no_nuclei,
    )
    if package.annotation_status is None:
        raise SamplePackageSemanticError(
            package_path=package.root_dir or package.payload_path,
            message="annotation_status is required for canonical sample packages",
        )
    if package.annotation_status != expected_status:
        raise SamplePackageSemanticError(
            package_path=package.root_dir or package.payload_path,
            message=("annotation_status does not match the verified masks and annotation records"),
        )
