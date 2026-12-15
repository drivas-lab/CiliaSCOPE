"""Land native instance masks and base coordinates on nnU-Net's case geometry.

The auxiliary-head trainer derives its targets from *instance* masks, but nnU-Net
resamples every case to a common target spacing (the corpus is mixed-spacing).
The sidecar stores the instance masks at native resolution; before the multi-head
dataloader can crop a patch and re-derive targets, it must move those masks onto
the exact grid nnU-Net's preprocessed image and segmentation live on. Otherwise a
patch cropped from the preprocessed image would be paired with instance evidence
from a different grid, and every geometric target would be silently misaligned.

nnU-Net's own per-case forward transform, applied to the segmentation label in
``DefaultPreprocessor.run_case_npy``, is: transpose by ``transpose_forward`` ->
crop by the stored ``bbox_used_for_cropping`` -> resample the label to the
preprocessed shape with the label-safe resampler. This module replays exactly that
chain on the sidecar instance masks, reusing the *same* stored crop box and the
*same* segmentation resampler nnU-Net used, so the result lands on the identical
grid as the preprocessed ``seg``. The binarized instance footprint therefore
tracks the preprocessed ``seg`` foreground. The alignment check requires
an intersection over union of at least 0.9.

The base-evidence coordinate follows the same chain analytically: the point is
permuted by ``transpose_forward``, shifted by the crop origin, and scaled by the
resample ratio. The endpoint-side base target only needs the point to land nearer
the true basal centerline endpoint than the tip, so this mapping is robust to the
sub-pixel interpolation difference between a resampled point and a resampled mask;
what it must get right is the transpose, the crop origin, and the scale.

The label resample and the point map themselves live in
:mod:`ciliascope.data.model_grid_geometry`, beside the inverse map that inference
uses to carry a pixel decoded on the grid back to the native image; this module
applies them to the auxiliary sidecar records. They take the segmentation
resampler as a callable (``configuration_manager.resampling_fn_seg`` at run
time) rather than importing nnU-Net, so the geometry bookkeeping is unit-tested
in the headless core against the real resampler while the nnU-Net dataloader
supplies the case's own bound resampler.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.base_target_representation import BASE_TARGET_PARENT_LINK
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    ParentLink,
    is_human_reviewed_basal_body,
)
from ciliascope.data.model_grid_geometry import (
    map_point_to_model_geometry,
    model_grid_pixel_size_um,
    resample_case_labels_to_model_geometry,
)
from ciliascope.training.objectives.base_orientation_target import BaseEvidencePoint


@dataclass(frozen=True)
class PreprocessedAuxSources:
    """Auxiliary source records moved onto nnU-Net's preprocessed case grid.

    Attributes
    ----------
    cilium_instances, nucleus_instances : np.ndarray
        2-D ``(Y', X')`` label maps aligned with the preprocessed image and
        segmentation.
    base_points : tuple of BaseEvidencePoint
        Base coordinates in the same preprocessed frame, before any
        augmentation.
    pixel_size_um : float
        The grid's in-plane pixel size in micrometres, from the configuration's
        target spacing.
    """

    cilium_instances: np.ndarray
    nucleus_instances: np.ndarray
    base_points: tuple[BaseEvidencePoint, ...]
    pixel_size_um: float


def package_base_points(
    basal_records: Sequence[BasalBodyAnnotation],
    parent_links: Sequence[ParentLink] = (),
    *,
    include_predicted: bool = True,
) -> list[BaseEvidencePoint]:
    """Every base coordinate the package carries, as base evidence points.

    Parameters
    ----------
    basal_records : Sequence[BasalBodyAnnotation]
        The package's basal-body records; only ``persistent`` records with a
        coordinate contribute.
    parent_links : Sequence[ParentLink], optional
        The package's parent links; only ``persistent`` links with a base
        coordinate contribute.
    include_predicted : bool, optional
        ``False`` keeps only person-checked basal-body records
        (:func:`is_human_reviewed_basal_body`), to measure what the suggested
        points contribute.

    Returns
    -------
    list of BaseEvidencePoint
        Basal-body points first, in record order, with source
        ``basal_body_<status>``; then parent-link points with source
        ``BASE_TARGET_PARENT_LINK``. Coordinates are native pixels.

    Notes
    -----
    The package is the data: a basal-body record with a coordinate supervises
    the base head whether an annotator placed it or a recipe suggested it,
    since the person who saved the package for training vouches for what it
    holds, and a persistent parent link carrying a base coordinate supervises
    the same way. ``not_visible`` records carry no coordinate and contribute
    nothing. Each point's source names where it came from,
    ``basal_body_annotated`` for a person's point and ``basal_body_predicted``
    for a suggested one, so the two stay distinguishable after merging.
    """
    points: list[BaseEvidencePoint] = []
    for record in basal_records:
        if record.scope != "persistent":
            continue
        if not include_predicted and not is_human_reviewed_basal_body(record):
            continue
        if record.row_px is None or record.col_px is None:
            continue
        points.append(
            BaseEvidencePoint(
                cilium_id=int(record.cilium_id),
                row_px=float(record.row_px),
                col_px=float(record.col_px),
                source=f"basal_body_{record.status}",
            )
        )
    for link in parent_links:
        if link.scope != "persistent":
            continue
        if link.base_row_px is None or link.base_col_px is None:
            continue
        points.append(
            BaseEvidencePoint(
                cilium_id=int(link.cilium_id),
                row_px=float(link.base_row_px),
                col_px=float(link.base_col_px),
                source=BASE_TARGET_PARENT_LINK,
            )
        )
    return points


def preprocessed_aux_sources(
    *,
    cilium_instances_native: np.ndarray,
    nucleus_instances_native: np.ndarray,
    basal_records: Sequence[BasalBodyAnnotation],
    parent_links: Sequence[ParentLink],
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    target_spatial_shape: Sequence[int],
    target_spacing: Sequence[float],
    resampling_fn_seg: Callable[..., np.ndarray],
    include_predicted_basal_bodies: bool = True,
) -> PreprocessedAuxSources:
    """Resample the sidecar masks and map the base points onto the case grid.

    Both instance masks are moved onto the preprocessed ``(Y', X')`` grid with
    :func:`resample_case_labels_to_model_geometry`, and each base coordinate the
    package carries (:func:`package_base_points`), from a basal-body record or a
    parent link, is mapped through the same transpose/crop/scale chain with
    :func:`map_point_to_model_geometry`. The multi-head dataloader augments and crops
    these; the whole-image scoring pass consumes them directly at identity.

    Parameters
    ----------
    cilium_instances_native, nucleus_instances_native : np.ndarray
        Instance label maps at native resolution.
    basal_records : Sequence[BasalBodyAnnotation]
        Basal-body records, in native pixels.
    parent_links : Sequence[ParentLink]
        Parent links, in native pixels.
    properties : Mapping[str, object]
        nnU-Net's per-case preprocessing properties (crop box and
        ``shape_after_cropping_and_before_resampling``).
    transpose_forward : Sequence[int]
        The plans' axis permutation.
    target_spatial_shape : Sequence[int]
        Spatial shape of the preprocessed case.
    target_spacing : Sequence[float]
        The configuration's spacing; its last two entries are the grid's row
        and column spacing in micrometres.
    resampling_fn_seg : Callable[..., np.ndarray]
        The configuration's segmentation resampler.
    include_predicted_basal_bodies : bool, optional
        Passed to :func:`package_base_points` as ``include_predicted``.

    Returns
    -------
    PreprocessedAuxSources
        The masks, points and grid pixel size on the preprocessed grid.

    Raises
    ------
    ValueError
        From :func:`model_grid_pixel_size_um`, if the target spacing does not
        end in two positive finite spacings or they differ.
    """
    target_spatial_shape = tuple(int(value) for value in target_spatial_shape)
    cropped_spatial_shape = tuple(
        int(value) for value in properties["shape_after_cropping_and_before_resampling"]
    )

    cilium = resample_case_labels_to_model_geometry(
        cilium_instances_native,
        properties=properties,
        transpose_forward=transpose_forward,
        target_spatial_shape=target_spatial_shape,
        target_spacing=target_spacing,
        resampling_fn_seg=resampling_fn_seg,
    )[0]
    nucleus = resample_case_labels_to_model_geometry(
        nucleus_instances_native,
        properties=properties,
        transpose_forward=transpose_forward,
        target_spatial_shape=target_spatial_shape,
        target_spacing=target_spacing,
        resampling_fn_seg=resampling_fn_seg,
    )[0]

    base_points: list[BaseEvidencePoint] = []
    for point in package_base_points(
        basal_records, parent_links, include_predicted=include_predicted_basal_bodies
    ):
        row, col = map_point_to_model_geometry(
            point.row_px,
            point.col_px,
            properties=properties,
            transpose_forward=transpose_forward,
            cropped_spatial_shape=cropped_spatial_shape,
            target_spatial_shape=target_spatial_shape,
        )
        base_points.append(
            BaseEvidencePoint(
                cilium_id=point.cilium_id,
                row_px=row,
                col_px=col,
                source=point.source,
            )
        )

    return PreprocessedAuxSources(
        cilium_instances=cilium,
        nucleus_instances=nucleus,
        base_points=tuple(base_points),
        pixel_size_um=model_grid_pixel_size_um(target_spacing),
    )
