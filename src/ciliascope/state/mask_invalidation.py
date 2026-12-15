"""Identify records invalidated by changes to instance masks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    CiliumPolyline,
    ParentLink,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels


@dataclass(frozen=True)
class CiliumMaskInvalidationPlan:
    """Removed or affected cilia and reviewed basal bodies displaced by an edit."""
    cilium_ids_gone: frozenset[int]
    cilium_ids_alive: frozenset[int]
    basal_body_ids_outside_mask: frozenset[int]


@dataclass(frozen=True)
class NucleusMaskInvalidationPlan:
    """Nucleus edit effects: disappeared nucleus IDs and cilium IDs explicitly linked to
    them.
    """
    nucleus_ids_gone: frozenset[int]
    parent_link_cilium_ids: frozenset[int]


def labels_rewritten_between(
    mask_before: np.ndarray, mask_after: np.ndarray
) -> frozenset[int] | None:
    """Return the union of nonzero labels at pixels where ``mask_before != mask_after``,
    an empty frozenset if unchanged, or ``None`` if shapes differ.
    """

    before = np.asarray(mask_before)
    after = np.asarray(mask_after)
    if before.shape != after.shape:
        return None
    changed = before != after
    if not changed.any():
        return frozenset()
    return foreground_labels(before[changed]) | foreground_labels(after[changed])


@dataclass(frozen=True)
class RecordsFollowingMasks:
    """Validated centerlines to keep (all or none) and cilium IDs in links or basal-body
    records with no surviving cilium.
    """

    cilium_polylines: tuple[CiliumPolyline, ...]
    cilium_ids_gone: frozenset[int]


def records_following_masks(
    *,
    cilium_mask: np.ndarray | None,
    cilium_mask_changed: bool = False,
    cilium_object_ids: Iterable[int] = (),
    cilium_polylines: Iterable[CiliumPolyline] = (),
    parent_links: Mapping[int, ParentLink] | None = None,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation] | None = None,
    check_centerline_geometry: bool = False,
    pixel_size_um: float | None,
) -> RecordsFollowingMasks:
    """Keep centerlines only as a complete set for an unchanged mask with matching
    labels and, when requested, valid geometry. Without a pixel size, only label
    pixels count as inside. Check stale relationships against projections and object
    IDs. No mask means no reported losses.
    """

    cilium_labels = (
        frozenset() if cilium_mask is None else foreground_labels(np.asarray(cilium_mask))
    )
    polylines = tuple(cilium_polylines)
    if polylines and (
        cilium_mask_changed
        or {int(polyline.label_id) for polyline in polylines} != set(cilium_labels)
        or (
            check_centerline_geometry
            and not _centerlines_lie_inside_their_labels(
                polylines, np.asarray(cilium_mask), cilium_labels, pixel_size_um
            )
        )
    ):
        polylines = ()

    cilium_ids_gone: frozenset[int] = frozenset()
    if cilium_mask is not None:
        live_cilia = cilium_labels | frozenset(int(value) for value in cilium_object_ids)
        recorded_cilia = {int(value) for value in (parent_links or {})} | {
            int(value) for value in (basal_body_annotations or {})
        }
        cilium_ids_gone = frozenset(recorded_cilia - live_cilia)

    return RecordsFollowingMasks(
        cilium_polylines=polylines,
        cilium_ids_gone=cilium_ids_gone,
    )


def why_stored_centerlines_were_left_out(
    cilium_polylines: Iterable[CiliumPolyline], cilium_mask: np.ndarray | None
) -> str:
    """Return a clause explaining why stored centerlines were rejected: unknown cilium
    IDs, incomplete coverage, or (when label sets match, without re-checking
    geometry) lying outside their cilium.
    """

    labels = frozenset() if cilium_mask is None else foreground_labels(np.asarray(cilium_mask))
    named = {int(polyline.label_id) for polyline in cilium_polylines}
    if named - set(labels):
        return "the stored centerlines name cilia the image's masks do not hold"
    if named != set(labels):
        return "the stored centerlines cover only some of the image's cilia"
    return "a stored centerline does not lie inside its cilium"


def _centerlines_lie_inside_their_labels(
    polylines: tuple[CiliumPolyline, ...],
    cilium_mask: np.ndarray,
    cilium_labels: frozenset[int],
    pixel_size_um: float | None,
) -> bool:
    # The package writer's check is the one that decides whether the image
    # can be stored, so it is asked directly instead of being restated.
    from ciliascope.io.package.verification import validate_cilium_polylines

    try:
        validate_cilium_polylines(
            polylines,
            mask_schema=CILIUM_INSTANCE.schema_id,
            cilium_labels=cilium_labels,
            mask=cilium_mask,
            image_shape_hw=tuple(cilium_mask.shape[-2:]),
            pixel_size_um=pixel_size_um,
        )
    except ValueError:
        return False
    return True


def plan_cilium_mask_invalidation(
    *,
    affected_ids: set[int] | frozenset[int],
    live_label_ids: set[int] | frozenset[int],
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    cilium_mask: np.ndarray | None,
    cilium_object_masks: Mapping[int, BBoxMask] | None,
) -> CiliumMaskInvalidationPlan:
    """Check located, reviewed basal bodies against surviving masks with at least two
    dimensions. Round to the nearest pixel (ties to even) and prefer individual masks
    at overlaps. Keep in-bounds placements for fully hidden cilia without individual
    masks.
    """

    affected = frozenset(int(cid) for cid in affected_ids)
    live = frozenset(int(cid) for cid in live_label_ids)
    gone = affected - live
    alive = affected - gone
    return CiliumMaskInvalidationPlan(
        cilium_ids_gone=gone,
        cilium_ids_alive=alive,
        basal_body_ids_outside_mask=_basal_body_ids_outside_cilium_mask(
            alive,
            basal_body_annotations,
            cilium_mask,
            cilium_object_masks,
        ),
    )


def plan_nucleus_mask_invalidation(
    *,
    affected_ids: set[int] | frozenset[int],
    live_label_ids: set[int] | frozenset[int],
    parent_links: Mapping[int, ParentLink],
) -> NucleusMaskInvalidationPlan:
    """Partition ``affected_ids`` against ``live_label_ids`` into removed nucleus IDs
    and find cilium IDs whose ``parent_links`` reference those nuclei.
    """

    affected = frozenset(int(nid) for nid in affected_ids)
    live = frozenset(int(nid) for nid in live_label_ids)
    gone = affected - live
    link_ids = frozenset(
        int(cilium_id)
        for cilium_id, link in parent_links.items()
        if link.parent_nucleus_id is not None and int(link.parent_nucleus_id) in gone
    )
    return NucleusMaskInvalidationPlan(
        nucleus_ids_gone=gone,
        parent_link_cilium_ids=link_ids,
    )


def _basal_body_ids_outside_cilium_mask(
    cilium_ids: frozenset[int],
    annotations: Mapping[int, BasalBodyAnnotation],
    cilium_mask: np.ndarray | None,
    object_masks: Mapping[int, BBoxMask] | None,
) -> frozenset[int]:
    if cilium_mask is None:
        return frozenset()
    data = np.asarray(cilium_mask)
    if data.ndim < 2:
        return frozenset()
    rows, cols = data.shape[-2:]
    present = foreground_labels(data)
    outside: set[int] = set()
    for cilium_id in cilium_ids:
        annotation = annotations.get(int(cilium_id))
        if annotation is None or annotation.status == "predicted":
            continue
        if annotation.row_px is None or annotation.col_px is None:
            continue
        row = int(round(float(annotation.row_px)))
        col = int(round(float(annotation.col_px)))
        if not (0 <= row < rows and 0 <= col < cols):
            outside.add(int(cilium_id))
            continue
        object_mask = (
            None if object_masks is None else object_masks.get(int(cilium_id))
        )
        if object_mask is not None:
            # The object mask holds the cilium's whole region, including the
            # pixels the projection awarded to a lower id, so it answers the
            # region question directly however much of the cilium is covered.
            if not object_mask.contains_pixel(row, col):
                outside.add(int(cilium_id))
            continue
        if int(cilium_id) not in present:
            # No object mask for this cilium, and the projection shows none of
            # its pixels because lower ids claimed them all. Its region is then
            # unknown rather than empty, and the label under the basal body
            # belongs to the covering cilium. Asking whether the point lies
            # outside a region no available evidence describes would discard a
            # reviewed placement on no grounds, so leave it alone.
            continue
        if int(data[row, col]) != int(cilium_id):
            outside.add(int(cilium_id))
    return frozenset(outside)
