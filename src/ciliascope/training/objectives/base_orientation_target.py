"""Endpoint-side base targets: which centreline end of each cilium is its base.

The base head of the multi-head cilium model is trained as a side classifier
over each cilium's two centreline endpoints. This module derives those two
endpoints from the cilium mask, decides which is the base from a base
evidence point, and identifies cilia a training crop truncates.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ciliascope.contracts.base_target_representation import (
    BASE_TARGET_COORDINATE_HEATMAP_V1,
    BASE_TARGET_ENDPOINT_SIDE_V1,
    base_target_representation_payload,
    resolve_base_target_representation,
)
from ciliascope.contracts.base_target_representation import (
    BASE_TARGET_UNAVAILABLE_V1 as BASE_TARGET_UNAVAILABLE_V1,
)
from ciliascope.measurement.estimators.centerline import (
    CenterlineExtractionError,
    centerline_endpoint_pixels,
    centerline_mask,
    endpoint_pixels_from_path,
    trace_skeletonize_centerline_mask,
)
from ciliascope.numerics.geometry import euclidean_sq


@dataclass(frozen=True)
class BaseEvidencePoint:
    """A base coordinate, a person's or a model's, that can identify one cilium's base side.

    Attributes
    ----------
    cilium_id : int
        Instance id of the cilium in the label map.
    row_px, col_px : float
        Coordinate in pixels of that label map.
    source : str
        Where the coordinate came from (a basal-body record's status, or a
        parent link's base coordinate), so the kinds stay distinguishable
        once merged into one target.
    """

    cilium_id: int
    row_px: float
    col_px: float
    source: str


#: Skip reason for a cilium whose traced centre-line end lies on a pixel that is
#: not the cilium's own in the label map. The centre line is traced across the
#: interior holes the optics cannot resolve, so an end can land on a filled hole
#: pixel, which is background (or, inside a hole, another object). The base-side
#: loss and scorer read each end's cilium from the label map, so such a pair cannot
#: be supervised or scored as the cilium's; it is left out and counted instead.
ENDPOINT_OFF_LABEL = "endpoint_off_label"


@dataclass(frozen=True)
class EndpointSideTarget:
    """Fixed-shape endpoint-side maps derived from cilium masks and evidence.

    Attributes
    ----------
    candidates : np.ndarray
        Boolean ``(H, W)``: both endpoint pixels of every supervised cilium.
    target : np.ndarray
        Boolean ``(H, W)``: the base-side endpoint of every supervised cilium.
    valid : np.ndarray
        Boolean ``(H, W)``, equal in support to ``candidates``.
    supervised_cilium_ids : tuple[int, ...]
        Supervised cilia, in evidence order.
    skipped_reasons : dict[str, int]
        Count of evidence points that supervised nothing, by reason.
    skipped_by_cilium : dict[int, str]
        The skip reason per cilium id.
    evidence_by_cilium : dict[int, tuple[float, float]]
        The ``(row, col)`` evidence point each supervised cilium's base side
        was decided from, so a scorer can report every considered cilium
        rather than only the totals.
    """

    candidates: np.ndarray
    target: np.ndarray
    valid: np.ndarray
    supervised_cilium_ids: tuple[int, ...]
    skipped_reasons: dict[str, int]
    skipped_by_cilium: dict[int, str]
    evidence_by_cilium: dict[int, tuple[float, float]]


def truncated_cilium_ids_for_crop(
    full_cilium_instances,
    rows: tuple[int, int],
    cols: tuple[int, int],
) -> frozenset[int]:
    """Return cilium ids that touch an interior crop boundary and extend past it.

    Parameters
    ----------
    full_cilium_instances
        2-D array or lazy Zarr array of shape ``(H, W)``: the uncropped
        cilium label map.
    rows, cols : tuple[int, int]
        Half-open ``[lower, upper)`` crop ranges on that map; clipped to the
        image.

    Returns
    -------
    frozenset[int]
        Ids with a pixel on a crop edge that lies inside the image and a
        pixel on the adjacent line just outside it (including the diagonal
        neighbours at the corners). A cilium that only touches the image
        border, where nothing lies outside the crop, is not returned. Empty
        when the clipped crop is empty.
    """
    height, width = (int(v) for v in full_cilium_instances.shape)
    r0, r1 = int(rows[0]), int(rows[1])
    c0, c1 = int(cols[0]), int(cols[1])
    r_lo, r_hi = max(r0, 0), min(r1, height)
    c_lo, c_hi = max(c0, 0), min(c1, width)
    if r_lo >= r_hi or c_lo >= c_hi:
        return frozenset()

    truncated: set[int] = set()

    def _collect_crossing(interior_slice, exterior_slice) -> None:
        interior = np.asarray(interior_slice)
        if not np.any(interior):
            return
        exterior = np.asarray(exterior_slice)
        if not np.any(exterior):
            return
        in_ids = set(int(v) for v in np.unique(interior) if v != 0)
        if not in_ids:
            return
        out_ids = set(int(v) for v in np.unique(exterior) if v != 0)
        truncated.update(in_ids & out_ids)

    ext_c_lo, ext_c_hi = max(c0 - 1, 0), min(c1 + 1, width)
    ext_r_lo, ext_r_hi = max(r0 - 1, 0), min(r1 + 1, height)

    if 0 < r0 < height:
        _collect_crossing(
            full_cilium_instances[r0, c_lo:c_hi],
            full_cilium_instances[r0 - 1, ext_c_lo:ext_c_hi],
        )
    if 0 < r1 < height:
        _collect_crossing(
            full_cilium_instances[r1 - 1, c_lo:c_hi],
            full_cilium_instances[r1, ext_c_lo:ext_c_hi],
        )
    if 0 < c0 < width:
        _collect_crossing(
            full_cilium_instances[r_lo:r_hi, c0],
            full_cilium_instances[ext_r_lo:ext_r_hi, c0 - 1],
        )
    if 0 < c1 < width:
        _collect_crossing(
            full_cilium_instances[r_lo:r_hi, c1 - 1],
            full_cilium_instances[ext_r_lo:ext_r_hi, c1],
        )
    return frozenset(truncated)


def build_endpoint_side_target(
    cilium_instances: np.ndarray,
    evidence_points: tuple[BaseEvidencePoint, ...],
    *,
    pixel_size_um: float,
    excluded_cilium_ids: Collection[int] = (),
) -> EndpointSideTarget:
    """Build endpoint-side labels from cilium instances and base evidence.

    Parameters
    ----------
    cilium_instances : np.ndarray
        2-D ``(H, W)`` cilium label map.
    evidence_points : tuple[BaseEvidencePoint, ...]
        Base evidence, processed in order; each point is matched to its
        cilium by ``cilium_id``.
    pixel_size_um : float
        Pixel size of the grid ``cilium_instances`` lies on, in micrometres;
        each cilium's two ends come from :func:`cilium_endpoint_pair` at it.
    excluded_cilium_ids : Collection[int]
        Cilia to leave unsupervised, such as one truncated by a training
        patch boundary.

    Returns
    -------
    EndpointSideTarget
        Maps of the input's shape and the per-cilium bookkeeping.

    Raises
    ------
    ValueError
        If ``cilium_instances`` is not 2-D.

    Notes
    -----
    For each evidence point ``q`` and its cilium's endpoints ``a``, ``b``
    (in trace order), the base is the endpoint with the smaller squared pixel
    distance to ``q``. Both endpoints are marked in ``candidates`` and
    ``valid`` and the base in ``target``. A point supervises nothing, and is
    recorded with its reason, when its cilium is excluded
    (``crop_border_truncated``), its coordinate is not finite
    (``invalid_evidence``), :func:`cilium_endpoint_pair` returns a reason,
    either end lies on a pixel the label map does not give this cilium
    (:data:`ENDPOINT_OFF_LABEL`, whichever end the point is near), or the two
    squared distances agree within an absolute ``1e-12``
    (``ambiguous_equal_distance``). Every marked candidate therefore lies on
    its own cilium, which both the dense and the pre-extracted readings of the
    base-side loss require.
    """

    instances = np.asarray(cilium_instances)
    if instances.ndim != 2:
        raise ValueError(f"cilium_instances must be 2-D, got shape {instances.shape}")

    excluded_set = {int(cid) for cid in excluded_cilium_ids}
    candidates = np.zeros(instances.shape, dtype=bool)
    target = np.zeros(instances.shape, dtype=bool)
    valid = np.zeros(instances.shape, dtype=bool)
    supervised: list[int] = []
    skipped: dict[str, int] = {}
    skipped_by_cilium: dict[int, str] = {}
    evidence_by_cilium: dict[int, tuple[float, float]] = {}

    def skip(cilium_id: int, reason: str) -> None:
        _count_skip(skipped, reason)
        skipped_by_cilium[cilium_id] = reason

    objects = ndimage.find_objects(instances) if instances.size > 0 and evidence_points else ()

    for evidence in evidence_points:
        row = float(evidence.row_px)
        col = float(evidence.col_px)
        cilium_id = int(evidence.cilium_id)
        if cilium_id in excluded_set:
            skip(cilium_id, "crop_border_truncated")
            continue
        if not np.isfinite(row) or not np.isfinite(col):
            skip(cilium_id, "invalid_evidence")
            continue

        bbox = objects[cilium_id - 1] if 1 <= cilium_id <= len(objects) else None
        endpoints = cilium_endpoint_pair(
            instances, cilium_id, pixel_size_um=pixel_size_um, bbox=bbox
        )
        if isinstance(endpoints, str):
            skip(cilium_id, endpoints)
            continue
        first, last = endpoints
        if int(instances[first]) != cilium_id or int(instances[last]) != cilium_id:
            skip(cilium_id, ENDPOINT_OFF_LABEL)
            continue

        d_first = _squared_distance(first, row, col)
        d_last = _squared_distance(last, row, col)
        if np.isclose(d_first, d_last, rtol=0.0, atol=1e-12):
            skip(cilium_id, "ambiguous_equal_distance")
            continue

        base_endpoint = first if d_first < d_last else last
        for endpoint in (first, last):
            candidates[endpoint] = True
            valid[endpoint] = True
        target[base_endpoint] = True
        supervised.append(cilium_id)
        evidence_by_cilium[cilium_id] = (row, col)

    return EndpointSideTarget(
        candidates=candidates,
        target=target,
        valid=valid,
        supervised_cilium_ids=tuple(supervised),
        skipped_reasons=skipped,
        skipped_by_cilium=skipped_by_cilium,
        evidence_by_cilium=evidence_by_cilium,
    )


def cilium_endpoint_pair(
    cilium_instances: np.ndarray,
    cilium_id: int,
    *,
    pixel_size_um: float,
    bbox: tuple[slice, slice] | None = None,
) -> tuple[tuple[int, int], tuple[int, int]] | str:
    """The two centreline endpoint pixels of one cilium, or why it has none.

    Parameters
    ----------
    cilium_instances : np.ndarray
        2-D cilium label map.
    cilium_id : int
        The cilium's instance id.
    pixel_size_um : float
        Pixel size of the label map, in micrometres, used to decide which
        interior holes the optics cannot resolve.
    bbox : tuple[slice, slice] | None
        The cilium's tight bounding box (as from
        :func:`scipy.ndimage.find_objects`); computed from the mask when
        ``None``.

    Returns
    -------
    tuple[tuple[int, int], tuple[int, int]] | str
        The path's two ends as integer ``(row, col)`` pixels of the full
        label map, in the order the trace visits them, or the reason there
        are none: ``missing_cilium`` (no pixel carries the id),
        ``centerline_extraction_failed`` (no centreline can be traced),
        ``invalid_endpoint`` (the path has fewer than two points, or an end
        is not an integer pixel of the centre-line mask) or
        ``collapsed_endpoints`` (both ends are one pixel).

    Notes
    -----
    The mask is traced through its centre-line mask (the mask with the
    interior holes filled that the optics cannot resolve), so an end can lie
    on a filled hole pixel that is background in ``cilium_instances``. These
    are the only two ends anything can call the cilium's base side, whether a
    base target is being built from a person's point or a model's choice is
    being read.

    Tracing runs on the bounding box padded by one background pixel on each
    side, which is identical to whole-image tracing because hole-filling,
    Guo-Hall thinning, and row-major BFS tie-breaking depend only on the
    cilium's local neighbourhood and relative pixel order.
    """

    instances = np.asarray(cilium_instances)
    cid = int(cilium_id)
    if bbox is not None:
        r_slice, c_slice = bbox
        r0 = int(r_slice.start)
        c0 = int(c_slice.start)
        sub_mask = instances[r_slice, c_slice] == cid
        if not sub_mask.any():
            return "missing_cilium"
    else:
        rows, cols = np.nonzero(instances == cid)
        if rows.size == 0:
            return "missing_cilium"
        r0 = int(rows.min())
        r1 = int(rows.max()) + 1
        c0 = int(cols.min())
        c1 = int(cols.max()) + 1
        sub_mask = instances[r0:r1, c0:c1] == cid

    padded = np.pad(sub_mask, 1, mode="constant", constant_values=False)
    centerline = centerline_mask(padded, pixel_size_um=pixel_size_um)
    try:
        path = trace_skeletonize_centerline_mask(centerline)
    except CenterlineExtractionError:
        return "centerline_extraction_failed"
    endpoint_pixels = endpoint_pixels_from_path(path, centerline)
    if endpoint_pixels is None:
        return "invalid_endpoint"
    first_local, last_local = endpoint_pixels
    first = (int(first_local[0]) - 1 + r0, int(first_local[1]) - 1 + c0)
    last = (int(last_local[0]) - 1 + r0, int(last_local[1]) - 1 + c0)
    if first == last:
        return "collapsed_endpoints"
    return first, last


def _squared_distance(endpoint: tuple[int, int], row: float, col: float) -> float:
    distance_sq = euclidean_sq(float(endpoint[0]) - float(row), float(endpoint[1]) - float(col))
    if not np.isfinite(distance_sq):
        raise ValueError("row and col must produce a finite squared endpoint distance")
    return distance_sq


def _count_skip(skipped: dict[str, int], reason: str) -> None:
    skipped[reason] = skipped.get(reason, 0) + 1


__all__ = [
    "BASE_TARGET_COORDINATE_HEATMAP_V1",
    "BASE_TARGET_ENDPOINT_SIDE_V1",
    "BaseEvidencePoint",
    "EndpointSideTarget",
    "base_target_representation_payload",
    "build_endpoint_side_target",
    "centerline_endpoint_pixels",
    "cilium_endpoint_pair",
    "resolve_base_target_representation",
    "truncated_cilium_ids_for_crop",
]
