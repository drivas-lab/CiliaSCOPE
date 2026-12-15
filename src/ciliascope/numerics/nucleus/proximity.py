"""Parent-nucleus assignment by proximity.

For every cilium label in the cilium mask, find the nucleus whose labelled
support is nearest to any pixel of the cilium's own support, together with
the distance to that nucleus and to the next-closest nucleus. The two
distances let the caller tell a clear winner from an ambiguous assignment.

Notes
-----
Distance is the exact Euclidean distance, in pixels, between the two pixel
footprints under the point-centre model (zero when they share a pixel).
Computing it from the inner boundary pixels of each label is exact: for the
closest pair of an otherwise disjoint cilium and nucleus, the cilium pixel
of the pair always has an in-bounds neighbour that is not part of the cilium
(the neighbour stepping toward the nucleus), so it is an inner boundary
pixel; the same holds for the nucleus pixel. A shared pixel, which boundary
pixels alone could miss, is found by a direct pixel-coincidence scan.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics._text import float_text
from ciliascope.numerics.nucleus._validation import integer_argument

__all__ = [
    "LabelFootprint",
    "assign_parents_by_proximity_to_objects_with_diagnostics",
    "assign_parents_by_proximity_with_diagnostics",
    "collect_label_footprints",
]


class LabelFootprint(NamedTuple):
    """One object's point-centre footprint.

    Attributes
    ----------
    boundary : numpy.ndarray
        ``(N, 2)`` float64 array of inner-boundary pixel centres
        ``(row, col)``.
    bounds : tuple of int
        Inclusive pixel bounding box ``(row_min, row_max, col_min,
        col_max)`` of the whole object.
    """

    boundary: np.ndarray
    bounds: tuple[int, int, int, int]


def _label_mask(mask, name: str) -> np.ndarray:
    array = np.asarray(mask)
    if array.dtype != np.int64 or array.ndim != 2:
        raise TypeError(f"{name} must be an int64 numpy.ndarray with shape (H, W)")
    return array


def _cap_px(max_distance_px) -> float | None:
    if max_distance_px is None:
        return None
    value = float(max_distance_px)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            "max_distance_px must be a non-negative finite number, got "
            f"{float_text(value)}"
        )
    return value


def _differs_from_neighbour(mask: np.ndarray) -> np.ndarray:
    """Pixels with an in-bounds 4-neighbour holding a different value.

    The image edge alone does not mark a pixel, matching the CU Cilia
    inner-boundary convention (``skimage.segmentation.find_boundaries`` with
    ``mode="inner"``).
    """
    differs = np.zeros(mask.shape, dtype=bool)
    differs[1:, :] |= mask[1:, :] != mask[:-1, :]
    differs[:-1, :] |= mask[:-1, :] != mask[1:, :]
    differs[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    differs[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    return differs


def collect_label_footprints(mask) -> dict[int, LabelFootprint]:
    """Inner-boundary pixel centres and bounding box of every positive label.

    Parameters
    ----------
    mask
        2-D int64 label image; zero and negative values are background.

    Returns
    -------
    dict of int to LabelFootprint
        Keys ascend; boundary pixels are listed in row-major order. A pixel
        of label ``L`` is an inner boundary pixel when an in-bounds
        4-neighbour holds a value other than ``L``; the image edge alone
        does not mark a pixel.

    Raises
    ------
    TypeError
        If ``mask`` is not a 2-D int64 array.
    """
    mask = _label_mask(mask, "label mask")
    foreground = np.flatnonzero(mask > 0)
    if foreground.size == 0:
        return {}
    cols = mask.shape[1]
    values = mask.ravel()[foreground]
    labels, inverse = np.unique(values, return_inverse=True)
    inverse = inverse.reshape(-1)
    rows_of = foreground // cols
    cols_of = foreground % cols
    row_min = np.full(labels.size, np.iinfo(np.int64).max, dtype=np.int64)
    row_max = np.full(labels.size, np.iinfo(np.int64).min, dtype=np.int64)
    col_min = row_min.copy()
    col_max = row_max.copy()
    np.minimum.at(row_min, inverse, rows_of)
    np.maximum.at(row_max, inverse, rows_of)
    np.minimum.at(col_min, inverse, cols_of)
    np.maximum.at(col_max, inverse, cols_of)
    on_boundary = _differs_from_neighbour(mask).ravel()[foreground]
    boundary_rows = rows_of[on_boundary].astype(np.float64)
    boundary_cols = cols_of[on_boundary].astype(np.float64)
    boundary_label = inverse[on_boundary]
    order = np.argsort(boundary_label, kind="stable")
    starts = np.searchsorted(boundary_label[order], np.arange(labels.size + 1))
    points = np.column_stack((boundary_rows[order], boundary_cols[order]))
    footprints = {}
    for index, label in enumerate(labels.tolist()):
        footprints[label] = LabelFootprint(
            points[starts[index] : starts[index + 1]],
            (
                int(row_min[index]),
                int(row_max[index]),
                int(col_min[index]),
                int(col_max[index]),
            ),
        )
    return footprints


def _footprint_from_bool_mask(mask: np.ndarray) -> LabelFootprint | None:
    """Inner-boundary pixels and bounding box of one boolean object; ``None`` if empty.

    A foreground pixel is an inner boundary pixel when an in-bounds
    4-neighbour is background.
    """
    rows_any = np.flatnonzero(mask.any(axis=1))
    if rows_any.size == 0:
        return None
    cols_any = np.flatnonzero(mask.any(axis=0))
    row_min, row_max = int(rows_any[0]), int(rows_any[-1])
    col_min, col_max = int(cols_any[0]), int(cols_any[-1])
    # The bounding box widened by one pixel, clipped to the image: outside
    # the box every pixel is background, and the clip keeps the image edge
    # an edge, so the window's boundary pixels are the full mask's.
    top = max(row_min - 1, 0)
    left = max(col_min - 1, 0)
    window = mask[top : row_max + 2, left : col_max + 2]
    rows, cols = np.nonzero(window & _differs_from_neighbour(window))
    return LabelFootprint(
        np.column_stack(((rows + top).astype(np.float64), (cols + left).astype(np.float64))),
        (row_min, row_max, col_min, col_max),
    )


@cached_njit
def _per_owner_min_squared_distance(query, points, owner, selected, owner_count):
    """Per selected owner, the minimum squared distance from ``query`` points to its points.

    ``points[k]`` belongs to owner ``owner[k]``. Each pair's squared distance
    is ``d_row*d_row + d_col*d_col``, the arithmetic of
    :func:`ciliascope.numerics.geometry.min_squared_distance`, and the
    minimum does not depend on the order pairs are visited. Owners not
    selected, or with no points, stay ``inf``. Compiled because an
    unrestricted assignment compares every cilium boundary pixel with every
    nucleus boundary pixel of the field.
    """
    best = np.full(owner_count, np.inf)
    for k in range(points.shape[0]):
        index = owner[k]
        if not selected[index]:
            continue
        p_row = points[k, 0]
        p_col = points[k, 1]
        for q in range(query.shape[0]):
            d_row = query[q, 0] - p_row
            d_col = query[q, 1] - p_col
            squared = d_row * d_row + d_col * d_col
            if squared < best[index]:
                best[index] = squared
    return best


def _assign_from_footprints(
    cilium_footprints: dict[int, LabelFootprint],
    nucleus_footprints: dict[int, LabelFootprint],
    overlapping_pairs: set[tuple[int, int]],
    cap: float | None,
) -> list[dict]:
    """Rank every nucleus against each cilium and build the two-nearest records.

    Nuclei are ranked by ascending distance, ties by ascending nucleus id.
    With a cap only nuclei at or below it count. A nucleus whose bounding
    box already lies beyond the cap is dropped without a pixel scan: the box
    gap is a lower bound on the true distance, so the cap would exclude it
    regardless and the surviving ranking is the same.
    """
    records = []
    nucleus_ids = sorted(nucleus_footprints)
    nucleus_index = {nucleus_id: index for index, nucleus_id in enumerate(nucleus_ids)}
    bounds = np.array(
        [nucleus_footprints[nucleus_id].bounds for nucleus_id in nucleus_ids], dtype=np.int64
    ).reshape(-1, 4)
    # Every nucleus's boundary pixels in one array, each tagged with the
    # index of its nucleus, so one cilium is measured against all candidate
    # nuclei in a single broadcast and reduced per nucleus.
    points = np.concatenate(
        [nucleus_footprints[nucleus_id].boundary for nucleus_id in nucleus_ids]
        or [np.empty((0, 2), dtype=np.float64)]
    )
    owner = np.repeat(
        np.arange(len(nucleus_ids), dtype=np.int64),
        [nucleus_footprints[nucleus_id].boundary.shape[0] for nucleus_id in nucleus_ids],
    )
    overlaps_by_cilium: dict[int, list[int]] = {}
    for pair_cilium, pair_nucleus in overlapping_pairs:
        if pair_nucleus in nucleus_index:
            overlaps_by_cilium.setdefault(pair_cilium, []).append(nucleus_index[pair_nucleus])
    for cilium_id in sorted(cilium_footprints):
        cilium = cilium_footprints[cilium_id]
        overlapping = np.zeros(len(nucleus_ids), dtype=bool)
        overlapping[overlaps_by_cilium.get(cilium_id, [])] = True
        candidate = ~overlapping
        if cap is not None and len(nucleus_ids):
            # The box gap is the Euclidean length of the per-axis integer gaps.
            row_min, row_max, col_min, col_max = cilium.bounds
            row_gap = np.where(
                row_max < bounds[:, 0],
                bounds[:, 0] - row_max,
                np.where(bounds[:, 1] < row_min, row_min - bounds[:, 1], 0),
            ).astype(np.float64)
            col_gap = np.where(
                col_max < bounds[:, 2],
                bounds[:, 2] - col_max,
                np.where(bounds[:, 3] < col_min, col_min - bounds[:, 3], 0),
            ).astype(np.float64)
            candidate &= ~(np.sqrt(row_gap * row_gap + col_gap * col_gap) > cap)
        best_sq = _per_owner_min_squared_distance(
            np.ascontiguousarray(cilium.boundary), points, owner, candidate, len(nucleus_ids)
        )
        ranked = []
        for index, nucleus_id in enumerate(nucleus_ids):
            if overlapping[index]:
                ranked.append((0.0, nucleus_id))
            elif candidate[index]:
                # A disjoint pair has a non-empty inner boundary on both
                # sides: only a frame-filling label has none, and it shares a
                # pixel with every other footprint.
                ranked.append((math.sqrt(best_sq[index]), nucleus_id))
        ranked.sort()
        if cap is not None:
            ranked = [entry for entry in ranked if entry[0] <= cap]
        if not ranked:
            records.append(
                {
                    "cilium_id": cilium_id,
                    "parent_nucleus_id": None,
                    "distance_best_px": None,
                    "distance_second_best_px": None,
                }
            )
            continue
        records.append(
            {
                "cilium_id": cilium_id,
                "parent_nucleus_id": ranked[0][1],
                "distance_best_px": ranked[0][0],
                "distance_second_best_px": ranked[1][0] if len(ranked) > 1 else None,
            }
        )
    return records


def assign_parents_by_proximity_with_diagnostics(
    cilium_mask, nucleus_mask, max_distance_px: float | None = None
) -> list[dict]:
    """Assign each cilium label to its nearest nucleus label, with two-nearest diagnostics.

    Parameters
    ----------
    cilium_mask
        2-D int64 label mask; positive values are objects, zero and negative
        values background.
    nucleus_mask
        2-D int64 label mask of the same shape, read the same way.
    max_distance_px : float or None
        Optional cap in pixels, finite and non-negative; a nucleus counts
        when its distance is at most the cap.

    Returns
    -------
    list of dict
        One dict per cilium in ascending id order: ``cilium_id``,
        ``parent_nucleus_id`` (``None`` when no nucleus is within the cap),
        ``distance_best_px`` (``None`` exactly when the parent is) and
        ``distance_second_best_px`` (the next-closest nucleus within the cap,
        ``None`` when fewer than two are).

    Raises
    ------
    TypeError
        If either mask is not a 2-D int64 array.
    ValueError
        If the masks differ in shape or the cap is negative or not finite.

    Notes
    -----
    Nuclei are ranked by ascending distance, ties by ascending nucleus id; a
    nucleus sharing a pixel with the cilium is at distance 0. A nucleus
    whose bounding box already lies beyond the cap is dropped without a
    pixel scan: the box gap is a lower bound on the true distance, so the
    ranking is the same.
    """
    cilium_mask = _label_mask(cilium_mask, "cilium_mask")
    nucleus_mask = _label_mask(nucleus_mask, "nucleus_mask")
    cap = _cap_px(max_distance_px)
    if cilium_mask.shape != nucleus_mask.shape:
        raise ValueError(
            f"cilium mask shape {tuple(cilium_mask.shape)} does not match nucleus mask shape "
            f"{tuple(nucleus_mask.shape)}"
        )
    cilium_footprints = collect_label_footprints(cilium_mask)
    nucleus_footprints = collect_label_footprints(nucleus_mask)
    shared = (cilium_mask > 0) & (nucleus_mask > 0)
    overlapping_pairs = set(
        zip(cilium_mask[shared].tolist(), nucleus_mask[shared].tolist())
    )
    return _assign_from_footprints(cilium_footprints, nucleus_footprints, overlapping_pairs, cap)


def assign_parents_by_proximity_to_objects_with_diagnostics(
    cilium_mask, nucleus_objects, max_distance_px: float | None = None
) -> list[dict]:
    """Proximity assignment where the nuclei are per-object boolean masks.

    Nuclei stored as overlapping per-object masks cannot be expressed as one
    label mask, so they enter here instead. The distance, ranking,
    tie-break, cap and records are those of
    :func:`assign_parents_by_proximity_with_diagnostics`, so the two agree on
    the same geometry.

    Parameters
    ----------
    cilium_mask
        2-D int64 label mask.
    nucleus_objects
        Iterable of ``(nucleus_id, mask)`` pairs, each mask a 2-D boolean
        array of the cilium mask's shape. A repeated nucleus id keeps the
        last non-empty mask's footprint and every mask's pixel overlaps.
    max_distance_px : float or None
        Optional cap in pixels, finite and non-negative.

    Returns
    -------
    list of dict
        As :func:`assign_parents_by_proximity_with_diagnostics`.

    Raises
    ------
    TypeError
        If ``cilium_mask`` is not 2-D int64, an object mask is not 2-D
        boolean, or a nucleus id is a bool or not an integer.
    ValueError
        If an object mask's shape differs from the cilium mask's, a nucleus
        id does not fit int64, or the cap is negative or not finite.
    """
    cilium_mask = _label_mask(cilium_mask, "cilium_mask")
    objects = []
    for nucleus_id, mask in nucleus_objects:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.ndim != 2:
            raise TypeError("each nucleus object mask must be a bool numpy.ndarray with shape (H, W)")
        nucleus_id = integer_argument(nucleus_id, "nucleus_id", -(2**63), 2**63 - 1)
        objects.append((nucleus_id, mask))
    cap = _cap_px(max_distance_px)
    cilium_footprints = collect_label_footprints(cilium_mask)
    nucleus_footprints: dict[int, LabelFootprint] = {}
    overlapping_pairs: set[tuple[int, int]] = set()
    for nucleus_id, mask in objects:
        if mask.shape != cilium_mask.shape:
            raise ValueError(
                f"cilium mask shape {tuple(cilium_mask.shape)} does not match nucleus mask "
                f"shape {tuple(mask.shape)}"
            )
        footprint = _footprint_from_bool_mask(mask)
        if footprint is not None:
            nucleus_footprints[nucleus_id] = footprint
        overlapping_cilia = cilium_mask[mask]
        for cilium_id in np.unique(overlapping_cilia[overlapping_cilia > 0]).tolist():
            overlapping_pairs.add((cilium_id, nucleus_id))
    return _assign_from_footprints(cilium_footprints, nucleus_footprints, overlapping_pairs, cap)
