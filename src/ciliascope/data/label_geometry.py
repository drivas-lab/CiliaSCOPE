"""Geometry of labelled objects: centroids and representative pixels.

Notes
-----
Objects arrive either as a 2-D label image (object ids as positive pixel
values), as a mapping from object id to a full-canvas boolean mask, or as a
mapping to bounding-box masks. The centroid helpers return mean pixel
coordinates for each representation, with the mean computed in one place,
:mod:`ciliascope.numerics.nucleus.geometry`. The pixel helpers pick one pixel
of an object: the pixel nearest to or farthest from a target point (each with
its own tie-break rule), or a representative pixel that honours a stored
selection seed. Parent assignment, measurement, prompt placement and the
annotation overlays read object positions through these functions.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.numerics.nucleus import geometry as _nucleus_geometry


def label_centroids(mask: np.ndarray) -> dict[int, np.ndarray]:
    """Return mean pixel coordinates for every positive label in ``mask``.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D integer label image, cast to ``int64``.

    Returns
    -------
    dict of int to numpy.ndarray
        ``{label: array([row, col])}`` in ``float64``, as
        :func:`ciliascope.numerics.nucleus.geometry.label_centroids`.

    Raises
    ------
    ValueError
        If ``mask`` is not 2-D, or as the numerics function.
    """

    data = np.asarray(mask)
    if data.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {data.shape!r}")
    centroids = _nucleus_geometry.label_centroids(
        data.astype(np.int64, copy=False),
    )
    return {
        int(label): np.asarray(centroid, dtype=np.float64)
        for label, centroid in centroids.items()
    }


def object_mask_centroids(
    masks: Mapping[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Return mean pixel coordinates for each boolean object mask.

    Parameters
    ----------
    masks : mapping of int to numpy.ndarray
        Object id to its own full-canvas boolean mask.

    Returns
    -------
    dict of int to numpy.ndarray
        ``{object_id: array([row, col])}``. Objects with no set pixels are
        omitted, as an absent label is in :func:`label_centroids`.

    Notes
    -----
    Each object's mask is stamped as label 1 and passed through
    :func:`label_centroids`, so the mean-of-coordinates arithmetic has one
    owner, :mod:`ciliascope.numerics.nucleus.geometry`.
    """

    centroids: dict[int, np.ndarray] = {}
    for object_id, mask in masks.items():
        footprint = np.asarray(mask, dtype=bool)
        if not footprint.any():
            continue
        centroids[int(object_id)] = label_centroids(footprint.astype(np.int64))[1]
    return centroids


def bbox_mask_centroids(
    masks: Mapping[int, BBoxMask],
) -> dict[int, np.ndarray]:
    """Return mean pixel coordinates for each bounding-box object mask.

    Parameters
    ----------
    masks : mapping of int to BBoxMask

    Returns
    -------
    dict of int to numpy.ndarray
        As :func:`object_mask_centroids` would return for the same objects
        on the full canvas, bit for bit. Objects with no set pixels are
        omitted.

    Notes
    -----
    Each object's bounding-box-local ``dense`` array is read with its canvas
    ``origin_yx`` added directly into the coordinate accumulation, so no
    full-canvas array is allocated per object. The accumulation stays owned
    by :mod:`ciliascope.numerics.nucleus.geometry`.
    """

    centroids: dict[int, np.ndarray] = {}
    for object_id, bbox in masks.items():
        dense = np.asarray(bbox.dense, dtype=bool)
        if not dense.any():
            continue
        origin_row, origin_col = int(bbox.origin_yx[0]), int(bbox.origin_yx[1])
        row, col = _nucleus_geometry._object_crop_centroid(
            int(object_id), dense, origin_row, origin_col
        )
        centroids[int(object_id)] = np.array([row, col], dtype=np.float64)
    return centroids


def _extreme_pixel_in_group(
    label_rows: np.ndarray,
    label_cols: np.ndarray,
    point: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    """Return the ``[row, col]`` pixel of extreme squared distance to ``point``.

    ``mode == "nearest"`` selects the pixel of minimum squared distance,
    grouping all pixels within ``np.isclose`` of that minimum and breaking the
    tie by lowest row then lowest column. ``mode == "farthest"`` selects the
    pixel of maximum squared distance, breaking ties by ordering on the exact
    negated distance first, then lowest row, then lowest column. The two modes
    use different tie-break rules because their two callers do, and the rules
    are reproduced exactly rather than unified.
    """

    d2 = (label_rows - point[0]) ** 2 + (label_cols - point[1]) ** 2
    if mode == "nearest":
        min_d2 = float(d2.min())
        tied = np.flatnonzero(np.isclose(d2, min_d2))
        tie_order = np.lexsort((label_cols[tied], label_rows[tied]))
        best = tied[int(tie_order[0])]
    elif mode == "farthest":
        order = np.lexsort((label_cols, label_rows, -d2))
        best = int(order[0])
    else:
        raise ValueError(f"mode must be 'nearest' or 'farthest', got {mode!r}")
    return np.array([label_rows[best], label_cols[best]], dtype=np.float64)


def extreme_label_pixels_to_points(
    label_mask: np.ndarray,
    target_points: Mapping[int, np.ndarray],
    *,
    mode: str,
) -> dict[int, np.ndarray]:
    """Return each label pixel of extreme distance to its target point.

    Parameters
    ----------
    label_mask : numpy.ndarray
        2-D label image.
    target_points : mapping of int to numpy.ndarray
        Label id to its ``(row, col)`` target; ``None`` entries are skipped.
    mode : {"nearest", "farthest"}

    Returns
    -------
    dict of int to numpy.ndarray
        ``{label: array([row, col])}`` in ``float64`` for every targeted
        label present in the image.

    Raises
    ------
    ValueError
        If the image is not 2-D or ``mode`` is unknown.

    Notes
    -----
    Distances are squared Euclidean. ``"nearest"`` takes every pixel within
    ``numpy.isclose`` of the minimum and breaks the tie by lowest row, then
    lowest column. ``"farthest"`` takes the exact maximum and breaks ties by
    lowest row, then lowest column. The two rules differ because their two
    callers' rules differ, and each is reproduced exactly rather than
    unified. The canvas is scanned once and grouped by label id; results
    equal repeated per-label scans.
    """

    data = np.asarray(label_mask)
    if data.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {data.shape!r}")
    if mode not in ("nearest", "farthest"):
        raise ValueError(f"mode must be 'nearest' or 'farthest', got {mode!r}")
    targets = {
        int(label): np.asarray(point, dtype=np.float64).reshape(2)
        for label, point in target_points.items()
        if point is not None
    }
    if not targets:
        return {}

    rows, cols = np.nonzero(data)
    if rows.size == 0:
        return {}
    labels = data[rows, cols].astype(np.int64, copy=False)
    target_ids = np.fromiter(targets.keys(), dtype=np.int64)
    keep = np.isin(labels, target_ids)
    if not bool(np.any(keep)):
        return {}
    rows = rows[keep]
    cols = cols[keep]
    labels = labels[keep]

    order = np.argsort(labels, kind="stable")
    rows = rows[order]
    cols = cols[order]
    labels = labels[order]

    result: dict[int, np.ndarray] = {}
    start = 0
    while start < labels.size:
        label = int(labels[start])
        end = start + 1
        while end < labels.size and int(labels[end]) == label:
            end += 1
        label_rows = rows[start:end].astype(np.float64, copy=False)
        label_cols = cols[start:end].astype(np.float64, copy=False)
        result[label] = _extreme_pixel_in_group(
            label_rows, label_cols, targets[label], mode=mode
        )
        start = end
    return result


def nearest_label_pixels_to_points(
    label_mask: np.ndarray,
    target_points: Mapping[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Return each label pixel nearest to its corresponding target point.

    :func:`extreme_label_pixels_to_points` with ``mode="nearest"``.

    Parameters
    ----------
    label_mask : numpy.ndarray
    target_points : mapping of int to numpy.ndarray

    Returns
    -------
    dict of int to numpy.ndarray
    """

    return extreme_label_pixels_to_points(label_mask, target_points, mode="nearest")


def nearest_label_pixel_to_point(
    label_mask: np.ndarray,
    *,
    label_id: int,
    target_point: np.ndarray,
) -> np.ndarray | None:
    """Return the pixel of one label nearest to ``target_point``.

    Parameters
    ----------
    label_mask : numpy.ndarray
    label_id : int
    target_point : numpy.ndarray
        ``(row, col)``.

    Returns
    -------
    numpy.ndarray or None
        ``array([row, col])`` with the tie rule of
        :func:`extreme_label_pixels_to_points`; ``None`` when the label is
        absent.
    """

    return nearest_label_pixels_to_points(
        label_mask,
        {int(label_id): np.asarray(target_point, dtype=np.float64).reshape(2)},
    ).get(int(label_id))


def farthest_label_pixel_to_point(
    label_mask: np.ndarray,
    *,
    label_id: int,
    target_point: np.ndarray,
) -> np.ndarray | None:
    """Return the pixel of one label farthest from ``target_point``.

    Parameters
    ----------
    label_mask : numpy.ndarray
    label_id : int
    target_point : numpy.ndarray
        ``(row, col)``.

    Returns
    -------
    numpy.ndarray or None
        ``array([row, col])``; ``None`` when the label is absent. Ties on
        the maximum distance are broken by lowest row then lowest column,
        the rule of the cilium-tip selection that picks the mask pixel
        farthest from a reviewed basal base.
    """

    return extreme_label_pixels_to_points(
        label_mask,
        {int(label_id): np.asarray(target_point, dtype=np.float64).reshape(2)},
        mode="farthest",
    ).get(int(label_id))


def _pixel_in_bounds(mask: np.ndarray, row: int, col: int) -> bool:
    return 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]


def representative_object_pixel(
    label_mask: np.ndarray,
    object_id: int,
    *,
    preferred_seed: tuple[int, int] | None = None,
    fallback_object_mask: np.ndarray | BBoxMask | None = None,
) -> tuple[int, int] | None:
    """Return one ``(row, col)`` pixel that belongs to ``object_id``.

    Parameters
    ----------
    label_mask : numpy.ndarray
        2-D label image.
    object_id : int
    preferred_seed : tuple of int or None
        A stored selection seed, honoured when it lands on the object.
    fallback_object_mask : numpy.ndarray, BBoxMask, callable or None
        The object's own mask, consulted when the label image holds no pixel
        of it (the object was split out into the object-mask
        representation). A callable returning the mask (or ``None``) is
        called only then, so a full-canvas mask is materialised only when
        the label image misses.

    Returns
    -------
    tuple of int or None
        ``None`` when no pixel can be found.

    Notes
    -----
    Resolution order, honouring a stored selection seed before scanning:

    1. ``preferred_seed`` when it lands on ``object_id`` in ``label_mask``.
    2. The first set pixel of ``label_mask == object_id`` in row-major
       order.
    3. The fallback mask, the same way: ``preferred_seed`` if it lands on a
       set pixel, otherwise the first set pixel in row-major order.
    """

    data = np.asarray(label_mask)
    object_id = int(object_id)
    if preferred_seed is not None:
        row, col = int(preferred_seed[0]), int(preferred_seed[1])
        if _pixel_in_bounds(data, row, col) and int(data[row, col]) == object_id:
            return row, col
    rows, cols = np.nonzero(data == object_id)
    if rows.size == 0:
        fallback = (
            fallback_object_mask()
            if callable(fallback_object_mask)
            else fallback_object_mask
        )
        if fallback is None:
            return None
        if isinstance(fallback, BBoxMask):
            if preferred_seed is not None:
                row, col = int(preferred_seed[0]), int(preferred_seed[1])
                y0, x0 = fallback.origin_yx
                h, w = fallback.dense.shape
                local_y = row - y0
                local_x = col - x0
                if (
                    0 <= local_y < h
                    and 0 <= local_x < w
                    and bool(fallback.dense[local_y, local_x])
                ):
                    return row, col
            rows, cols = np.nonzero(fallback.dense)
            if rows.size == 0:
                return None
            return (
                int(rows[0]) + int(fallback.origin_yx[0]),
                int(cols[0]) + int(fallback.origin_yx[1]),
            )
        full = np.asarray(fallback, dtype=bool)
        if preferred_seed is not None:
            row, col = int(preferred_seed[0]), int(preferred_seed[1])
            if _pixel_in_bounds(full, row, col) and bool(full[row, col]):
                return row, col
        rows, cols = np.nonzero(full)
        if rows.size == 0:
            return None
    return int(rows[0]), int(cols[0])
