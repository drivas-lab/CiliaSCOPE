"""Nucleus and label-mask geometry.

Per-nucleus object features (area, second-moment ellipse, solidity,
centroid, nearest-neighbour spacing, distance to the frame, edge contact),
local nucleus counts within a radius, mean nearest-neighbour spacing and
density over a field, distances between centroids and between mask
boundaries, and cross-channel distances from a point to an object mask and
from each object in one label channel to the nearest object in another.

Label masks are 2-D ``int64`` arrays where ``0`` is background and each
positive value is one object; a negative value is rejected. Object masks
are 2-D (or a stack of 2-D) boolean arrays. Coordinates are ``(row, col)``
pixel indices, a pixel centre sitting at its integer coordinate. Results
are ordered by ascending label. Invalid input raises ``ValueError`` or
``TypeError``; each function's Raises section says which.

Notes
-----
Two distance models appear. Centroid distances are point-centre Euclidean
distances. Boundary distances use the square-union model: each foreground
pixel is the closed unit square centred at its lattice coordinate, so two
supports that share an edge or corner are distance zero, and the distance
between two masks is the shortest distance between their exposed faces.
"""

from __future__ import annotations

import math
import operator
from typing import NamedTuple

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.geometry import (
    SquareUnionFaces,
    boundary_faces,
    mean_nearest_neighbor,
    nearest_neighbor_distances,
    nearest_pixel_distance,
    square_union_distance,
)
from ciliascope.numerics.mask._validation import bool_mask
from ciliascope.numerics.mask.shape_descriptors import (
    MAX_EXACT_F64_INTEGER,
    ShapeDescriptorError,
    compute_shape_moments_um,
    compute_shape_solidity,
)
from ciliascope.numerics._text import float_text
from ciliascope.numerics.units import (
    px2_to_um2,
    px_to_um,
    validate_pixel_size_um,
)

__all__ = [
    "centroid_distance_um",
    "cross_channel_nearest_label_um",
    "cucilia_nearest_boundary_distance_um",
    "distance_to_image_edge_um",
    "label_centroids",
    "local_nucleus_counts",
    "local_nucleus_counts_from_masks",
    "mask_boundary_distance_um",
    "mean_nearest_neighbour_nucleus_distance",
    "mean_nearest_neighbour_nucleus_distance_from_object_crops",
    "nuclei_density",
    "nucleus_object_features",
    "nucleus_object_features_from_masks",
    "point_to_object_distance_um",
]

def _err_empty_extent(name: str) -> ValueError:
    return ValueError(f"{name} mask must have non-zero row and column extent")


def _err_empty_foreground(name: str) -> ValueError:
    return ValueError(f"{name} mask must contain at least one foreground pixel")


def _err_non_finite(operation: str) -> ValueError:
    return ValueError(f"{operation} produced a non-finite value")


def _err_area_not_exact(label: int, pixels: int) -> ValueError:
    return ValueError(
        f"nucleus label {label} visible area {pixels} px^2 is too large to represent "
        "exactly as float64"
    )


def _err_non_positive_label(label: int) -> ValueError:
    return ValueError(f"nucleus object label must be positive, got {label}")


def _err_duplicate_label(label: int) -> ValueError:
    return ValueError(f"nucleus object label {label} appears more than once")


def _err_shape_mismatch(first_name, first_shape, second_name, second_shape) -> ValueError:
    return ValueError(
        f"{first_name} mask shape {tuple(first_shape)} must equal {second_name} mask shape "
        f"{tuple(second_shape)}"
    )


def _shape_error_to_nucleus(
    error: ShapeDescriptorError, label: int, operation: str
) -> ValueError:
    if error.kind == "empty_mask":
        return _err_empty_extent("nucleus")
    if error.kind == "no_foreground":
        return _err_empty_foreground("nucleus object")
    if error.kind == "area_not_exactly_representable":
        return _err_area_not_exact(label, error.pixels)
    return _err_non_finite(operation)


# ----------------------------------------------------------------------------
# Input marshalling
# ----------------------------------------------------------------------------


def _label_mask(label_mask) -> np.ndarray:
    array = np.asarray(label_mask)
    if array.dtype != np.int64 or array.ndim != 2:
        raise TypeError(
            "label mask must be an int64 numpy.ndarray with shape (H, W), "
            f"got dtype {array.dtype} with {array.ndim} dimensions"
        )
    return array


def _ids_and_masks(nucleus_ids, object_masks) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(nucleus_ids)
    masks = np.asarray(object_masks)
    if ids.dtype != np.int64 or ids.ndim != 1:
        raise TypeError("nucleus_ids must be an int64 numpy.ndarray with shape (N,)")
    if masks.dtype != np.bool_ or masks.ndim != 3:
        raise TypeError("object_masks must be a bool numpy.ndarray with shape (N, H, W)")
    if ids.shape[0] != masks.shape[0]:
        raise ValueError(
            f"nucleus_ids length {ids.shape[0]} must match object_masks first dimension "
            f"{masks.shape[0]}"
        )
    return ids, masks


def _centroid_pair(centroid, name: str) -> tuple[float, float]:
    array = np.asarray(centroid, dtype=np.float64).reshape(-1)
    if array.size != 2:
        raise ValueError(
            f"{name} centroid must be a float64 numpy.ndarray with shape (2,), got length "
            f"{array.size}"
        )
    return float(array[0]), float(array[1])


def _count_argument(value, name: str) -> int:
    integer = operator.index(value)
    if integer < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {integer}")
    return integer


def _validate_label_extent(label_mask: np.ndarray) -> None:
    if label_mask.shape[0] == 0 or label_mask.shape[1] == 0:
        raise _err_empty_extent("nucleus")


def _validate_bool_extent(mask: np.ndarray, name: str) -> None:
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise _err_empty_extent(name)


def _validate_labels_nonnegative(label_mask: np.ndarray) -> None:
    negative = label_mask < 0
    if negative.any():
        flat = int(np.argmax(negative.ravel()))
        row, col = divmod(flat, label_mask.shape[1])
        raise ValueError(
            f"nucleus label mask contains negative label {int(label_mask[row, col])} at "
            f"({row}, {col})"
        )


# ----------------------------------------------------------------------------
# Per-label accumulation
# ----------------------------------------------------------------------------


@cached_njit
def _accumulate_labels(flat_index, inverse, label_count, cols):
    """Per-label pixel count, row and column sums and bounds, in row-major order.

    ``flat_index`` lists the foreground pixels in ascending row-major order
    and ``inverse`` the index of each one's label. Coordinates are summed
    one pixel at a time in that order.
    """
    count = np.zeros(label_count, dtype=np.int64)
    row_sum = np.zeros(label_count, dtype=np.float64)
    col_sum = np.zeros(label_count, dtype=np.float64)
    min_row = np.full(label_count, np.iinfo(np.int64).max, dtype=np.int64)
    max_row = np.zeros(label_count, dtype=np.int64)
    min_col = np.full(label_count, np.iinfo(np.int64).max, dtype=np.int64)
    max_col = np.zeros(label_count, dtype=np.int64)
    for index in range(flat_index.size):
        label = inverse[index]
        row = flat_index[index] // cols
        col = flat_index[index] % cols
        count[label] += 1
        row_sum[label] += float(row)
        col_sum[label] += float(col)
        if row < min_row[label]:
            min_row[label] = row
        if row > max_row[label]:
            max_row[label] = row
        if col < min_col[label]:
            min_col[label] = col
        if col > max_col[label]:
            max_col[label] = col
    return count, row_sum, col_sum, min_row, max_row, min_col, max_col


@cached_njit
def _accumulate_object(mask, origin_row, origin_col):
    """Pixel count, origin-lifted row and column sums and bounds of one boolean mask.

    Each pixel's canvas coordinate (``origin + index``) is summed in
    row-major order, the same sequence of additions as a scan of the full
    canvas, so a crop and its canvas give the same centroid bit for bit.
    """
    rows, cols = mask.shape
    count = 0
    row_sum = 0.0
    col_sum = 0.0
    min_row = rows
    max_row = 0
    min_col = cols
    max_col = 0
    for row in range(rows):
        for col in range(cols):
            if mask[row, col]:
                count += 1
                row_sum += float(origin_row + row)
                col_sum += float(origin_col + col)
                if row < min_row:
                    min_row = row
                if row > max_row:
                    max_row = row
                if col < min_col:
                    min_col = col
                if col > max_col:
                    max_col = col
    return count, row_sum, col_sum, min_row, max_row, min_col, max_col


class _LabelTable(NamedTuple):
    labels: list[int]
    count: list[int]
    row_sum: list[float]
    col_sum: list[float]
    min_row: list[int]
    max_row: list[int]
    min_col: list[int]
    max_col: list[int]


def _label_table(label_mask: np.ndarray) -> _LabelTable:
    """Accumulate every positive label of a label mask (negatives already rejected)."""
    flat_index = np.flatnonzero(label_mask)
    values = label_mask.ravel()[flat_index]
    labels, inverse = np.unique(values, return_inverse=True)
    accumulated = _accumulate_labels(
        flat_index.astype(np.int64),
        inverse.astype(np.int64).reshape(-1),
        labels.size,
        label_mask.shape[1],
    )
    return _LabelTable(labels.tolist(), *(array.tolist() for array in accumulated))


def _finite_centroid(row_sum: float, col_sum: float, count: float, operation: str):
    centroid_row = row_sum / count
    centroid_col = col_sum / count
    if not (math.isfinite(centroid_row) and math.isfinite(centroid_col)):
        raise _err_non_finite(operation)
    return centroid_row, centroid_col


# ----------------------------------------------------------------------------
# Distance to the frame
# ----------------------------------------------------------------------------


def _distance_to_image_edge_um(
    row: float, col: float, image_rows: int, image_cols: int, pixel_size_um: float
) -> float:
    if image_rows == 0 or image_cols == 0:
        raise ValueError(
            f"image dimensions must be positive for density, got rows={image_rows}, "
            f"cols={image_cols}"
        )
    if not (math.isfinite(row) and math.isfinite(col)):
        raise ValueError("image-edge query centroid coordinates must be finite")
    top = row + 0.5
    bottom = float(image_rows) - 0.5 - row
    left = col + 0.5
    right = float(image_cols) - 0.5 - col
    nearest = min(min(min(top, bottom), left), right)
    if nearest < 0.0:
        raise ValueError(
            f"point ({float_text(row)}, {float_text(col)}) lies outside the "
            f"{image_rows}x{image_cols} image extent"
        )
    distance_um = px_to_um(nearest, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("distance to image edge unit conversion")
    return distance_um


def distance_to_image_edge_um(
    centroid_yx, image_rows: int, image_cols: int, pixel_size_um: float
) -> float:
    """Continuous distance from a point to the nearest image border, in micrometres.

    This is the ``centroid_boundary_distance_um`` of a nucleus feature, the
    input both field-of-view edge corrections
    (:mod:`ciliascope.numerics.nucleus.spatial_edge`) consume.

    Parameters
    ----------
    centroid_yx
        ``(row, col)`` point in pixel coordinates.
    image_rows, image_cols : int
        Image dimensions in pixels, positive.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Distance in micrometres.

    Raises
    ------
    TypeError
        If an image dimension is not an integer.
    ValueError
        For a point that does not have two coordinates or lies outside the
        physical extent, a non-finite coordinate, a zero or negative image
        dimension, an invalid pixel size, or a non-finite result.

    Notes
    -----
    A pixel centre sits at its integer coordinate and the physical image
    occupies the square ``[-0.5, rows - 0.5] x [-0.5, cols - 0.5]``, so a point
    ``(r, c)`` has four cardinal edge distances ``r + 0.5``,
    ``rows - 0.5 - r``, ``c + 0.5`` and ``cols - 0.5 - c``; the result is the
    minimum, scaled by the pixel size. A point on the outermost pixel row or
    column is therefore half a pixel from the border, not zero: the
    continuous counterpart of a nucleus's ``touches_image_edge`` flag.
    """
    row, col = _centroid_pair(centroid_yx, "centroid")
    image_rows = _count_argument(image_rows, "image_rows")
    image_cols = _count_argument(image_cols, "image_cols")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _distance_to_image_edge_um(row, col, image_rows, image_cols, pixel_size_um)


# ----------------------------------------------------------------------------
# Per-nucleus object features
# ----------------------------------------------------------------------------


def _feature(
    label: int,
    count: int,
    row_sum: float,
    col_sum: float,
    bounds: tuple[int, int, int, int],
    object_mask: np.ndarray,
    image_rows: int,
    image_cols: int,
    pixel_size_um: float,
) -> dict:
    """One feature row from an object's accumulated sums and its tight crop."""
    min_row, max_row, min_col, max_col = bounds
    if count > MAX_EXACT_F64_INTEGER:
        raise _err_area_not_exact(label, count)
    area_px = float(count)
    area_um2 = px2_to_um2(area_px, pixel_size_um)
    if not (math.isfinite(area_um2) and area_um2 >= 0.0):
        raise _err_non_finite("nucleus visible-area unit conversion")
    centroid_row, centroid_col = _finite_centroid(row_sum, col_sum, area_px, "nucleus centroid")
    touches_top = min_row == 0
    touches_bottom = max_row + 1 == image_rows
    touches_left = min_col == 0
    touches_right = max_col + 1 == image_cols
    try:
        moments = compute_shape_moments_um(object_mask, pixel_size_um)
    except ShapeDescriptorError as error:
        raise _shape_error_to_nucleus(error, label, "nucleus second-moment ellipse") from None
    try:
        solidity = compute_shape_solidity(object_mask)
    except ShapeDescriptorError as error:
        raise _shape_error_to_nucleus(error, label, "nucleus solidity") from None
    boundary_distance_um = _distance_to_image_edge_um(
        centroid_row, centroid_col, image_rows, image_cols, pixel_size_um
    )
    return {
        "label": int(label),
        "visible_area_px": area_px,
        "visible_area_um2": float(area_um2),
        "axis_major_length_um": moments.axis_major_length_um,
        "axis_minor_length_um": moments.axis_minor_length_um,
        "eccentricity": moments.eccentricity,
        "solidity": solidity,
        "centroid_row_px": centroid_row,
        "centroid_col_px": centroid_col,
        "nearest_neighbour_distance_um": None,
        "centroid_boundary_distance_um": boundary_distance_um,
        "touches_image_edge": touches_top or touches_bottom or touches_left or touches_right,
        "touches_top_edge": touches_top,
        "touches_bottom_edge": touches_bottom,
        "touches_left_edge": touches_left,
        "touches_right_edge": touches_right,
    }


def _assign_nearest_neighbour_distances(features: list[dict], pixel_size_um: float) -> None:
    """Fill each feature's centroid-to-nearest-other-centroid distance in micrometres."""
    if len(features) < 2:
        return
    points = np.array(
        [[feature["centroid_row_px"], feature["centroid_col_px"]] for feature in features],
        dtype=np.float64,
    )
    nearest_px = nearest_neighbor_distances(points)
    if nearest_px is None:
        raise _err_non_finite("per-nucleus nearest-neighbour distance")
    for feature, distance_px in zip(features, nearest_px.tolist()):
        distance_um = px_to_um(distance_px, pixel_size_um)
        if not math.isfinite(distance_um):
            raise _err_non_finite("per-nucleus nearest-neighbour unit conversion")
        feature["nearest_neighbour_distance_um"] = distance_um


def nucleus_object_features(label_mask, pixel_size_um: float) -> list[dict]:
    """Per-nucleus features of a label mask, one dict per positive label in ascending order.

    The geometry describes the visible part of the nucleus only; a nucleus
    cut by the frame reports its truncated area and ellipse.

    Parameters
    ----------
    label_mask
        2-D int64 label mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    list of dict
        Keys: ``label``; ``visible_area_px`` and ``visible_area_um2``, the
        pixel count in the frame; ``axis_major_length_um``,
        ``axis_minor_length_um`` and ``eccentricity`` of the second-moment
        ellipse and ``solidity`` (scikit-image regionprops conventions, see
        :mod:`ciliascope.numerics.mask.shape_descriptors`);
        ``centroid_row_px`` and ``centroid_col_px`` (the mean pixel
        coordinate, summed in row-major order);
        ``nearest_neighbour_distance_um``, the centroid distance to the
        nearest other nucleus in the field (``None`` with fewer than two
        nuclei); ``centroid_boundary_distance_um``
        (:func:`distance_to_image_edge_um`); and the edge-contact flags
        ``touches_image_edge`` and ``touches_{top,bottom,left,right}_edge``,
        true when any pixel of the nucleus lies on that frame row or column.

    Raises
    ------
    TypeError
        If ``label_mask`` is not a 2-D int64 array.
    ValueError
        For an empty extent, a negative label, an invalid pixel size, an area
        above 2**53 pixels, or a non-finite result.
    """
    label_mask = _label_mask(label_mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_label_extent(label_mask)
    _validate_labels_nonnegative(label_mask)
    image_rows, image_cols = label_mask.shape
    table = _label_table(label_mask)
    features = []
    for index, label in enumerate(table.labels):
        bounds = (
            table.min_row[index],
            table.max_row[index],
            table.min_col[index],
            table.max_col[index],
        )
        object_mask = (
            label_mask[bounds[0] : bounds[1] + 1, bounds[2] : bounds[3] + 1] == label
        )
        features.append(
            _feature(
                label,
                table.count[index],
                table.row_sum[index],
                table.col_sum[index],
                bounds,
                object_mask,
                image_rows,
                image_cols,
                pixel_size_um,
            )
        )
    _assign_nearest_neighbour_distances(features, pixel_size_um)
    return features


def nucleus_object_features_from_masks(nucleus_ids, object_masks, pixel_size_um: float) -> list[dict]:
    """Per-nucleus features from a stack of per-object boolean masks.

    Objects may overlap, which a single label mask cannot express.

    Parameters
    ----------
    nucleus_ids
        ``(N,)`` int64 array of positive, unique ids, one per mask.
    object_masks
        ``(N, H, W)`` boolean array, every mask on the same canvas and
        holding at least one foreground pixel.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    list of dict
        The dicts of :func:`nucleus_object_features`, ordered by ascending
        id; the nearest-neighbour distances are taken over all objects
        together.

    Raises
    ------
    TypeError
        If ``nucleus_ids`` is not 1-D int64 or ``object_masks`` not 3-D
        boolean.
    ValueError
        For mismatched lengths, a non-positive or repeated id, an empty mask
        or extent, an invalid pixel size, an area above 2**53 pixels, or a
        non-finite result.
    """
    ids, masks = _ids_and_masks(nucleus_ids, object_masks)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    by_label: dict[int, dict] = {}
    for label, mask in zip(ids.tolist(), masks):
        if label <= 0:
            raise _err_non_positive_label(label)
        if label in by_label:
            raise _err_duplicate_label(label)
        _validate_bool_extent(mask, "nucleus object")
        image_rows, image_cols = mask.shape
        mask = np.ascontiguousarray(mask)
        count, row_sum, col_sum, min_row, max_row, min_col, max_col = _accumulate_object(mask, 0, 0)
        if count == 0:
            raise _err_empty_foreground("nucleus object")
        object_mask = mask[min_row : max_row + 1, min_col : max_col + 1]
        by_label[label] = _feature(
            label,
            count,
            row_sum,
            col_sum,
            (min_row, max_row, min_col, max_col),
            object_mask,
            image_rows,
            image_cols,
            pixel_size_um,
        )
    features = [by_label[label] for label in sorted(by_label)]
    _assign_nearest_neighbour_distances(features, pixel_size_um)
    return features


# ----------------------------------------------------------------------------
# Centroids and distances
# ----------------------------------------------------------------------------


def _label_centroid_map(label_mask: np.ndarray) -> dict[int, tuple[float, float]]:
    _validate_labels_nonnegative(label_mask)
    table = _label_table(label_mask)
    centroids = {}
    for index, label in enumerate(table.labels):
        count = table.count[index]
        if count > MAX_EXACT_F64_INTEGER:
            raise _err_area_not_exact(label, count)
        centroids[label] = _finite_centroid(
            table.row_sum[index], table.col_sum[index], float(count), "label centroid"
        )
    return centroids


def label_centroids(label_mask) -> dict[int, np.ndarray]:
    """Area centroid of every positive label, as ``{label: array([row, col])}``.

    Parameters
    ----------
    label_mask
        2-D int64 label mask.

    Returns
    -------
    dict of int to numpy.ndarray
        Keys ascend. Each centroid is the mean pixel coordinate of the label,
        summed in float64 in row-major order. A mask with no positive label
        gives ``{}``.

    Raises
    ------
    TypeError
        If ``label_mask`` is not a 2-D int64 array.
    ValueError
        For a negative label, an area above 2**53 pixels, or a non-finite
        centroid.
    """
    label_mask = _label_mask(label_mask)
    return {
        label: np.array([row, col], dtype=np.float64)
        for label, (row, col) in _label_centroid_map(label_mask).items()
    }


def _centroid_distance_um(a, b, pixel_size_um: float) -> float:
    if not (math.isfinite(a[0]) and math.isfinite(a[1])):
        raise ValueError("first centroid coordinates must be finite")
    if not (math.isfinite(b[0]) and math.isfinite(b[1])):
        raise ValueError("second centroid coordinates must be finite")
    d_row = a[0] - b[0]
    d_col = a[1] - b[1]
    distance_px = math.sqrt(d_row * d_row + d_col * d_col)
    if not math.isfinite(distance_px):
        raise _err_non_finite("centroid distance")
    distance_um = px_to_um(distance_px, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("centroid distance unit conversion")
    return distance_um


def centroid_distance_um(centroid_a, centroid_b, pixel_size_um: float) -> float:
    """Euclidean distance between two ``(row, col)`` centroids, in micrometres.

    Parameters
    ----------
    centroid_a, centroid_b
        ``(row, col)`` points in pixel coordinates.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Distance in micrometres.

    Raises
    ------
    ValueError
        For a point without two coordinates, a non-finite coordinate, an
        invalid pixel size, or a non-finite result.
    """
    first = _centroid_pair(centroid_a, "first")
    second = _centroid_pair(centroid_b, "second")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _centroid_distance_um(first, second, pixel_size_um)


def mask_boundary_distance_um(first_mask, second_mask, pixel_size_um: float) -> float:
    """Shortest boundary-to-boundary distance between two boolean masks, in micrometres.

    The two masks are any pair of pixel supports; nothing assumes a cilium
    or a nucleus, so the cilium-to-parent-nucleus boundary column and any
    other channel pair use the same primitive.

    Parameters
    ----------
    first_mask, second_mask
        2-D boolean masks of the same shape, each with at least one
        foreground pixel.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Distance in micrometres.

    Raises
    ------
    TypeError
        If a mask is not boolean.
    ValueError
        For a mask that is not 2-D, has zero extent or no foreground, masks
        of different shapes, an invalid pixel size, or a non-finite result.

    Notes
    -----
    Square-union model: each foreground pixel is the closed unit square
    centred at its lattice coordinate, and the value is the shortest
    Euclidean distance between any exposed face of the first mask's union
    and any exposed face of the second's, scaled by the pixel size.
    Intersecting boundaries have zero distance, including shared edges and
    corners. Strict containment can have positive boundary separation even
    though the foreground supports overlap.
    """
    first_mask = bool_mask(first_mask, "first mask")
    second_mask = bool_mask(second_mask, "second mask")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_bool_extent(first_mask, "first")
    _validate_bool_extent(second_mask, "second")
    if first_mask.shape != second_mask.shape:
        raise _err_shape_mismatch("first", first_mask.shape, "second", second_mask.shape)
    if not first_mask.any():
        raise _err_empty_foreground("first")
    if not second_mask.any():
        raise _err_empty_foreground("second")
    distance_px = square_union_distance(boundary_faces(first_mask), boundary_faces(second_mask))
    if distance_px is None:
        raise _err_non_finite("boundary distance")
    distance_um = px_to_um(distance_px, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("boundary distance unit conversion")
    return distance_um


def _inner_boundary_pixels(label_mask: np.ndarray, label: int) -> np.ndarray:
    """``(row, col)`` of each ``label`` pixel with an in-bounds 4-neighbour of another label.

    The image edge alone does not make a pixel a boundary pixel, which is the
    convention of ``skimage.segmentation.find_boundaries(..., mode="inner")``.
    """
    inside = label_mask == label
    differs = np.zeros_like(inside)
    differs[1:, :] |= label_mask[:-1, :] != label
    differs[:-1, :] |= label_mask[1:, :] != label
    differs[:, 1:] |= label_mask[:, :-1] != label
    differs[:, :-1] |= label_mask[:, 1:] != label
    return np.argwhere(inside & differs)


def cucilia_nearest_boundary_distance_um(
    cilium_mask, nucleus_label_mask, pixel_size_um: float
) -> float:
    """CU Cilia's cilium-to-nucleus distance for a cilium mask, in micrometres.

    It differs from the square-union boundary distance CiliaSCOPE reports
    for a cilium and its parent nucleus (:func:`mask_boundary_distance_um`),
    and exists so measurements can be compared with CU Cilia's.

    Parameters
    ----------
    cilium_mask
        2-D boolean cilium mask with at least one foreground pixel.
    nucleus_label_mask
        2-D int64 nucleus label mask of the same shape, with at least one
        positive label.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Distance in micrometres.

    Raises
    ------
    TypeError
        If ``cilium_mask`` is not boolean or ``nucleus_label_mask`` not a
        2-D int64 array.
    ValueError
        For an empty extent or foreground, mismatched shapes, a negative
        label, no positive label or no inner-boundary pixel, an invalid pixel
        size, or a non-finite result.

    Notes
    -----
    CU Cilia records each cilium detection as its bounding-box centre and
    measures the Euclidean distance from that centre to the nearest
    inner-boundary pixel (``find_boundaries(..., mode="inner")``) of any
    nucleus. This reproduces that convention: the centre is the midpoint of
    the cilium mask's pixel extent, ``(row_start + row_end_exclusive) / 2``
    and likewise for columns, and the boundary is taken across every
    positive nucleus label.
    """
    cilium_mask = bool_mask(cilium_mask, "cilium mask")
    nucleus_label_mask = _label_mask(nucleus_label_mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_bool_extent(cilium_mask, "cilium")
    _validate_label_extent(nucleus_label_mask)
    if cilium_mask.shape != nucleus_label_mask.shape:
        raise _err_shape_mismatch(
            "cilium", cilium_mask.shape, "nucleus", nucleus_label_mask.shape
        )
    _validate_labels_nonnegative(nucleus_label_mask)
    rows = np.flatnonzero(cilium_mask.any(axis=1))
    cols = np.flatnonzero(cilium_mask.any(axis=0))
    if rows.size == 0:
        raise _err_empty_foreground("cilium")
    centre_row = 0.5 * float(int(rows[0]) + int(rows[-1]) + 1)
    centre_col = 0.5 * float(int(cols[0]) + int(cols[-1]) + 1)
    labels = np.unique(nucleus_label_mask[nucleus_label_mask > 0])
    if labels.size == 0:
        raise ValueError("nucleus label mask must contain at least one positive label")
    boundary = np.concatenate(
        [_inner_boundary_pixels(nucleus_label_mask, int(label)) for label in labels]
    ).astype(np.float64)
    distance_px = nearest_pixel_distance(centre_row, centre_col, boundary)
    if distance_px is None:
        if boundary.shape[0] == 0:
            raise ValueError("nucleus label mask produced no CU Cilia inner-boundary pixels")
        raise _err_non_finite("CU Cilia nearest-boundary distance")
    distance_um = px_to_um(distance_px, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("CU Cilia nearest-boundary unit conversion")
    return distance_um


_POINT_MASK_MODES = ("nearest_foreground", "nearest_boundary")


def _point_mask_mode(mode: str) -> str:
    if mode not in _POINT_MASK_MODES:
        raise ValueError(
            f"mode must be 'nearest_foreground' or 'nearest_boundary', got \"{mode}\""
        )
    return mode


def _bool_inner_boundary_pixels(mask: np.ndarray) -> np.ndarray:
    """``(row, col)`` of each foreground pixel with an in-bounds background 4-neighbour.

    Row-major order. The image edge alone does not make a pixel a boundary
    pixel, the same convention as :func:`_inner_boundary_pixels` for a label.
    """
    background_neighbour = np.zeros_like(mask)
    background_neighbour[1:, :] |= ~mask[:-1, :]
    background_neighbour[:-1, :] |= ~mask[1:, :]
    background_neighbour[:, 1:] |= ~mask[:, :-1]
    background_neighbour[:, :-1] |= ~mask[:, 1:]
    return np.argwhere(mask & background_neighbour)


def point_to_object_distance_um(point_yx, mask, mode: str, pixel_size_um: float) -> float:
    """Distance from a query point to the nearest pixel of an object mask, in micrometres.

    Point-centre metric: each pixel is a point at its lattice centre. The
    mask is any binary object, with no cilium or nucleus assumption, so the
    same primitive answers cross-channel questions such as the distance from
    a punctum centroid in one channel to the nearest cilium base in another.

    Parameters
    ----------
    point_yx
        ``(row, col)`` query point in pixel coordinates.
    mask
        2-D boolean object mask with at least one foreground pixel.
    mode : str
        The pixel set measured against. ``"nearest_foreground"``: any
        foreground pixel, so a query on a foreground pixel is distance zero.
        ``"nearest_boundary"``: an inner-boundary pixel, a foreground pixel
        with an in-bounds background 4-neighbour (the image edge alone does
        not make a boundary, the CU Cilia inner-boundary convention), so a
        query inside a solid object measures to the object's edge, not zero.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Distance in micrometres.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        For an unknown ``mode``, a point without two finite coordinates, a
        mask that is not 2-D or has zero extent or no foreground, a mask that
        fills the whole array under ``"nearest_boundary"`` (it has no inner
        boundary), an invalid pixel size, or a non-finite result.
    """
    row, col = _centroid_pair(point_yx, "query")
    mask = bool_mask(mask, "object mask")
    mode = _point_mask_mode(mode)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_bool_extent(mask, "object")
    if not (math.isfinite(row) and math.isfinite(col)):
        raise ValueError("query point centroid coordinates must be finite")
    if not mask.any():
        raise _err_empty_foreground("object")
    if mode == "nearest_foreground":
        pixels = np.argwhere(mask)
    else:
        pixels = _bool_inner_boundary_pixels(mask)
    # A non-empty foreground with no boundary pixel means the object fills the
    # array: no in-bounds background neighbour exists anywhere.
    if pixels.shape[0] == 0:
        raise ValueError(
            "object mask fills the image with no in-bounds background, so it has no inner "
            "boundary to measure against"
        )
    distance_px = nearest_pixel_distance(row, col, pixels.astype(np.float64))
    if distance_px is None:
        raise _err_non_finite("point-to-object distance")
    distance_um = px_to_um(distance_px, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("point-to-object distance unit conversion")
    return distance_um


def _mean_nearest_neighbour_from_centroids(centroids, pixel_size_um: float) -> float | None:
    if len(centroids) < 2:
        return None
    points = np.array(centroids, dtype=np.float64)
    if not np.all(np.isfinite(points)):
        raise _err_non_finite("mean nearest-neighbour distance")
    mean_px = mean_nearest_neighbor(points)
    if mean_px is None:
        raise _err_non_finite("mean nearest-neighbour distance")
    mean_um = px_to_um(mean_px, pixel_size_um)
    if not math.isfinite(mean_um):
        raise _err_non_finite("mean nearest-neighbour unit conversion")
    return mean_um


def mean_nearest_neighbour_nucleus_distance(label_mask, pixel_size_um: float) -> float | None:
    """Field mean of each nucleus centroid's distance to its nearest other centroid, in um.

    This is the uncorrected field mean; neighbours outside the frame are
    unobserved (see :mod:`ciliascope.numerics.nucleus.spatial_edge`).

    Parameters
    ----------
    label_mask
        2-D int64 label mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or None
        Mean distance in micrometres; ``None`` with fewer than two nuclei.

    Raises
    ------
    TypeError
        If ``label_mask`` is not a 2-D int64 array.
    ValueError
        For an empty extent, a negative label, an invalid pixel size, an area
        above 2**53 pixels, or a non-finite result.

    Notes
    -----
    Centroids are taken in ascending label order and the per-nucleus
    distances summed in that order.
    """
    label_mask = _label_mask(label_mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_label_extent(label_mask)
    centroids = list(_label_centroid_map(label_mask).values())
    return _mean_nearest_neighbour_from_centroids(centroids, pixel_size_um)


def _object_crop_centroid(label: int, crop: np.ndarray, origin_row: int, origin_col: int):
    _validate_bool_extent(crop, "nucleus object")
    count, row_sum, col_sum, *_ = _accumulate_object(
        np.ascontiguousarray(crop), origin_row, origin_col
    )
    if count == 0:
        raise _err_empty_foreground("nucleus object")
    if count > MAX_EXACT_F64_INTEGER:
        raise _err_area_not_exact(label, count)
    return _finite_centroid(row_sum, col_sum, float(count), "nucleus object centroid")


def mean_nearest_neighbour_nucleus_distance_from_object_crops(
    objects, pixel_size_um: float
) -> float | None:
    """Mean nearest-neighbour centroid distance from per-object bounding-box crops, in um.

    Parameters
    ----------
    objects
        Iterable of ``(label, origin_row, origin_col, crop)`` tuples:
        ``label`` a positive, unique integer, the origins non-negative
        integers, and ``crop`` a non-empty 2-D boolean mask whose pixel
        ``(i, j)`` sits at canvas ``(origin_row + i, origin_col + j)``.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or None
        Mean distance in micrometres; ``None`` with fewer than two objects.

    Raises
    ------
    TypeError
        If a label or origin is not an integer, or a crop is not boolean.
    ValueError
        For a crop that is not 2-D or is empty, a negative origin, a
        non-positive or repeated label, an invalid pixel size, an area above
        2**53 pixels, or a non-finite result.

    Notes
    -----
    Each centroid sums canvas coordinates pixel by pixel in row-major order,
    so it equals the label-mask path's centroid bit for bit and no crop is
    inflated to canvas size. The field mean sums the per-object distances in
    the order ``objects`` is given; pass them in ascending label order to
    reproduce :func:`mean_nearest_neighbour_nucleus_distance` exactly.
    """
    entries = []
    for item in objects:
        label, origin_row, origin_col, crop = item
        label = operator.index(label)
        origin_row = operator.index(origin_row)
        origin_col = operator.index(origin_col)
        crop = bool_mask(crop, "object crop mask")
        if origin_row < 0:
            raise ValueError(f"object crop origin row {origin_row} must be non-negative")
        if origin_col < 0:
            raise ValueError(f"object crop origin column {origin_col} must be non-negative")
        entries.append((label, origin_row, origin_col, crop))
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    seen: set[int] = set()
    centroids = []
    for label, origin_row, origin_col, crop in entries:
        if label <= 0:
            raise _err_non_positive_label(label)
        if label in seen:
            raise _err_duplicate_label(label)
        seen.add(label)
        centroids.append(_object_crop_centroid(label, crop, origin_row, origin_col))
    return _mean_nearest_neighbour_from_centroids(centroids, pixel_size_um)


def nuclei_density(
    total_nuclei: int, image_rows: int, image_cols: int, pixel_size_um: float
) -> float:
    """Nuclei per square micrometre of imaged field: ``count / (rows * cols * pixel_size^2)``.

    Parameters
    ----------
    total_nuclei : int
        Number of nuclei, non-negative and at most the pixel count.
    image_rows, image_cols : int
        Image dimensions in pixels, positive.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Density in nuclei per square micrometre.

    Raises
    ------
    TypeError
        If a count or dimension is not an integer.
    ValueError
        For a negative count or dimension, a zero dimension, a count above
        the pixel count, a count or pixel count above 2**53 (both must be
        exactly representable as float64 so the quotient is of exact
        integers), an invalid pixel size, or a non-finite result.
    """
    total_nuclei = _count_argument(total_nuclei, "total_nuclei")
    image_rows = _count_argument(image_rows, "image_rows")
    image_cols = _count_argument(image_cols, "image_cols")
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    if image_rows == 0 or image_cols == 0:
        raise ValueError(
            f"image dimensions must be positive for density, got rows={image_rows}, "
            f"cols={image_cols}"
        )
    image_pixels = image_rows * image_cols
    if image_pixels > MAX_EXACT_F64_INTEGER:
        raise ValueError(
            f"image area {image_pixels} px is too large to represent exactly as float64"
        )
    if total_nuclei > image_pixels:
        raise ValueError(
            f"nucleus count {total_nuclei} cannot exceed image area {image_pixels} px"
        )
    if total_nuclei > MAX_EXACT_F64_INTEGER:
        raise ValueError(
            f"nucleus count {total_nuclei} is too large to represent exactly as float64"
        )
    image_area_um2 = px2_to_um2(float(image_pixels), pixel_size_um)
    if not math.isfinite(image_area_um2) or image_area_um2 <= 0.0:
        raise _err_non_finite("image-area conversion")
    density = float(total_nuclei) / image_area_um2
    if not (math.isfinite(density) and density >= 0.0):
        raise _err_non_finite("nucleus density")
    return density


# ----------------------------------------------------------------------------
# Local nucleus counts
# ----------------------------------------------------------------------------

_DISTANCE_MODES = ("centroid_to_centroid", "boundary_to_boundary")


class _LocalGeometry(NamedTuple):
    label: int
    centroid_row_px: float
    centroid_col_px: float
    faces: SquareUnionFaces | None


def _distance_mode(mode: str) -> str:
    if mode not in _DISTANCE_MODES:
        raise ValueError(
            "distance_mode must be 'centroid_to_centroid' or 'boundary_to_boundary', got "
            f"\"{mode}\""
        )
    return mode


def _local_radius_um(radius_um: float) -> float:
    value = float(radius_um)
    if not math.isfinite(value):
        raise ValueError(
            f"local nucleus count radius must be finite, got {float_text(value)}"
        )
    return value


def _validate_local_radius(radius_um: float) -> None:
    if radius_um < 0.0:
        raise ValueError(
            "local nucleus count radius must be finite and non-negative, got "
            f"{float_text(radius_um)}"
        )


def _shift_faces(faces: SquareUnionFaces, d_row: int, d_col: int) -> SquareUnionFaces:
    """Translate a face set by an integer pixel offset; exact on half-integer faces."""
    horizontal = faces.horizontal + np.array([d_row, d_col, d_col], dtype=np.float64)
    vertical = faces.vertical + np.array([d_col, d_row, d_row], dtype=np.float64)
    return SquareUnionFaces(horizontal, vertical)


def _local_distance_um(
    first: _LocalGeometry, second: _LocalGeometry, pixel_size_um: float, mode: str
) -> float:
    if mode == "centroid_to_centroid":
        return _centroid_distance_um(
            (first.centroid_row_px, first.centroid_col_px),
            (second.centroid_row_px, second.centroid_col_px),
            pixel_size_um,
        )
    distance_px = square_union_distance(first.faces, second.faces)
    if distance_px is None:
        raise _err_non_finite("local nucleus boundary distance")
    distance_um = px_to_um(distance_px, pixel_size_um)
    if not math.isfinite(distance_um):
        raise _err_non_finite("local nucleus boundary-distance unit conversion")
    return distance_um


def _local_counts(
    geometries: list[_LocalGeometry],
    pixel_size_um: float,
    radius_um: float,
    mode: str,
    include_self: bool,
) -> dict[int, int]:
    counts: dict[int, int] = {}
    if mode == "centroid_to_centroid" and geometries:
        # Same per-pair arithmetic as the scalar centroid distance, evaluated
        # for every pair at once.
        rows = np.array([g.centroid_row_px for g in geometries], dtype=np.float64)
        cols = np.array([g.centroid_col_px for g in geometries], dtype=np.float64)
        if not (np.all(np.isfinite(rows)) and np.all(np.isfinite(cols))):
            raise ValueError("first centroid coordinates must be finite")
        d_row = rows[:, None] - rows[None, :]
        d_col = cols[:, None] - cols[None, :]
        distance_px = np.sqrt(d_row * d_row + d_col * d_col)
        distance_um = px_to_um(distance_px, pixel_size_um)
        if not np.all(np.isfinite(distance_um)):
            raise _err_non_finite("centroid distance unit conversion")
        within = distance_um <= radius_um
        np.fill_diagonal(within, bool(include_self))
        for geometry, row_count in zip(geometries, within.sum(axis=1).tolist()):
            counts[geometry.label] = int(row_count)
        return counts
    extents = [_face_extent(geometry.faces) for geometry in geometries]
    for index, geometry in enumerate(geometries):
        count = 0
        for other_index, other in enumerate(geometries):
            if index == other_index:
                if include_self:
                    count += 1
                continue
            # The gap between the two square unions' bounding boxes is a lower
            # bound on their face distance, and float64 rounding of sqrt and
            # of the unit conversion is monotone, so a pair whose box gap
            # already converts to more than the radius is beyond it by the
            # exact distance too. A finite upper bound is also required:
            # skipping a pair must not hide overflow of its true distance.
            gap_um = px_to_um(_extent_gap(extents[index], extents[other_index]), pixel_size_um)
            if not math.isfinite(gap_um):
                raise _err_non_finite("local nucleus boundary-distance unit conversion")
            if gap_um > radius_um and math.isfinite(px_to_um(
                _extent_max_distance(extents[index], extents[other_index]), pixel_size_um
            )):
                continue
            if _local_distance_um(geometry, other, pixel_size_um, mode) <= radius_um:
                count += 1
        counts[geometry.label] = count
    return counts


def _face_extent(faces: SquareUnionFaces) -> tuple[float, float, float, float] | None:
    """Bounding box ``(row_min, row_max, col_min, col_max)`` of a face set's square union."""
    if faces.horizontal.shape[0] == 0 or faces.vertical.shape[0] == 0:
        return None
    rows = faces.horizontal[:, 0]
    cols = faces.vertical[:, 0]
    return float(rows.min()), float(rows.max()), float(cols.min()), float(cols.max())


def _extent_gap(a, b) -> float:
    """Euclidean gap between two face-set bounding boxes; zero when either is absent."""
    if a is None or b is None:
        return 0.0
    row_gap = max(b[0] - a[1], a[0] - b[1], 0.0)
    col_gap = max(b[2] - a[3], a[2] - b[3], 0.0)
    return math.sqrt(row_gap * row_gap + col_gap * col_gap)


def _extent_max_distance(a, b) -> float:
    """Upper bound on face separation from the farthest box-corner pair."""
    if a is None or b is None:
        return math.inf
    row_gap = max(abs(a[0] - b[1]), abs(a[1] - b[0]))
    col_gap = max(abs(a[2] - b[3]), abs(a[3] - b[2]))
    return math.sqrt(row_gap * row_gap + col_gap * col_gap)


def local_nucleus_counts(
    label_mask,
    pixel_size_um: float,
    radius_um: float,
    distance_mode: str,
    include_self: bool,
) -> dict[int, int]:
    """Number of other nuclei within ``radius_um`` of each nucleus, ``{label: count}``.

    The count is of visible nuclei only; whether the counting disc lies
    wholly inside the frame is decided by
    :func:`ciliascope.numerics.nucleus.spatial_edge.local_count_border_verdicts`.

    Parameters
    ----------
    label_mask
        2-D int64 label mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    radius_um : float
        Counting radius in micrometres, finite and non-negative. A neighbour
        counts when its distance is at most the radius.
    distance_mode : str
        ``"centroid_to_centroid"`` (point-centre distance between area
        centroids) or ``"boundary_to_boundary"`` (square-union distance
        between the nuclei's exposed faces, zero for touching nuclei).
    include_self : bool
        Add the nucleus itself to its own count.

    Returns
    -------
    dict of int to int
        Count per label, in ascending label order.

    Raises
    ------
    TypeError
        If ``label_mask`` is not a 2-D int64 array.
    ValueError
        For an unknown mode, a negative or non-finite radius, an empty
        extent, a negative label, an invalid pixel size, an area above 2**53
        pixels, or a non-finite distance.
    """
    label_mask = _label_mask(label_mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    radius_um = _local_radius_um(radius_um)
    mode = _distance_mode(distance_mode)
    _validate_label_extent(label_mask)
    _validate_labels_nonnegative(label_mask)
    _validate_local_radius(radius_um)
    geometries = _label_geometries(label_mask, mode)
    return _local_counts(geometries, pixel_size_um, radius_um, mode, bool(include_self))


def local_nucleus_counts_from_masks(
    nucleus_ids,
    object_masks,
    pixel_size_um: float,
    radius_um: float,
    distance_mode: str,
    include_self: bool,
) -> dict[int, int]:
    """:func:`local_nucleus_counts` over a stack of per-object boolean masks.

    Parameters
    ----------
    nucleus_ids
        ``(N,)`` int64 array of positive, unique ids, one per mask.
    object_masks
        ``(N, H, W)`` boolean array of non-empty masks.
    pixel_size_um, radius_um, distance_mode, include_self
        As :func:`local_nucleus_counts`.

    Returns
    -------
    dict of int to int
        ``{id: count}`` in ascending id order; an empty stack gives ``{}``.

    Raises
    ------
    TypeError
        If ``nucleus_ids`` is not 1-D int64 or ``object_masks`` not 3-D
        boolean.
    ValueError
        As :func:`local_nucleus_counts`, and for mismatched lengths, a
        non-positive or repeated id, or an empty mask.
    """
    ids, masks = _ids_and_masks(nucleus_ids, object_masks)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    radius_um = _local_radius_um(radius_um)
    mode = _distance_mode(distance_mode)
    _validate_local_radius(radius_um)
    if ids.shape[0] == 0:
        return {}
    seen: set[int] = set()
    geometries = []
    for label, mask in zip(ids.tolist(), masks):
        if label <= 0:
            raise _err_non_positive_label(label)
        if label in seen:
            raise _err_duplicate_label(label)
        seen.add(label)
        centroid_row, centroid_col = _object_crop_centroid(label, mask, 0, 0)
        faces = boundary_faces(mask) if mode == "boundary_to_boundary" else None
        geometries.append(_LocalGeometry(label, centroid_row, centroid_col, faces))
    geometries.sort(key=lambda geometry: geometry.label)
    return _local_counts(geometries, pixel_size_um, radius_um, mode, bool(include_self))


def _label_geometries(label_mask: np.ndarray, mode: str) -> list[_LocalGeometry]:
    """Centroid and, in boundary mode, square-union faces of every positive label.

    Ascending label order. Negative labels must already be rejected.
    """
    table = _label_table(label_mask)
    geometries = []
    for index, label in enumerate(table.labels):
        count = table.count[index]
        if count > MAX_EXACT_F64_INTEGER:
            raise _err_area_not_exact(label, count)
        centroid_row, centroid_col = _finite_centroid(
            table.row_sum[index], table.col_sum[index], float(count), "nucleus object centroid"
        )
        faces = None
        if mode == "boundary_to_boundary":
            row_start, row_end = table.min_row[index], table.max_row[index] + 1
            col_start, col_end = table.min_col[index], table.max_col[index] + 1
            crop = label_mask[row_start:row_end, col_start:col_end] == label
            # Outside its bounding box a label has no pixel, so the crop's
            # faces are the canvas faces translated by the crop origin.
            faces = _shift_faces(boundary_faces(crop), row_start, col_start)
        geometries.append(_LocalGeometry(label, centroid_row, centroid_col, faces))
    return geometries


def cross_channel_nearest_label_um(
    labels_a, labels_b, distance_mode: str, pixel_size_um: float
) -> list[tuple[int, tuple[int, float] | None]]:
    """For every label in channel A, the nearest label in channel B and its distance in um.

    Parameters
    ----------
    labels_a, labels_b
        2-D int64 label masks of the same shape.
    distance_mode : str
        ``"centroid_to_centroid"`` (point-centre distance between area
        centroids) or ``"boundary_to_boundary"`` (square-union distance
        between the objects' exposed faces, zero for touching supports), the
        same metrics as :func:`local_nucleus_counts`.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    list of tuple
        ``[(a_label, nearest), ...]`` in ascending A label, where ``nearest``
        is ``(b_label, distance_um)``, or ``None`` for every A label when
        channel B has no positive label. Equal distances resolve to the
        smaller B label.

    Raises
    ------
    TypeError
        If a label mask is not a 2-D int64 array.
    ValueError
        For an unknown mode, an empty extent, a negative label, mismatched
        shapes, an invalid pixel size, an area above 2**53 pixels, or a
        non-finite distance.
    """
    labels_a = _label_mask(labels_a)
    labels_b = _label_mask(labels_b)
    mode = _distance_mode(distance_mode)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_label_extent(labels_a)
    _validate_label_extent(labels_b)
    _validate_labels_nonnegative(labels_a)
    _validate_labels_nonnegative(labels_b)
    if labels_a.shape != labels_b.shape:
        raise _err_shape_mismatch("channel A", labels_a.shape, "channel B", labels_b.shape)
    a_geometries = _label_geometries(labels_a, mode)
    b_geometries = _label_geometries(labels_b, mode)
    out: list[tuple[int, tuple[int, float] | None]] = []
    for a in a_geometries:
        best: tuple[int, float] | None = None
        for b in b_geometries:
            distance = _local_distance_um(a, b, pixel_size_um, mode)
            # B geometries ascend by label and only a strictly smaller
            # distance replaces the best, so a tie keeps the smaller B label.
            if best is None or distance < best[1]:
                best = (int(b.label), distance)
        out.append((int(a.label), best))
    return out
