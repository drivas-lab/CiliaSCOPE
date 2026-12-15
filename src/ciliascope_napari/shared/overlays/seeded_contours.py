"""Outset contours of seed-selected label components for review overlays.

A review halo outlines one instance picked by a seed pixel: only the
8-connected component of that label containing the seed is traced, then
dilated so the stroke sits outside the painted pixels. The component
search starts from a window around the seed and grows only while the
component touches the window edge, so the work scales with the selected
object rather than the field of view.

These helpers import scipy and scikit-image at module level; the
per-layer outline overlay registered when the plugin loads uses
:mod:`mask_outline_geometry`, which defers those imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage import measure

from ciliascope.data.labels import EIGHT_CONNECTIVITY


@dataclass(frozen=True)
class SeededComponent:
    """One seed-connected component of a label, cropped to its bounding box.

    ``row_min`` and ``col_min`` locate ``binary_mask`` in the full image.
    ``signature`` (id, pixel count, bounding box, index-weighted pixel
    sum) changes whenever the component's pixels change.
    """

    instance_id: int
    row_min: int
    col_min: int
    binary_mask: np.ndarray
    signature: tuple[int, int, int, int, int, int, int]


def seeded_instance_contours(
    *,
    label_mask: np.ndarray | None,
    selected_ids: tuple[int, ...],
    seeds_by_id: Mapping[int, tuple[int, int]] | None = None,
    dilation_data_px: int,
) -> tuple[np.ndarray, ...] | None:
    """Return the outset boundary contours of the seeded selected instances.

    Each selected id is traced from its seed pixel: only the
    8-connected component of that id containing the seed is outlined,
    so a label split into several islands draws the island the seed
    names. The component is dilated by ``dilation_data_px`` so the
    contour sits outside the painted pixels.

    Returns ``None`` if the mask is missing, empty, or not 2D (no
    overlay can be drawn). Returns an empty tuple if no instance is
    selected, a selected id has no seed, or the seed pixel does not
    carry that id. Otherwise returns ``(N, 2)`` contour arrays in
    (row, col) image coordinates.
    """
    components = _seeded_components(
        label_mask=label_mask,
        selected_ids=selected_ids,
        seeds_by_id=seeds_by_id or {},
    )
    return _contours_from_components(components, dilation_data_px=dilation_data_px)


def _seeded_components(
    *,
    label_mask: np.ndarray | None,
    selected_ids: tuple[int, ...],
    seeds_by_id: Mapping[int, tuple[int, int]],
) -> tuple[SeededComponent, ...] | None:
    if label_mask is None:
        return None
    array = np.asarray(label_mask)
    if array.size == 0:
        return None
    if array.ndim != 2:
        # The annotator workflow paints onto a 2D Labels layer; bail
        # rather than guess at higher-dimensional contour extraction
        # for a layer shape this overlay does not support.
        return None
    if not selected_ids:
        return ()
    components: list[SeededComponent] = []
    for instance_id in selected_ids:
        seed = seeds_by_id.get(int(instance_id))
        if seed is None:
            continue
        component = component_from_seed(
            array=array,
            instance_id=int(instance_id),
            seed_yx=seed,
        )
        if component is None:
            continue
        components.append(component)
    return tuple(components)


def component_from_seed(
    *,
    array: np.ndarray,
    instance_id: int,
    seed_yx: tuple[int, int],
) -> SeededComponent | None:
    """Return the 8-connected component of ``instance_id`` holding the seed.

    The search starts from a 256-pixel window around the seed and
    doubles it only while the component touches the window edge, so
    selecting a small object never labels the whole field of view.
    The returned mask is cropped to the component's bounding box plus
    a one-pixel margin.
    """
    if instance_id <= 0:
        return None
    try:
        seed_row = int(seed_yx[0])
        seed_col = int(seed_yx[1])
    except (TypeError, ValueError, IndexError):
        return None
    if (
        seed_row < 0
        or seed_col < 0
        or seed_row >= array.shape[0]
        or seed_col >= array.shape[1]
        or int(array[seed_row, seed_col]) != instance_id
    ):
        return None
    h, w = array.shape

    half = 128
    while True:
        r0 = max(seed_row - half, 0)
        r1 = min(seed_row + half, h)
        c0 = max(seed_col - half, 0)
        c1 = min(seed_col + half, w)
        crop = array[r0:r1, c0:c1]
        id_crop = crop == instance_id
        labeled_crop, n = ndimage.label(id_crop, structure=EIGHT_CONNECTIVITY)
        local_row = seed_row - r0
        local_col = seed_col - c0
        seed_label = int(labeled_crop[local_row, local_col])
        if seed_label == 0:
            return None
        component_crop = id_crop if n == 1 else (labeled_crop == seed_label)
        touches_boundary = (
            (r0 > 0 and np.any(component_crop[0, :]))
            or (r1 < h and np.any(component_crop[-1, :]))
            or (c0 > 0 and np.any(component_crop[:, 0]))
            or (c1 < w and np.any(component_crop[:, -1]))
        )
        if not touches_boundary:
            break
        if r0 == 0 and r1 == h and c0 == 0 and c1 == w:
            break
        half *= 2

    slices = ndimage.find_objects(labeled_crop)
    obj_slice = slices[seed_label - 1]
    row_min = obj_slice[0].start + r0
    row_max = obj_slice[0].stop - 1 + r0
    col_min = obj_slice[1].start + c0
    col_max = obj_slice[1].stop - 1 + c0
    padded_row_min = max(row_min - 1, 0)
    padded_row_max = min(row_max + 2, h)
    padded_col_min = max(col_min - 1, 0)
    padded_col_max = min(col_max + 2, w)

    padded_r0 = padded_row_min - r0
    padded_r1 = padded_row_max - r0
    padded_c0 = padded_col_min - c0
    padded_c1 = padded_col_max - c0
    if n == 1:
        binary_mask = id_crop[padded_r0:padded_r1, padded_c0:padded_c1]
    else:
        binary_mask = labeled_crop[padded_r0:padded_r1, padded_c0:padded_c1] == seed_label

    pixel_count = int(np.sum(binary_mask))
    row_indices = np.arange(padded_row_min, padded_row_max)
    col_indices = np.arange(padded_col_min, padded_col_max)
    row_grid, col_grid = np.meshgrid(row_indices, col_indices, indexing="ij")
    linear_sum = int(np.sum((row_grid * w + col_grid) * binary_mask))
    signature = (
        int(instance_id),
        pixel_count,
        int(row_min),
        int(row_max),
        int(col_min),
        int(col_max),
        linear_sum,
    )
    return SeededComponent(
        instance_id=instance_id,
        row_min=padded_row_min,
        col_min=padded_col_min,
        binary_mask=binary_mask,
        signature=signature,
    )


def _contours_from_components(
    components: tuple[SeededComponent, ...] | None,
    *,
    dilation_data_px: int,
) -> tuple[np.ndarray, ...] | None:
    if components is None:
        return None
    contours: list[np.ndarray] = []
    pad = _outset_padding_px(dilation_data_px)
    for component in components:
        outset = _outset_binary_mask(component.binary_mask, dilation_data_px)
        # find_contours wants a float-like array and traces the
        # 0.5 level, which is the binary boundary of the instance.
        for contour in measure.find_contours(outset.astype(np.float32), level=0.5):
            # Two-point or one-point "contours" from skimage are edge
            # cases (single-pixel instances at the array boundary) and
            # do not draw as a visible polygon. Drop them rather than
            # ship a degenerate polygon that napari may refuse.
            if len(contour) >= 3:
                contours.append(
                    np.asarray(contour)
                    + np.asarray([component.row_min - pad, component.col_min - pad])
                )
    return tuple(contours)


def _outset_padding_px(dilation_data_px: int) -> int:
    return max(1, int(dilation_data_px))


def _outset_binary_mask(binary: np.ndarray, dilation_data_px: int) -> np.ndarray:
    """Dilate a selected component so the contour sits outside the mask."""
    dilation = int(dilation_data_px)
    pad = _outset_padding_px(dilation_data_px)
    padded = np.pad(np.asarray(binary, dtype=np.uint8), pad_width=pad)
    if dilation <= 0:
        return padded
    return ndimage.binary_dilation(padded, iterations=dilation).astype(np.uint8)
