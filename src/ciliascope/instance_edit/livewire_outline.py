"""Livewire nucleus outline using OpenCV Intelligent Scissors.

Wraps ``cv2.segmentation.IntelligentScissorsMB``, which implements the
Mortensen & Barrett (1995) cost function with three features:

- Laplacian zero-crossing  (weight 0.43)
- Gradient direction        (weight 0.43)
- Gradient magnitude        (weight 0.14)

Reference: Mortensen & Barrett, "Intelligent Scissors for Image
Composition", SIGGRAPH 1995.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.draw import polygon as draw_polygon
from skimage.filters import scharr

from ciliascope.instance_edit._labels import copy_with_fresh_label_capacity
from ciliascope.instance_edit.fill import fill_binary_holes

if TYPE_CHECKING:
    import cv2


def load_cv2():
    """Import OpenCV lazily, on first actual use.

    OpenCV and its native imaging stack (libtiff/libjpeg) are only needed
    when the livewire tool runs. Importing at module load would let an
    unrelated native-library failure break import of every module that
    transitively reaches this one. Callers probing availability catch the
    ``ImportError`` raised when OpenCV is absent or fails to load.
    """
    import cv2

    return cv2


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an arbitrary numeric image to uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image
    arr = np.asarray(image, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - lo) / (hi - lo) * 255.0
    return scaled.astype(np.uint8)


def compute_livewire_path(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> list[tuple[int, int]]:
    """Compute a livewire path between two points using Intelligent Scissors.

    Parameters
    ----------
    image : 2-D array
        Grayscale image (uint8 or float, with float normalized to uint8).
    start, end : (row, col)
        Endpoints in image coordinates.

    Returns
    -------
    list of (row, col)
        Path from start to end following image edges.
    """
    img = _normalize_to_uint8(image)
    scissors = load_cv2().segmentation.IntelligentScissorsMB()
    scissors.applyImage(img)
    # OpenCV uses (x, y) = (col, row) convention
    scissors.buildMap((int(start[1]), int(start[0])))
    contour = scissors.getContour((int(end[1]), int(end[0])))
    # Convert (N, 1, 2) array of (x, y) back to list of (row, col)
    return [(int(pt[0][1]), int(pt[0][0])) for pt in contour]


class LivewireSession:
    """Caches IntelligentScissorsMB state for interactive preview.

    ``applyImage`` runs once on construction. ``buildMap`` runs once per
    source change. ``path_to`` reuses the cached map when the source
    hasn't changed, making repeated ``getContour`` calls (mouse moves)
    fast.

    A crop region around the source point keeps ``buildMap`` fast on
    large images. Paths that leave the crop are computed on the full
    image as a fallback.
    """

    _CROP_HALF = 384

    def __init__(self, image: np.ndarray) -> None:
        self._img = _normalize_to_uint8(image)
        self._h, self._w = self._img.shape[:2]
        self._scissors = load_cv2().segmentation.IntelligentScissorsMB()
        self._scissors.applyImage(self._img)
        self._current_source: tuple[int, int] | None = None
        self._crop_offset: tuple[int, int] = (0, 0)
        self._crop_scissors: cv2.segmentation.IntelligentScissorsMB | None = None

    def _build_cropped_map(self, source: tuple[int, int]) -> None:
        sy, sx = int(source[0]), int(source[1])
        half = self._CROP_HALF
        r0 = max(0, sy - half)
        r1 = min(self._h, sy + half)
        c0 = max(0, sx - half)
        c1 = min(self._w, sx + half)
        crop = self._img[r0:r1, c0:c1]
        self._crop_offset = (r0, c0)
        self._crop_scissors = load_cv2().segmentation.IntelligentScissorsMB()
        self._crop_scissors.applyImage(crop)
        local_x = sx - c0
        local_y = sy - r0
        self._crop_scissors.buildMap((local_x, local_y))
        self._current_source = (sy, sx)

    def path_to(
        self,
        source: tuple[int, int],
        target: tuple[int, int],
    ) -> list[tuple[int, int]]:
        sy, sx = int(source[0]), int(source[1])
        ty, tx = int(target[0]), int(target[1])

        if self._current_source != (sy, sx):
            self._build_cropped_map(source)

        r0, c0 = self._crop_offset
        half = self._CROP_HALF
        crop_h = min(self._h, sy + half) - r0
        crop_w = min(self._w, sx + half) - c0
        local_ty = ty - r0
        local_tx = tx - c0

        if (
            self._crop_scissors is not None
            and 0 <= local_ty < crop_h
            and 0 <= local_tx < crop_w
        ):
            contour = self._crop_scissors.getContour((local_tx, local_ty))
            return [
                (int(pt[0][1]) + r0, int(pt[0][0]) + c0) for pt in contour
            ]

        self._scissors.buildMap((sx, sy))
        contour = self._scissors.getContour((tx, ty))
        return [(int(pt[0][1]), int(pt[0][0])) for pt in contour]


def snap_anchor_to_gradient(
    dapi: np.ndarray,
    point: tuple[int, int],
    *,
    radius: int = 5,
    sigma: float = 1.5,
) -> tuple[int, int]:
    """Snap a clicked point to the nearest gradient maximum within radius.

    Returns the original point if no strong gradient exists nearby.
    """
    r, c = int(point[0]), int(point[1])
    r_lo = max(0, r - radius)
    r_hi = min(dapi.shape[0], r + radius + 1)
    c_lo = max(0, c - radius)
    c_hi = min(dapi.shape[1], c + radius + 1)

    patch = np.asarray(dapi[r_lo:r_hi, c_lo:c_hi], dtype=np.float64)
    smoothed = gaussian_filter(patch, sigma=sigma)
    grad = scharr(smoothed)

    if grad.max() == 0:
        return (r, c)

    local_r, local_c = np.unravel_index(np.argmax(grad), grad.shape)
    return (int(local_r + r_lo), int(local_c + c_lo))


@dataclass(frozen=True)
class LivewireOutlineResult:
    updated_mask: np.ndarray
    instance_id: int
    changed_pixels: int
    reason: str


def trace_nucleus_outline(
    *,
    dapi: np.ndarray,
    nucleus_mask: np.ndarray,
    anchors: list[tuple[int, int]],
    correct_instance_id: int | None = None,
) -> LivewireOutlineResult:
    """Trace a closed livewire path and fill the interior as a nucleus instance.

    Parameters
    ----------
    dapi : 2-D array
        DAPI fluorescence image (any numeric dtype).
    nucleus_mask : 2-D label array
        Current nucleus instance mask (0 = background).
    anchors : list of (row, col)
        Anchor points placed by the annotator. At least 3 required.
    correct_instance_id : int or None
        If set, corrects an existing instance rather than creating new.

    Neighbor remnants (the case where the new polygon pinches an
    existing instance into multiple components) are not cleaned up
    here. The single-8-connected-component invariant is enforced by
    ``ciliascope.instance_edit.normalize.split_multicomponent_ids`` at
    the napari commit sites that call this function.
    """
    arr = np.asarray(dapi)
    if arr.ndim != 2:
        raise ValueError("dapi and nucleus_mask must be 2-D")
    mask = np.asarray(nucleus_mask).copy()
    if mask.ndim != 2:
        raise ValueError("dapi and nucleus_mask must be 2-D")
    if arr.shape != mask.shape:
        raise ValueError("dapi and nucleus_mask must share shape")
    if len(anchors) < 3:
        raise ValueError("at least 3 anchors are required")
    h, w = arr.shape
    for i, (r, c) in enumerate(anchors):
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(
                f"anchor[{i}] ({r}, {c}) is outside the image bounds ({h}, {w})"
            )

    img = _normalize_to_uint8(arr)

    # Route between consecutive anchors (including last -> first)
    all_path_points: list[tuple[int, int]] = []
    for i in range(len(anchors)):
        start = anchors[i]
        end = anchors[(i + 1) % len(anchors)]
        segment = compute_livewire_path(img, start, end)
        all_path_points.extend(segment[:-1])

    # Rasterize closed polygon
    rows = np.array([p[0] for p in all_path_points])
    cols = np.array([p[1] for p in all_path_points])
    rr, cc = draw_polygon(rows, cols, shape=mask.shape)
    filled = np.zeros(mask.shape, dtype=bool)
    filled[rr, cc] = True
    filled = fill_binary_holes(filled)

    # Determine instance ID
    if correct_instance_id is not None:
        instance_id = int(correct_instance_id)
        mask[mask == instance_id] = 0
    else:
        instance_id = int(mask.max()) + 1
        mask = copy_with_fresh_label_capacity(mask, fresh_label_count=1)

    mask[filled] = instance_id

    changed = int(np.count_nonzero(mask != nucleus_mask))
    reason = "outline_corrected" if correct_instance_id is not None else "outline_filled"

    return LivewireOutlineResult(
        updated_mask=mask,
        instance_id=instance_id,
        changed_pixels=changed,
        reason=reason,
    )
