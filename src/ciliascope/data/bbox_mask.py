"""In-memory bbox-plus-dense representation for per-object instance masks.

The sample-package disk format at ``nucleus_objects/<id>/mask`` and
``cilium_objects/<id>/mask`` is full-canvas bool. ``to_full_canvas`` is the
adapter for that boundary and for consumers that need canvas-shaped arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects

from ciliascope.data.labels import label_ids

from ciliascope.numerics.mask.connected_components import label as label_components


@dataclass(frozen=True)
class BBoxMask:
    """One object's mask held as its bounding-box crop on a known canvas.

    Attributes
    ----------
    origin_yx : tuple of int
        Canvas ``(row, col)`` of the crop's top-left pixel.
    dense : numpy.ndarray
        2-D boolean crop.
    canvas_shape : tuple of int
        Canvas ``(Y, X)``.

    Raises
    ------
    ValueError
        On construction, if ``dense`` is not 2-D boolean, ``canvas_shape`` is
        not two values, or the crop does not fit inside the canvas.
    """

    origin_yx: tuple[int, int]
    dense: np.ndarray
    canvas_shape: tuple[int, int]

    def __post_init__(self) -> None:
        if self.dense.dtype != np.bool_:
            raise ValueError(f"dense must have bool dtype, got {self.dense.dtype}")
        if self.dense.ndim != 2:
            raise ValueError(f"dense must be 2-D, got {self.dense.shape}")
        if len(self.canvas_shape) != 2:
            raise ValueError(f"canvas_shape must be (Y, X), got {self.canvas_shape!r}")
        y0, x0 = self.origin_yx
        h, w = self.dense.shape
        cy, cx = self.canvas_shape
        if y0 < 0 or x0 < 0 or y0 + h > cy or x0 + w > cx:
            raise ValueError(
                f"bbox at origin {self.origin_yx} with shape {self.dense.shape} "
                f"does not fit inside canvas {self.canvas_shape}"
            )

    @classmethod
    def from_full_canvas(
        cls, mask: np.ndarray, *, canvas_shape: tuple[int, int]
    ) -> BBoxMask:
        """Crop a canvas-shaped single-object mask to its bounding box.

        Parameters
        ----------
        mask : numpy.ndarray
            Boolean mask shaped ``canvas_shape``.
        canvas_shape : tuple of int
            Canvas ``(Y, X)``.

        Returns
        -------
        BBoxMask

        Raises
        ------
        ValueError
            If the mask is not boolean, its shape differs from
            ``canvas_shape``, it is empty, or it has more than one
            8-connected component.
        """
        if mask.dtype != np.bool_:
            raise ValueError(f"mask must have bool dtype, got {mask.dtype}")
        if tuple(mask.shape) != canvas_shape:
            raise ValueError(
                f"mask shape {mask.shape} != canvas_shape {canvas_shape}"
            )
        # Per-object masks must be single connected components; a multi-blob
        # input would otherwise collapse into a union bbox that overstates
        # memory and intersection geometry without raising. 8-connectivity
        # (3x3 structure) matches the per-object mask validator on the disk
        # boundary, so a mask accepted on read continues to round-trip.
        labelled, n_components = label_components(
            np.ascontiguousarray(mask, dtype=bool), 8
        )
        if n_components == 0:
            raise ValueError("cannot build BBoxMask from an empty mask")
        if n_components > 1:
            raise ValueError(
                f"mask must contain a single connected component, found {n_components}"
            )
        slices = find_objects(labelled)
        sy, sx = slices[0]
        return cls(
            origin_yx=(int(sy.start), int(sx.start)),
            dense=np.ascontiguousarray(mask[sy, sx], dtype=np.bool_),
            canvas_shape=canvas_shape,
        )

    def to_full_canvas(self) -> np.ndarray:
        """Return the object as a canvas-shaped boolean array."""
        out = np.zeros(self.canvas_shape, dtype=bool)
        y0, x0 = self.origin_yx
        h, w = self.dense.shape
        out[y0 : y0 + h, x0 : x0 + w] = self.dense
        return out

    def contains_pixel(self, row: int, col: int) -> bool:
        """Return True iff canvas pixel ``(row, col)`` belongs to this object.

        Parameters
        ----------
        row, col : int
            Canvas pixel.

        Returns
        -------
        bool
            Membership in the object's own region. Pixels outside the bbox
            answer False without reading the dense crop.

        Notes
        -----
        This differs from a lowest-id-wins projection, which awards shared
        pixels to the lowest id: a point inside an overlapped part of this
        object answers True here but carries the lowest covering id in the
        projection.
        """

        y0, x0 = self.origin_yx
        height, width = self.dense.shape
        local_row = int(row) - y0
        local_col = int(col) - x0
        if not (0 <= local_row < height and 0 <= local_col < width):
            return False
        return bool(self.dense[local_row, local_col])

    def dense_in_window(
        self,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
    ) -> tuple[tuple[slice, slice], np.ndarray] | None:
        """Return this bbox crop intersected with a canvas window.

        Parameters
        ----------
        y0, y1, x0, x1 : int
            Window ``canvas[y0:y1, x0:x1]``, end-exclusive.

        Returns
        -------
        tuple of (tuple of slice, numpy.ndarray) or None
            A slice indexing an array shaped like the window, and a view
            into this object's bbox-local mask for the same canvas pixels.
            ``None`` when the window is empty or does not intersect the bbox.
        """

        wy0, wy1, wx0, wx1 = int(y0), int(y1), int(x0), int(x1)
        if wy1 <= wy0 or wx1 <= wx0:
            return None
        by0, bx0 = self.origin_yx
        h, w = self.dense.shape
        iy0 = max(wy0, by0, 0)
        iy1 = min(wy1, by0 + h, self.canvas_shape[0])
        ix0 = max(wx0, bx0, 0)
        ix1 = min(wx1, bx0 + w, self.canvas_shape[1])
        if iy1 <= iy0 or ix1 <= ix0:
            return None
        target_slice = (
            slice(iy0 - wy0, iy1 - wy0),
            slice(ix0 - wx0, ix1 - wx0),
        )
        dense = self.dense[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
        return target_slice, dense

    def intersects_bbox(self, other: BBoxMask) -> bool:
        """Return True iff the axis-aligned bboxes overlap.

        The test reads only origins and shapes, never the dense crops, so a
        pair of distant objects costs O(1).

        Parameters
        ----------
        other : BBoxMask

        Returns
        -------
        bool

        Raises
        ------
        ValueError
            If the two masks have different canvas shapes.
        """

        if self.canvas_shape != other.canvas_shape:
            raise ValueError("BBoxMasks must share a canvas_shape to intersect")
        sy0, sx0 = self.origin_yx
        sh, sw = self.dense.shape
        oy0, ox0 = other.origin_yx
        oh, ow = other.dense.shape
        return not (
            sy0 + sh <= oy0
            or oy0 + oh <= sy0
            or sx0 + sw <= ox0
            or ox0 + ow <= sx0
        )

    def pixel_intersection(self, other: BBoxMask) -> np.ndarray:
        """Return the canvas-shaped boolean mask of pixels in both masks.

        Parameters
        ----------
        other : BBoxMask

        Returns
        -------
        numpy.ndarray
            Canvas-shaped; all False, without reading either dense crop, when
            the bboxes are disjoint.

        Raises
        ------
        ValueError
            If the two masks have different canvas shapes.
        """

        if self.canvas_shape != other.canvas_shape:
            raise ValueError("BBoxMasks must share a canvas_shape to intersect")
        out = np.zeros(self.canvas_shape, dtype=bool)
        if not self.intersects_bbox(other):
            return out
        sy0, sx0 = self.origin_yx
        sh, sw = self.dense.shape
        oy0, ox0 = other.origin_yx
        oh, ow = other.dense.shape
        iy0 = max(sy0, oy0)
        ix0 = max(sx0, ox0)
        iy1 = min(sy0 + sh, oy0 + oh)
        ix1 = min(sx0 + sw, ox0 + ow)
        self_slice = self.dense[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0]
        other_slice = other.dense[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0]
        out[iy0:iy1, ix0:ix1] = self_slice & other_slice
        return out

    @property
    def nbytes(self) -> int:
        """Bytes resident in the dense crop."""

        return int(self.dense.nbytes)


# find_objects allocates one entry per label value up to the largest, so a
# label image whose largest value is far above its label count is cropped
# label by label.
_DENSE_LABEL_LIMIT = 1_000_000


def label_bbox_masks(mask: np.ndarray) -> dict[int, BBoxMask]:
    """Crop every foreground label of a 2-D instance label image to its bbox.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D instance label image.

    Returns
    -------
    dict of int to BBoxMask
        One entry per label, whose ``to_full_canvas()`` equals
        ``mask == label``. A label in several pieces keeps them all in one
        crop, unlike :meth:`BBoxMask.from_full_canvas`.

    Raises
    ------
    ValueError
        If ``mask`` is not 2-D.

    Notes
    -----
    When the image is integer-typed, every label is positive and the largest
    label is at most ``max(1_000_000, 64 * number_of_labels)``, one
    ``scipy.ndimage.find_objects`` pass finds every extent. Otherwise each
    label's own pixels are located, which costs a pass per label but
    allocates nothing in proportion to the largest label value.
    """

    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape!r}")
    canvas_shape = (int(mask.shape[0]), int(mask.shape[1]))
    labels = label_ids(mask)
    if not labels:
        return {}
    slices: list | None = None
    if (
        mask.dtype.kind in "iu"
        and labels[0] >= 1
        and labels[-1] <= max(_DENSE_LABEL_LIMIT, len(labels) * 64)
    ):
        slices = find_objects(mask, max_label=labels[-1])
    bboxes: dict[int, BBoxMask] = {}
    for label in labels:
        region = slices[label - 1] if slices is not None else None
        if region is None:
            rows, cols = np.nonzero(mask == label)
            if rows.size == 0:
                # A non-integer value in a float image reads as the integer
                # below it and has no pixels equal to that integer.
                continue
            region = (
                slice(int(rows.min()), int(rows.max()) + 1),
                slice(int(cols.min()), int(cols.max()) + 1),
            )
        row_slice, col_slice = region
        bboxes[label] = BBoxMask(
            origin_yx=(int(row_slice.start), int(col_slice.start)),
            dense=np.ascontiguousarray(mask[row_slice, col_slice] == label),
            canvas_shape=canvas_shape,
        )
    return bboxes
