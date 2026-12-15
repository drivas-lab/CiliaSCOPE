"""Per-cilium masks, label context and centre line handed to the estimators.

:func:`iter_cilium_geometry_sources` yields one :class:`CiliumGeometrySource`
per measured cilium of a sample: the mask as drawn, the centre-line mask with
unresolvable interior holes filled, the label image its background samplers
read, and the path returned by the run's path provider, checked against the
centre-line mask by :func:`validate_path_against_cilium_mask`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.data.bbox_mask import BBoxMask, label_bbox_masks
from ciliascope.data.label_dtype import smallest_unsigned_label_dtype
from ciliascope.data.labels import label_ids
from ciliascope.data.label_geometry import label_centroids
from ciliascope.numerics.mask.morphology import fill_unresolved_interior_holes
from ciliascope.numerics.geometry.path import cumulative_chord_length
from ciliascope.numerics.length.tortuosity import compute_tortuosity

PathProvider = Callable[[int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class CiliumGeometrySource:
    """One cilium's canvas-shaped masks, centroid and checked centre line.

    ``cilium_mask`` is the cilium as drawn; ``centerline_mask`` the same
    mask with the optically unresolvable interior holes filled, from which
    the centre line is traced; ``cilium_label_mask`` the label image whose
    other labels keep neighbouring cilia out of this cilium's background.
    ``path`` is ``None`` when the path provider raised ``ValueError`` or its
    path was refused, with ``skeleton_status`` ``failed_input`` and the reason in
    ``skeleton_error``; otherwise ``skeleton_status`` is ``provided``.
    """

    cilium_id: int
    label_id: int
    cilium_mask: np.ndarray
    centerline_mask: np.ndarray
    cilium_label_mask: np.ndarray
    cilium_centroid: np.ndarray
    shares_label_with_other_polyline: bool
    path: np.ndarray | None
    skeleton_status: str
    skeleton_error: str | None
    path_source: str | None
    path_source_sha256: str | None


def iter_measurement_cilium_ids(payload: SamplePayload) -> tuple[int, ...]:
    """Return the cilium ids a measurement run iterates, in ascending order.

    Label-only packages iterate primary-mask foreground labels. Packages
    with explicit cilium object masks iterate effective cilium identities:
    accepted object ids plus primary-mask labels without object records.
    Stored ``cilium_polylines`` are not consulted.
    """

    if not payload.package.cilium_objects:
        return label_ids(payload.mask)
    from ciliascope.data.cilium_object_projection import effective_cilium_bbox_masks

    return tuple(sorted(effective_cilium_bbox_masks(payload)))


def cilium_mask_for_label(mask: np.ndarray, label: int) -> np.ndarray:
    """Boolean mask of the pixels of ``mask`` that carry ``label``."""
    return np.asarray(mask) == int(label)


def other_cilium_masks_for_label(mask: np.ndarray, label: int) -> tuple[np.ndarray, ...]:
    """Boolean masks of every foreground label of ``mask`` except ``label``, in label order."""
    current = int(label)
    return tuple(
        cilium_mask_for_label(mask, other_label)
        for other_label in label_ids(mask)
        if other_label != current
    )


def iter_cilium_geometry_sources(
    payload: SamplePayload,
    *,
    path_provider: PathProvider,
) -> Iterator[CiliumGeometrySource]:
    """Yield one geometry source per measured cilium, in ascending id order.

    Every cilium is held as its bounding-box crop and canvas origin. The
    canvas-shaped mask and label context a source carries are built when that
    cilium is yielded, because the measurement estimators and the numerical
    routines behind them read whole-canvas arrays in canvas coordinates. The
    iterator keeps none of them, so a consumer that does not keep earlier
    sources holds one cilium's canvas arrays at a time, whatever the field's
    cilium count.

    ``path_provider`` is given each cilium's centre-line mask, the cilium
    mask with the interior holes filled that the optics cannot resolve at
    the package's pixel size, and the path it returns is checked against
    that mask. The fill is made once per cilium, on its bounding-box crop;
    the source carries both masks, so the quantities of the mask itself are
    read from the mask as drawn and those read along the centre line from
    the mask it was traced from.
    """

    mask = np.asarray(payload.mask)
    pixel_size_um = float(payload.package.pixel_size_um)
    if payload.package.cilium_objects:
        from ciliascope.data.cilium_object_projection import effective_cilium_bbox_masks

        cilium_bboxes = effective_cilium_bbox_masks(payload)
        label_context = _CiliumLabelContext(cilium_bboxes, fallback_dtype=mask.dtype)
    else:
        cilium_bboxes = label_bbox_masks(mask)
        label_context = None
    for label, bbox in sorted(cilium_bboxes.items()):
        current_mask = bbox.to_full_canvas()
        current_centerline_mask = _centerline_canvas(bbox, current_mask, pixel_size_um)
        cilium_label_mask = mask if label_context is None else label_context.for_cilium(label)
        try:
            path = np.asarray(
                path_provider(label, current_centerline_mask), dtype=np.float64
            )
            validate_path_against_cilium_mask(
                cilium_id=label,
                path=path,
                centerline_mask=current_centerline_mask,
            )
            skeleton_status = "provided"
            skeleton_error = None
        except ValueError as exc:
            path = None
            skeleton_status = "failed_input"
            skeleton_error = f"path provider failed for cilium_id {label}: {exc}"
        yield CiliumGeometrySource(
            cilium_id=label,
            label_id=label,
            cilium_mask=current_mask,
            centerline_mask=current_centerline_mask,
            cilium_label_mask=cilium_label_mask,
            cilium_centroid=_mask_centroid(current_mask),
            shares_label_with_other_polyline=False,
            path=path,
            skeleton_status=skeleton_status,
            skeleton_error=skeleton_error,
            path_source=None,
            path_source_sha256=None,
        )


def _centerline_canvas(
    bbox: BBoxMask, canvas_mask: np.ndarray, pixel_size_um: float
) -> np.ndarray:
    """The canvas-shaped centre-line mask of one cilium held as ``bbox``.

    The unresolved interior holes are filled on the bounding-box crop, which
    holds every hole the object encloses. A cilium without such a hole has
    ``canvas_mask`` itself as its centre-line mask, so no second canvas is
    made for it.
    """

    filled = fill_unresolved_interior_holes(bbox.dense, pixel_size_um=pixel_size_um)
    if np.array_equal(filled, bbox.dense):
        return canvas_mask
    return BBoxMask(
        origin_yx=bbox.origin_yx, dense=filled, canvas_shape=bbox.canvas_shape
    ).to_full_canvas()


def validate_path_against_cilium_mask(
    *,
    cilium_id: int,
    path: np.ndarray,
    centerline_mask: np.ndarray,
) -> None:
    """Refuse a centerline that is malformed or leaves its cilium.

    Every point, rounded to its nearest pixel, must lie on
    ``centerline_mask``, the cilium mask with the interior holes filled that
    the optics cannot resolve
    (:func:`ciliascope.measurement.estimators.centerline.centerline_mask`),
    which is the mask a centerline is traced from; the path must have shape
    ``(N, 2)``, at least two finite points, every point inside the image,
    positive arclength and a defined tortuosity. Raises ``ValueError`` naming
    the cilium otherwise.
    """
    path_array = np.asarray(path, dtype=np.float64)
    if path_array.ndim != 2 or path_array.shape[1] != 2:
        raise ValueError(
            f"path for cilium_id {cilium_id} must have shape (N, 2), got {path_array.shape}"
        )
    if path_array.shape[0] < 2:
        raise ValueError(
            f"path for cilium_id {cilium_id} must contain at least two points, "
            f"got {path_array.shape[0]}"
        )
    if not np.all(np.isfinite(path_array)):
        raise ValueError(f"path for cilium_id {cilium_id} contains a non-finite coordinate")
    mask = np.asarray(centerline_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"cilium mask for cilium_id {cilium_id} must be 2-D, got {mask.shape}")
    nearest = np.rint(path_array).astype(np.int64)
    rows = nearest[:, 0]
    cols = nearest[:, 1]
    in_bounds = (0 <= rows) & (rows < mask.shape[0]) & (0 <= cols) & (cols < mask.shape[1])
    if not np.all(in_bounds):
        raise ValueError(f"path for cilium_id {cilium_id} has point(s) outside the image bounds")
    if not np.all(mask[rows, cols]):
        raise ValueError(f"path for cilium_id {cilium_id} has point(s) outside cilium mask")
    cumulative_s = cumulative_chord_length(path_array)
    if float(cumulative_s[-1]) <= 0.0:
        raise ValueError(f"path for cilium_id {cilium_id} must have positive total arclength")
    try:
        compute_tortuosity(path_array)
    except ValueError as exc:
        raise ValueError(
            f"path for cilium_id {cilium_id} has undefined tortuosity: {exc}"
        ) from exc


class _CiliumLabelContext:
    """Per-cilium label images over overlap-capable cilium object masks.

    The label context of cilium ``c`` is a canvas-shaped label image in which
    the pixels of ``c`` carry ``c`` and every other pixel carries the lowest
    id among the other cilia covering it, or 0 where none does. Background
    samplers read it to keep every other cilium out of the background of
    ``c``.

    Outside the bounding box of ``c``, ``c`` covers nothing, so its context
    there equals the lowest-id-wins projection of all cilia, built once per
    field. Only the window of that bounding box differs, and the window is
    rebuilt from the cilia whose bounding boxes meet it. Each context is a
    fresh array the caller owns.
    """

    def __init__(self, cilium_bboxes: Mapping[int, BBoxMask], *, fallback_dtype: np.dtype):
        if not cilium_bboxes:
            raise ValueError("a label context needs at least one cilium mask")
        self._bboxes = dict(sorted((int(label), bbox) for label, bbox in cilium_bboxes.items()))
        shapes = {bbox.canvas_shape for bbox in self._bboxes.values()}
        if len(shapes) != 1:
            raise ValueError(f"cilium masks do not share one canvas shape: {sorted(shapes)}")
        dtype = smallest_unsigned_label_dtype(max(self._bboxes), fallback_dtype=fallback_dtype)
        self._projection = np.zeros(next(iter(shapes)), dtype=dtype)
        whole_canvas = (0, self._projection.shape[0], 0, self._projection.shape[1])
        for label, bbox in self._bboxes.items():
            _paint_where_unclaimed(self._projection, bbox, label, window=whole_canvas)

    def for_cilium(self, current_label: int) -> np.ndarray:
        """A fresh label context for ``current_label``; ``ValueError`` if it is absent."""
        current_label = int(current_label)
        current = self._bboxes.get(current_label)
        if current is None:
            raise ValueError(f"current_label {current_label} is absent from cilium masks")
        context = self._projection.copy()
        y0, x0 = current.origin_yx
        height, width = current.dense.shape
        window = (y0, y0 + height, x0, x0 + width)
        context[y0 : y0 + height, x0 : x0 + width] = 0
        for label, bbox in self._bboxes.items():
            if label != current_label and bbox.intersects_bbox(current):
                _paint_where_unclaimed(context, bbox, label, window=window)
        context[y0 : y0 + height, x0 : x0 + width][current.dense] = current_label
        return context


def _paint_where_unclaimed(
    canvas: np.ndarray,
    bbox: BBoxMask,
    label: int,
    *,
    window: tuple[int, int, int, int],
) -> None:
    """Write ``label`` on the pixels of ``bbox`` inside ``window`` that are still 0.

    ``window`` is ``(y0, y1, x0, x1)`` in canvas coordinates. Painting labels
    in ascending order leaves each pixel with the lowest id covering it.
    """

    hit = bbox.dense_in_window(*window)
    if hit is None:
        return
    (row_slice, col_slice), dense = hit
    wy0, _wy1, wx0, _wx1 = window
    target = canvas[
        wy0 + row_slice.start : wy0 + row_slice.stop,
        wx0 + col_slice.start : wx0 + col_slice.stop,
    ]
    target[dense & (target == 0)] = label


def _mask_centroid(mask: np.ndarray) -> np.ndarray:
    """The (row, col) centroid of a non-empty mask; ``ValueError`` when empty."""
    footprint = np.asarray(mask, dtype=bool)
    if not footprint.any():
        raise ValueError("cannot derive centroid for an empty cilium mask")
    return label_centroids(footprint.astype(np.int64))[1]


__all__ = [
    "CiliumGeometrySource",
    "PathProvider",
    "cilium_mask_for_label",
    "iter_cilium_geometry_sources",
    "iter_measurement_cilium_ids",
    "other_cilium_masks_for_label",
    "validate_path_against_cilium_mask",
]
