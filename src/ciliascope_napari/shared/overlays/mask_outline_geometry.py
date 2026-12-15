"""Pure helpers for the mask-outline overlay.

Extracted so unit tests can exercise the dash-segmentation rule, the
dash-color assignment, and the contour extraction without dragging
in qtpy or vispy. Each function takes numpy arrays and primitive
arguments; each returns numpy arrays or scalars.
"""

from __future__ import annotations

import numpy as np

from ciliascope.data.labels import label_ids


def compute_dash_segment_count(
    *, perimeter_data_px: float, segment_screen_px: float, floor: int
) -> int:
    """Return the number of dash segments for a contour of given perimeter.

    The rule is ``max(floor, perimeter_data_px // segment_screen_px)``
    so a small cilium hits the floor and a large nucleus scales up.

    ``segment_screen_px`` of 0 falls back to ``floor`` so an upstream
    misconfiguration cannot ZeroDivisionError into the render path.
    """

    if segment_screen_px <= 0:
        return int(floor)
    count = int(perimeter_data_px // float(segment_screen_px))
    return max(int(floor), count)


def assign_dash_colors(
    *,
    vertex_count: int,
    segment_count: int,
    phase: int,
    dark_color: tuple[float, float, float, float],
    light_color: tuple[float, float, float, float],
) -> np.ndarray:
    """Return an ``(vertex_count, 4)`` RGBA float array with alternating
    dash colours along the polyline.

    ``phase`` (0 or 1, though any integer parity works) swaps which
    parity is dark; the animation tick flips this without rebuilding
    geometry.
    """

    colors = np.zeros((vertex_count, 4), dtype=np.float32)
    if vertex_count == 0:
        return colors
    seg_len = max(1, vertex_count // max(1, int(segment_count)))
    for i in range(vertex_count):
        seg_idx = i // seg_len
        if (seg_idx + int(phase)) % 2 == 0:
            colors[i] = dark_color
        else:
            colors[i] = light_color
    return colors


def find_dilated_contours(
    *, label_mask: np.ndarray, instance_id: int, dilation_data_px: int
) -> list[np.ndarray]:
    """Return the contour polylines of one instance after dilation.

    ``label_mask == instance_id`` is dilated by ``dilation_data_px``
    pixels (binary morphological dilation), then
    ``skimage.measure.find_contours`` is run at level 0.5. The dilation
    pushes the contour one data-pixel outside the labelled region so
    a stroke centred on the polyline lands at the cilium's outermost
    data-pixel column instead of on the centerline. Binary work is
    restricted to the instance bounding box plus its dilation margin;
    the returned points remain in full-image coordinates.
    """

    from scipy import ndimage as _ndi

    resolved_id = int(instance_id)
    instance_bbox = _instance_bboxes(
        label_mask=label_mask,
        instance_ids=(resolved_id,),
        ndi_module=_ndi,
    ).get(resolved_id)
    if instance_bbox is None:
        return []
    return _contours_from_instance_bbox(
        label_mask=label_mask,
        instance_id=resolved_id,
        instance_bbox=instance_bbox,
        dilation_data_px=dilation_data_px,
        ndi_module=_ndi,
    )


def enumerate_all_instance_contours(
    *, label_mask: np.ndarray, dilation_data_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices, connect_index)`` for one GL-mode Line that
    renders the contour of every non-zero label in ``label_mask``.

    ``connect_index`` is an ``(M, 2)`` uint32 array specifying which
    vertex pairs to connect, the same shape vispy's BoundingBox
    adapter feeds into ``Line(connect=...)``.
    """

    from scipy import ndimage as _ndi

    instance_ids = label_ids(label_mask)
    if not instance_ids:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.uint32),
        )
    instance_bboxes = _instance_bboxes(
        label_mask=label_mask,
        instance_ids=instance_ids,
        ndi_module=_ndi,
    )
    all_pos: list[np.ndarray] = []
    all_connect: list[np.ndarray] = []
    offset = 0
    for instance_id in instance_ids:
        instance_bbox = instance_bboxes.get(instance_id)
        if instance_bbox is None:
            continue
        contours = _contours_from_instance_bbox(
            label_mask=label_mask,
            instance_id=instance_id,
            instance_bbox=instance_bbox,
            dilation_data_px=dilation_data_px,
            ndi_module=_ndi,
        )
        for contour in contours:
            n = len(contour)
            if n < 2:
                continue
            all_pos.append(contour.astype(np.float32))
            seg = np.column_stack(
                [
                    np.arange(offset, offset + n - 1, dtype=np.uint32),
                    np.arange(offset + 1, offset + n, dtype=np.uint32),
                ]
            )
            all_connect.append(seg)
            offset += n
    if not all_pos:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.uint32),
        )
    return (
        np.concatenate(all_pos, axis=0),
        np.concatenate(all_connect, axis=0),
    )


def _instance_bboxes(
    *, label_mask: np.ndarray, instance_ids: tuple[int, ...], ndi_module: object
) -> dict[int, tuple[slice, slice]]:
    if not instance_ids or label_mask.size == 0:
        return {}

    bboxes: dict[int, tuple[slice, slice]] = {}
    unresolved = list(instance_ids)
    if np.issubdtype(label_mask.dtype, np.integer):
        positive_ids = [instance_id for instance_id in instance_ids if instance_id > 0]
        if positive_ids:
            bboxes.update(
                _positive_instance_bboxes(
                    label_mask=label_mask,
                    instance_ids=positive_ids,
                    ndi_module=ndi_module,
                )
            )
            unresolved = [
                instance_id for instance_id in unresolved if instance_id <= 0
            ]

    for instance_id in unresolved:
        rows, columns = np.nonzero(label_mask == instance_id)
        if rows.size == 0:
            continue
        bboxes[instance_id] = (
            slice(int(rows.min()), int(rows.max()) + 1),
            slice(int(columns.min()), int(columns.max()) + 1),
        )
    return bboxes


def _positive_instance_bboxes(
    *,
    label_mask: np.ndarray,
    instance_ids: list[int],
    ndi_module: object,
) -> dict[int, tuple[slice, slice]]:
    max_label = max(instance_ids)
    pointer_size = np.dtype(np.intp).itemsize
    if max_label * pointer_size <= label_mask.nbytes:
        object_slices = ndi_module.find_objects(
            label_mask, max_label=max_label
        )
        return {
            instance_id: instance_bbox
            for instance_id in instance_ids
            if (instance_bbox := object_slices[instance_id - 1]) is not None
        }

    row_coordinates = np.broadcast_to(
        np.arange(label_mask.shape[0], dtype=np.intp)[:, np.newaxis],
        label_mask.shape,
    )
    column_coordinates = np.broadcast_to(
        np.arange(label_mask.shape[1], dtype=np.intp)[np.newaxis, :],
        label_mask.shape,
    )
    row_mins = np.atleast_1d(
        ndi_module.minimum(
            row_coordinates, labels=label_mask, index=instance_ids
        )
    )
    row_maxes = np.atleast_1d(
        ndi_module.maximum(
            row_coordinates, labels=label_mask, index=instance_ids
        )
    )
    column_mins = np.atleast_1d(
        ndi_module.minimum(
            column_coordinates, labels=label_mask, index=instance_ids
        )
    )
    column_maxes = np.atleast_1d(
        ndi_module.maximum(
            column_coordinates, labels=label_mask, index=instance_ids
        )
    )

    bboxes: dict[int, tuple[slice, slice]] = {}
    for instance_id, row_min, row_max, column_min, column_max in zip(
        instance_ids,
        row_mins,
        row_maxes,
        column_mins,
        column_maxes,
        strict=True,
    ):
        instance_bbox = (
            slice(int(row_min), int(row_max) + 1),
            slice(int(column_min), int(column_max) + 1),
        )
        if np.any(label_mask[instance_bbox] == instance_id):
            bboxes[instance_id] = instance_bbox
    return bboxes


def _contours_from_instance_bbox(
    *,
    label_mask: np.ndarray,
    instance_id: int,
    instance_bbox: tuple[slice, slice],
    dilation_data_px: int,
    ndi_module: object,
) -> list[np.ndarray]:
    dilation = max(0, int(dilation_data_px))
    row_slice, column_slice = instance_bbox
    row_start = max(int(row_slice.start) - dilation, 0)
    row_stop = min(int(row_slice.stop) + dilation, label_mask.shape[0])
    column_start = max(int(column_slice.start) - dilation, 0)
    column_stop = min(
        int(column_slice.stop) + dilation, label_mask.shape[1]
    )
    crop = label_mask[row_start:row_stop, column_start:column_stop]
    binary = crop == instance_id
    if dilation > 0:
        binary = ndi_module.binary_dilation(binary, iterations=dilation)
    contours = find_contours_with_border_padding(binary)
    origin = np.asarray([row_start, column_start], dtype=float)
    return [contour + origin for contour in contours]


def find_contours_with_border_padding(binary: np.ndarray) -> list[np.ndarray]:
    """Return the 0.5-level boundary contours of a boolean mask.

    The mask is padded by one background pixel before tracing, so a
    region touching the array edge still yields a closed contour; the
    padding is subtracted again, leaving the points in the mask's own
    (row, col) coordinates.
    """
    from skimage import measure as _measure

    padded = np.pad(
        binary.astype(float), 1, mode="constant", constant_values=0.0
    )
    contours = _measure.find_contours(padded, 0.5)
    return [np.asarray(contour, dtype=float) - 1.0 for contour in contours]


_DEFAULT_DASH_SEGMENT_DATA_PX: float = 3.0


def split_contour_into_dash_segments(
    contour: np.ndarray,
    *,
    segment_length_data_px: float = _DEFAULT_DASH_SEGMENT_DATA_PX,
) -> tuple[np.ndarray, ...]:
    """Split a polyline into consecutive pieces of equal arclength.

    Drawing every piece with alternating visibility or colour gives a
    dashed stroke. The default length is in data pixels, so the dash
    spacing of the basal review halos and the suggested parent-link
    vectors is fixed in image space and does not change with zoom.
    """
    points = np.asarray(contour, dtype=np.float64)
    if len(points) < 2:
        return ()
    target = float(segment_length_data_px)
    if target <= 0:
        return (points,)
    segments: list[np.ndarray] = []
    current: list[np.ndarray] = [points[0]]
    remaining = target
    for start, end in zip(points[:-1], points[1:]):
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length == 0.0:
            continue
        consumed = 0.0
        while length - consumed > remaining:
            frac = (consumed + remaining) / length
            split = start + vector * frac
            current.append(split)
            if len(current) >= 2:
                segments.append(np.asarray(current, dtype=np.float64))
            current = [split]
            consumed += remaining
            remaining = target
        current.append(end)
        remaining -= length - consumed
        if remaining <= 1e-9:
            if len(current) >= 2:
                segments.append(np.asarray(current, dtype=np.float64))
            current = [end]
            remaining = target
    if len(current) >= 2:
        segments.append(np.asarray(current, dtype=np.float64))
    return tuple(segments)
