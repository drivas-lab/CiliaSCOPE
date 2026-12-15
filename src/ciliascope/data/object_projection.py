"""Target-generic projection helpers for overlap-capable object masks.

Notes
-----
Nucleus and cilium per-object masks share the same projection arithmetic:
a lossy lowest-id-wins integer label image, a binary union, and a shared-pixel
overlap mask, all built from a ``dict[int, BBoxMask]`` of per-instance masks.
The only target-specific axis is whether an implicit ``base_mask`` label image
contributes labels that have no explicit object record:

- **Cilium** passes ``base_mask=payload.mask`` so foreground labels without an
  explicit object record stay in the projection as implicit instances.
- **Nucleus** passes ``base_mask=None``; the projection is built purely from
  object masks and the io layer equality-guards it against the companion.

The nucleus and cilium modules are thin wrappers that fix the target noun and
the ``base_mask`` policy; this module owns the arithmetic so there is one
implementation per behavior.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from typing import Protocol

import numpy as np
from scipy.ndimage import find_objects as ndimage_find_objects

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.label_dtype import smallest_unsigned_label_dtype
from ciliascope.data.labels import foreground_labels, label_ids
from ciliascope.data.label_geometry import bbox_mask_centroids
from ciliascope.numerics.mask.connected_components import label as label_components

class ProjectionLiftError(ValueError):
    """A projection-only label cannot be lifted to a single object mask.

    Subclasses :class:`ValueError` so broad validation handlers still catch
    it, while the structured attributes let a caller surface an actionable
    refusal.

    Attributes
    ----------
    label : int
        The projection-only label.
    component_count : int
        Number of 8-connected components its pixels form.
    canvas_shape : tuple of int
        The projection's ``(Y, X)``.

    Notes
    -----
    A label present in the integer projection but absent from the per-object
    mask dict is lifted into one single-connected-component
    :class:`BBoxMask` on the projection's canvas. Every such label is one blob
    by the one-instance-one-component and lowest-id-wins invariants; a label
    whose pixels are two or more disconnected components is a malformed
    projection (an instance saved as one label over several pieces) that
    cannot become a single object mask without changing instance identity. It
    is refused so it can be repaired by re-annotation under the
    single-component model.
    """

    def __init__(
        self,
        *,
        label: int,
        component_count: int,
        canvas_shape: tuple[int, int],
    ) -> None:
        self.label = int(label)
        self.component_count = int(component_count)
        self.canvas_shape = (int(canvas_shape[0]), int(canvas_shape[1]))
        super().__init__(
            f"projection-only label {self.label} has {self.component_count} "
            "disconnected components and cannot be lifted to a single object "
            "mask; re-annotate that instance under the single-component model"
        )


class _ReviewedObject(Protocol):
    """Minimal protocol the accepted-id/accepted-guard helpers read."""

    review_status: str


def accepted_object_ids(
    objects: Iterable[_ReviewedObject],
    *,
    id_attr: str,
    accepted_status: str,
) -> tuple[int, ...]:
    """Return accepted object ids in deterministic ascending order.

    Parameters
    ----------
    objects : iterable of object records
        Records carrying ``review_status`` and the id field.
    id_attr : str
        The per-object id field (``"nucleus_id"`` / ``"cilium_id"``).
    accepted_status : str
        The target's accepted-review constant.

    Returns
    -------
    tuple of int
        Ids of the records whose ``review_status`` equals
        ``accepted_status``, ascending.
    """

    return tuple(
        sorted(
            getattr(obj, id_attr)
            for obj in objects
            if obj.review_status == accepted_status
        )
    )


def require_no_nonaccepted_objects(
    objects: Iterable[_ReviewedObject],
    *,
    id_attr: str,
    accepted_status: str,
    noun: str,
    use: str,
) -> None:
    """Reject normal truth consumers when any stored object is unaccepted.

    Parameters
    ----------
    objects : iterable of object records
    id_attr : str
        The per-object id field.
    accepted_status : str
        The target's accepted-review constant.
    noun : str
        Target name used in the message (``"nucleus"``, ``"cilium"``).
    use : str
        What the caller is reading the objects for, named in the message.

    Raises
    ------
    ValueError
        Listing ``id:status`` for every record not accepted.
    """

    nonaccepted = [
        obj for obj in objects if obj.review_status != accepted_status
    ]
    if not nonaccepted:
        return
    statuses = ", ".join(
        f"{getattr(obj, id_attr)}:{obj.review_status}" for obj in nonaccepted
    )
    raise ValueError(
        f"{use} requires accepted {noun} objects only; "
        f"non-accepted objects: {statuses}"
    )


def instance_union_mask(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
) -> np.ndarray:
    """Return a binary union where shared pixels are counted once.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        Per-object masks; arrays must be boolean, canvas-shaped and one
        8-connected component.

    Returns
    -------
    numpy.ndarray
        Canvas-shaped boolean union; a ``(0, 0)`` array for empty input.

    Raises
    ------
    ValueError
        For an id below 1, a malformed array mask, or masks on different
        canvases.

    Notes
    -----
    Allocates a single canvas-shaped boolean array; each per-object dense
    crop is OR-ed into its bbox window only, so no object touches the canvas
    outside its own bbox.
    """

    normalized = _normalized_object_masks(object_masks)
    if not normalized:
        return np.zeros((0, 0), dtype=bool)
    canvas_shape = normalized[0][1].canvas_shape
    union = np.zeros(canvas_shape, dtype=bool)
    for _object_id, bbox in normalized:
        y0, x0 = bbox.origin_yx
        h, w = bbox.dense.shape
        union[y0 : y0 + h, x0 : x0 + w] |= bbox.dense
    return union


def instance_overlap_mask(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
) -> np.ndarray:
    """Return pixels claimed by at least two objects (N-way via accumulator).

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.

    Returns
    -------
    numpy.ndarray
        Canvas-shaped boolean mask; a ``(0, 0)`` array for empty input.

    Raises
    ------
    ValueError
        As :func:`instance_union_mask`.

    Notes
    -----
    Maintains a single ``seen`` canvas and a single ``overlap`` canvas; each
    bbox writes only into its window. Two objects whose bboxes are disjoint
    never form an AND of their dense crops, because each dense crop is
    compared against ``seen`` only inside its own window.
    """

    normalized = _normalized_object_masks(object_masks)
    if not normalized:
        return np.zeros((0, 0), dtype=bool)
    canvas_shape = normalized[0][1].canvas_shape
    seen = np.zeros(canvas_shape, dtype=bool)
    overlap = np.zeros(canvas_shape, dtype=bool)
    for _object_id, bbox in normalized:
        y0, x0 = bbox.origin_yx
        h, w = bbox.dense.shape
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        overlap[sl] |= seen[sl] & bbox.dense
        seen[sl] |= bbox.dense
    return overlap


def instances_sharing_overlap(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
) -> set[int]:
    """Return the ids whose mask shares at least one pixel with another.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.

    Returns
    -------
    set of int
        Ids whose mask intersects the shared-pixel region of
        :func:`instance_overlap_mask`; empty for empty input or no overlap.
        This is the set the object-overlap overlay names.
    """

    overlap = instance_overlap_mask(object_masks)
    if overlap.size == 0 or not bool(overlap.any()):
        return set()
    sharing: set[int] = set()
    for object_id, mask in object_masks.items():
        if isinstance(mask, BBoxMask):
            y0, x0 = mask.origin_yx
            h, w = mask.dense.shape
            region = overlap[y0 : y0 + h, x0 : x0 + w] & mask.dense
        else:
            region = overlap & np.asarray(mask, dtype=bool)
        if bool(region.any()):
            sharing.add(int(object_id))
    return sharing


def owner_nearest_point(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    row: int,
    col: int,
) -> int | None:
    """Return the nearest-centroid owner of a shared pixel, else ``None``.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.
    row, col : int
        Canvas pixel.

    Returns
    -------
    int or None
        Among the instances whose mask covers ``(row, col)``, the id whose
        mask centroid is nearest that pixel by squared Euclidean distance;
        ties resolve to the lower id. ``None`` when zero or one instance
        covers the pixel, so the caller resolves it from the integer label
        image as usual.

    Notes
    -----
    A pixel shared by two or more instances has no canonical owner under the
    lowest-id-wins projection, so for click-to-select the nearest-centroid
    owner is the annotator's likely intent.
    """

    normalized = _normalized_object_masks(object_masks)
    by_id = {object_id: bbox for object_id, bbox in normalized}
    owner_ids = object_ids_covering_point(object_masks, row, col)
    if len(owner_ids) < 2:
        return None
    centroids = bbox_mask_centroids(
        {object_id: by_id[object_id] for object_id in owner_ids}
    )
    best_id: int | None = None
    best_dist: float | None = None
    # owner_ids is ascending; the strict-less comparison keeps the lowest id on
    # a centroid-distance tie.
    for object_id in owner_ids:
        cy, cx = centroids[object_id]
        dist = (cy - row) ** 2 + (cx - col) ** 2
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_id = object_id
    return best_id


def unique_nearest_label_seed(
    label_image: np.ndarray, *, row: int, col: int, radius: int
) -> tuple[int, int, int] | None:
    """Resolve a click on a label image to one label and a seed pixel.

    Parameters
    ----------
    label_image : numpy.ndarray
        Label image indexed ``[row, col]``.
    row, col : int
        Clicked pixel.
    radius : int
        Search radius in pixels.

    Returns
    -------
    tuple of int or None
        ``(label, seed_row, seed_col)`` when the click unambiguously selects
        a single non-zero label, else ``None``.

    Notes
    -----
    A direct hit on a non-zero label wins immediately and seeds at the click.
    Otherwise the search keeps the non-zero pixels within a square window of
    ``radius`` whose Euclidean distance to the click is at most ``radius``;
    among those the uniquely closest label wins. An empty neighbourhood, or an
    equal-distance tie between two labels, is ambiguous and returns ``None``.
    The seed is the first nearest pixel of the winning label in row-major
    order, suitable for seeding a flood or selection from the click.
    """

    arr = np.asarray(label_image)
    r = int(row)
    c = int(col)
    rad = int(radius)
    direct = int(arr[r, c])
    if direct != 0:
        return direct, r, c
    h, w = arr.shape[:2]
    r0 = max(0, r - rad)
    r1 = min(h, r + rad + 1)
    c0 = max(0, c - rad)
    c1 = min(w, c + rad + 1)
    nearby = arr[r0:r1, c0:c1]
    seed_local = np.argwhere(nearby != 0)
    if seed_local.size == 0:
        return None
    seed_rows = seed_local[:, 0] + r0
    seed_cols = seed_local[:, 1] + c0
    distances = (seed_rows - r) ** 2 + (seed_cols - c) ** 2
    eligible = distances <= rad**2
    if not bool(np.any(eligible)):
        return None
    seed_local = seed_local[eligible]
    seed_rows = seed_rows[eligible]
    seed_cols = seed_cols[eligible]
    distances = distances[eligible]
    closest = distances == int(distances.min())
    labels = nearby[seed_local[:, 0], seed_local[:, 1]]
    closest_labels = np.unique(labels[closest])
    if closest_labels.size != 1:
        return None
    label = int(closest_labels[0])
    closest_indices = np.flatnonzero((labels == label) & closest)
    seed_index = int(closest_indices[0])
    return label, int(seed_rows[seed_index]), int(seed_cols[seed_index])


def nearest_pixel_to_point(
    rows: np.ndarray, cols: np.ndarray, *, row: float, col: float
) -> tuple[int, int] | None:
    """Return the ``(row, col)`` of the pixel nearest a point.

    Used to seed a flood or selection at the component pixel closest to
    where the annotator clicked.

    Parameters
    ----------
    rows, cols : numpy.ndarray
        Coordinates of a pixel set (typically one connected component).
    row, col : float
        The point.

    Returns
    -------
    tuple of int or None
        The pixel nearest the point by squared Euclidean distance, ties
        resolved to the first pixel in the given order; ``None`` when the set
        is empty.
    """

    rows = np.asarray(rows)
    cols = np.asarray(cols)
    if rows.size == 0:
        return None
    distances = (rows.astype(np.float64) - float(row)) ** 2 + (
        cols.astype(np.float64) - float(col)
    ) ** 2
    seed_index = int(np.argmin(distances))
    return int(rows[seed_index]), int(cols[seed_index])


def object_ids_covering_point(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    row: int,
    col: int,
) -> tuple[int, ...]:
    """Return sorted object ids whose mask covers ``(row, col)``.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.
    row, col : int
        Canvas pixel.

    Returns
    -------
    tuple of int
        Ascending ids. Membership is tested against each bbox-local dense
        crop with the origin offset applied, which is identical to indexing
        each object's full-canvas boolean mask at the same point.
    """

    normalized = _normalized_object_masks(object_masks)
    hits: list[int] = []
    for object_id, bbox in normalized:
        y0, x0 = bbox.origin_yx
        h, w = bbox.dense.shape
        local_y = int(row) - y0
        local_x = int(col) - x0
        if 0 <= local_y < h and 0 <= local_x < w and bool(bbox.dense[local_y, local_x]):
            hits.append(int(object_id))
    return tuple(hits)


def derive_instance_projection(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    shape: tuple[int, int] | None = None,
    base_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Project object masks to a lossy lowest-id-wins integer label mask.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.
    shape : tuple of int or None
        Canvas ``(Y, X)``; when not given it is inferred from ``base_mask``
        or, failing that, from the object masks' shared canvas shape.
    base_mask : numpy.ndarray or None
        When given, its foreground labels without explicit object records
        are kept as implicit instances (the cilium path); ``None`` projects
        only the explicit object masks (the nucleus path).

    Returns
    -------
    numpy.ndarray
        Label image in the narrowest of ``uint16``, ``uint32`` and ``uint64``
        that holds the largest id
        (:func:`ciliascope.data.label_dtype.smallest_unsigned_label_dtype`),
        each shared pixel assigned to the lowest id.

    Raises
    ------
    ValueError
        If no shape can be inferred, ``base_mask`` is not 2-D or does not
        match the shape, or an object mask is malformed.

    Notes
    -----
    Ids are painted in ascending order with :func:`paint_lowest_id_wins`.
    Per-object painting touches only the object's bbox window on the
    projection; the ``base_mask`` half stays canvas-shaped because it is the
    label image.
    """

    base = None if base_mask is None else np.asarray(base_mask)
    expected_shape = _resolve_projection_shape(object_masks, shape=shape, base=base)
    normalized = _normalized_object_masks(object_masks, expected_shape=expected_shape)
    if base is not None:
        if base.ndim != 2:
            raise ValueError(f"base_mask must be 2-D, got {base.shape}")
        if tuple(base.shape) != expected_shape:
            raise ValueError(
                f"base_mask shape {tuple(base.shape)} does not match "
                f"expected shape {expected_shape}"
            )
    explicit_by_id: dict[int, BBoxMask] = {
        object_id: bbox for object_id, bbox in normalized
    }
    explicit_ids = list(explicit_by_id)
    base_max = 0 if base is None else int(np.max(base, initial=0))
    max_object_id = max([*explicit_ids, base_max, 0])
    projection = np.zeros(
        expected_shape, dtype=smallest_unsigned_label_dtype(max_object_id)
    )
    implicit_ids: list[int] = []
    if base is not None:
        explicit_set = set(explicit_ids)
        for label in label_ids(base):
            if label not in explicit_set:
                implicit_ids.append(label)
    # Paint in ascending id order so the lowest object id wins any shared pixel.
    # Explicit objects paint only their bbox window; implicit labels read the
    # canvas-shaped base_mask label image.
    for object_id in sorted({*explicit_by_id, *implicit_ids}):
        if object_id in explicit_by_id:
            bbox = explicit_by_id[object_id]
            y0, x0 = bbox.origin_yx
            h, w = bbox.dense.shape
            window = projection[y0 : y0 + h, x0 : x0 + w]
            paint_lowest_id_wins(window, bbox.dense, object_id)
        else:
            paint_lowest_id_wins(projection, base == object_id, object_id)
    return projection


def paint_lowest_id_wins(
    view: np.ndarray, footprint: np.ndarray, object_id: int
) -> None:
    """Stamp ``object_id`` where ``footprint`` is set and ``view`` is background.

    The single-object step of the lowest-id-wins projection: a pixel is
    claimed only when it is still background (``== 0``) in ``view``, so
    painting object ids in ascending order leaves every shared pixel owned by
    the lowest id.

    Parameters
    ----------
    view : numpy.ndarray
        Label array, mutated in place.
    footprint : numpy.ndarray
        Boolean array of the same shape (a bbox window of the projection and
        the object's dense crop, or two canvas-shaped arrays).
    object_id : int
    """

    view[footprint & (view == 0)] = object_id


def fold_stroke_into_object_masks(
    object_masks: MutableMapping[int, BBoxMask],
    *,
    pre_stroke: np.ndarray,
    post_stroke: np.ndarray,
    active_id: int,
    post_origin_yx: tuple[int, int] | None = None,
    affected_ids: Iterable[int] | None = None,
) -> set[int]:
    """Fold a draw-time stroke's effect into the per-object mask dict.

    Parameters
    ----------
    object_masks : mutable mapping of int to BBoxMask
        Per-object masks, mutated in place.
    pre_stroke : numpy.ndarray
        The 2-D integer label image before the edit.
    post_stroke : numpy.ndarray
        The full label image after the edit, or, when ``post_origin_yx`` is
        given, only the changed window at that canvas origin, which spares
        paint-event callers constructing and comparing a full post-edit
        canvas.
    active_id : int
        The instance the stroke painted or erased.
    post_origin_yx : tuple of int or None
        Canvas origin of a windowed ``post_stroke``.
    affected_ids : iterable of int or None
        The exact non-zero labels named by the paint event, sparing even a
        local unique-label scan.

    Returns
    -------
    set of int
        The ids whose object mask was written or dropped (the active id plus
        every displaced instance). A stroke whose active instance is a plain
        integer label and overwrote no other instance folds nothing and
        returns the empty set: object masks and records exist only where
        pixels are actually shared.

    Raises
    ------
    ValueError
        If the images are not 2-D, full-size images differ in shape, or a
        windowed ``post_stroke`` does not fit the canvas.

    Notes
    -----
    A pixel the stroke took from another non-zero instance is a same-target
    collision: the active instance and every displaced instance are folded
    into ``object_masks`` as full per-object masks, each carrying the shared
    pixels, so the lowest-id-wins projection and the overlap overlay derive
    from the dict. The displaced instance's full pre-stroke footprint is
    captured before the integer pixels are lost.

    Once the active instance is object-backed its mask is the carried truth
    for its whole footprint, not only the shared region, so the stroke's own
    effect on it is folded too: pixels it gains over background extend the
    mask and pixels it erases shrink it. That keeps the dict in step with the
    integer layer the per-edit derive rebuilds from it, and makes overlap
    reversible: erasing the shared region empties the overlap.

    Each folded mask is kept one connected component. An erase that would
    split an instance keeps its prior footprint whole; a gain keeps its
    connected growth and drops a detached speck. A mask left empty is
    removed from the dict.
    """

    # Imported inside the function so importing this data-layer module does not
    # eagerly trigger ``ciliascope.instance_edit``'s package import, which pulls in
    # the skimage-backed split and fill geometry. The single-component reduction is
    # only needed when a stroke is actually folded.
    from ciliascope.instance_edit.single_component import reduce_to_single_component

    pre = np.asarray(pre_stroke)
    post = np.asarray(post_stroke)
    if pre.ndim != 2:
        raise ValueError(f"stroke label image must be 2-D, got {pre.shape}")
    active = int(active_id)
    canvas_shape = (int(pre.shape[0]), int(pre.shape[1]))

    if post_origin_yx is None:
        if pre.shape != post.shape:
            raise ValueError(
                f"pre/post stroke shapes differ: {pre.shape} != {post.shape}"
            )
        changed = pre != post
        if changed.any():
            ys, xs = np.where(changed)
            y0 = int(ys.min())
            y1 = int(ys.max()) + 1
            x0 = int(xs.min())
            x1 = int(xs.max()) + 1
            pre_window = pre[y0:y1, x0:x1]
            post_window = post[y0:y1, x0:x1]
        else:
            y0, y1, x0, x1 = 0, canvas_shape[0], 0, canvas_shape[1]
            pre_window = pre
            post_window = post
    else:
        if post.ndim != 2:
            raise ValueError(f"stroke post window must be 2-D, got {post.shape}")
        try:
            y0, x0 = (int(value) for value in post_origin_yx)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"post_origin_yx must be a (row, col) pair, got {post_origin_yx!r}"
            ) from exc
        y1 = y0 + int(post.shape[0])
        x1 = x0 + int(post.shape[1])
        if y0 < 0 or x0 < 0 or y1 > canvas_shape[0] or x1 > canvas_shape[1]:
            raise ValueError(
                f"post window at {(y0, x0)} with shape {post.shape} does not fit "
                f"inside stroke canvas {canvas_shape}"
            )
        pre_window = pre[y0:y1, x0:x1]
        post_window = post

    took = (
        (post_window == active)
        & (pre_window != active)
        & (pre_window != 0)
    )
    if affected_ids is None:
        displaced_ids = set(foreground_labels(pre_window[took]))
    else:
        candidates = {int(value) for value in affected_ids} - {0, active}
        displaced_ids = {
            instance_id
            for instance_id in candidates
            if bool((took & (pre_window == instance_id)).any())
        }

    masks = object_masks
    # The active instance becomes (or stays) object-backed only when it
    # shares pixels with another instance. A plain stroke that touched no
    # other instance and is not already object-backed creates no record.
    if active not in masks and not displaced_ids:
        return set()

    active_erased = (pre_window == active) & (post_window != active)
    touched = {active, *displaced_ids}
    for instance_id in touched:
        existing = masks.get(instance_id)
        prior = None if existing is None else existing.to_full_canvas().astype(bool)
        if instance_id == active:
            # The active instance's footprint is exactly what it now covers;
            # the overlap it carries is the pixels it took from others.
            full = pre == active
            full[y0:y1, x0:x1] = post_window == active
            anchor_window = took
        else:
            full = pre == instance_id
            anchor_window = took & (pre_window == instance_id)
        anchor = np.zeros(canvas_shape, dtype=bool)
        anchor[y0:y1, x0:x1] = anchor_window
        # Union any mask the instance already held so a later stroke does not
        # drop an earlier shared region. The active instance needs this as
        # much as a displaced one: once the lowest-id-wins projection reverts
        # a higher-id active instance's shared pixels out of the integer
        # layer between strokes, the next stroke's pre-image no longer shows
        # them, and rebuilding from pre/post alone would lose them.
        if prior is not None:
            full = full | prior
        erased_this_instance = instance_id == active and bool(active_erased.any())
        if instance_id == active:
            # Subtract the pixels this stroke erased so the union above
            # cannot resurrect them: erasing the shared region must shrink
            # the mask and let the overlap fall to zero.
            full[y0:y1, x0:x1] &= ~active_erased
        # An object-backed instance's mask must stay a single connected
        # component (a nucleus is one blob, and the storage layer enforces
        # it on save). A stroke that would split the instance in two is not
        # folded as a split: an erase keeps the instance's prior footprint
        # whole (the stray erase snaps back), a gain keeps its connected
        # growth and drops only a detached speck. Genuinely dividing one
        # instance is the split operation, not a brush gesture.
        full = reduce_to_single_component(
            full, prior=prior, anchor=anchor, keep_prior_whole=erased_this_instance
        )
        full = np.ascontiguousarray(full, dtype=bool)
        if not full.any():
            masks.pop(instance_id, None)
            continue
        masks[instance_id] = BBoxMask.from_full_canvas(full, canvas_shape=canvas_shape)
    return touched


def project_object_masks_onto_label_image(
    object_masks: Mapping[int, BBoxMask],
    label_image: np.ndarray,
    *,
    active_id: int | None = None,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Re-derive the integer label image from the object masks.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask
    label_image : numpy.ndarray
        The current 2-D integer label image; not modified.
    active_id : int or None
        Instance that wins within its own footprint, so its contribution,
        shared pixels included, stays visible and erasable with an
        active-label stroke.
    window : tuple of int or None
        ``(y0, y1, x0, x1)`` half-open box to restrict the rewrite to, so a
        stroke does not rewrite the whole canvas. It is grown to cover the
        active instance's bbox.

    Returns
    -------
    numpy.ndarray or None
        A new label image in which the object-backed ids are repainted from
        their masks lowest-id-wins (the active instance first). Pixels
        claimed by no object mask (non-overlapping instances and background)
        are preserved. ``None`` when there is no work or nothing changed (an
        empty mask dict, a non-2-D ``label_image``, or a re-derivation
        identical to the input), so the caller can skip the layer write.
    """

    masks = object_masks
    if not masks:
        return None
    data = np.asarray(label_image)
    if data.ndim != 2:
        return None
    canvas_shape = (int(data.shape[0]), int(data.shape[1]))

    object_ids = sorted(int(object_id) for object_id in masks)
    active = int(active_id) if active_id else 0
    # The active instance wins its own footprint; the rest resolve
    # lowest-id-wins, so paint ascending after the active instance.
    priority = ([active] if active in object_ids else []) + [
        object_id for object_id in object_ids if object_id != active
    ]

    if window is None:
        y0, y1, x0, x1 = 0, canvas_shape[0], 0, canvas_shape[1]
    else:
        y0 = max(0, int(window[0]))
        y1 = min(canvas_shape[0], int(window[1]))
        x0 = max(0, int(window[2]))
        x1 = min(canvas_shape[1], int(window[3]))
        # The active instance wins its whole footprint, not only the stroke
        # region, so its shared pixels stay visible and erasable wherever it
        # is. Grow the window to cover the active instance's bbox; it is one
        # instance, so this stays bounded, not full-canvas.
        if active in masks:
            bbox = masks[active]
            oy, ox = bbox.origin_yx
            h, w = bbox.dense.shape
            y0 = min(y0, oy)
            y1 = max(y1, oy + h)
            x0 = min(x0, ox)
            x1 = max(x1, ox + w)

    out = data.copy()
    region = (slice(y0, y1), slice(x0, x1))
    sub = out[region]
    # Clear only the object-backed ids in the window; non-object instances
    # and background keep their pixels.
    object_id_arr = np.array(object_ids, dtype=sub.dtype)
    sub[np.isin(sub, object_id_arr)] = 0
    for object_id in priority:
        windowed = masks[object_id].dense_in_window(y0, y1, x0, x1)
        if windowed is None:
            continue
        target_slice, dense = windowed
        paint_lowest_id_wins(sub[target_slice], dense, object_id)
    if np.array_equal(data, out):
        return None
    return out


def effective_instance_masks(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    base_mask: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Return explicit object masks plus implicit base-mask labels as arrays.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.
    base_mask : numpy.ndarray or None
        When given, every positive label in it without an explicit object
        record is added as an implicit instance (the cilium path); ``None``
        returns only the explicit object masks.

    Returns
    -------
    dict of int to numpy.ndarray
        Canvas-shaped boolean arrays in ascending id order, the
        ``to_full_canvas()`` of :func:`effective_instance_bbox_masks`.
    """

    return {
        object_id: np.ascontiguousarray(bbox.to_full_canvas(), dtype=np.bool_)
        for object_id, bbox in effective_instance_bbox_masks(
            object_masks, base_mask=base_mask
        ).items()
    }


def effective_instance_bbox_masks(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    base_mask: np.ndarray | None = None,
) -> dict[int, BBoxMask]:
    """Return the instances of :func:`effective_instance_masks` as bbox crops.

    Parameters
    ----------
    object_masks : mapping of int to BBoxMask or numpy.ndarray
        As :func:`instance_union_mask`.
    base_mask : numpy.ndarray or None
        As :func:`effective_instance_masks`.

    Returns
    -------
    dict of int to BBoxMask
        In ascending id order. Each instance is its tight bounding-box crop
        and origin on the canvas, so a field of many objects costs the sum of
        their bbox areas rather than one canvas per object. Explicit masks
        pass through as stored; an implicit ``base_mask`` label is cropped to
        the bounding box of its pixels and may hold more than one connected
        component, exactly as ``base_mask == label`` does.

    Raises
    ------
    ValueError
        If ``base_mask`` is not 2-D, no canvas shape can be inferred, or an
        object mask is malformed.
    """

    base = None if base_mask is None else np.asarray(base_mask)
    expected_shape = _resolve_projection_shape(object_masks, shape=None, base=base)
    if base is not None and base.ndim != 2:
        raise ValueError(f"base_mask must be 2-D, got {base.shape}")
    effective: dict[int, BBoxMask] = dict(
        _normalized_object_masks(object_masks, expected_shape=expected_shape)
    )
    if base is not None:
        for label, (row_slice, col_slice) in _projection_only_label_slices(
            base, set(effective)
        ):
            effective[label] = BBoxMask(
                origin_yx=(int(row_slice.start), int(col_slice.start)),
                dense=_dense_region_for_label(base, label, (row_slice, col_slice)),
                canvas_shape=expected_shape,
            )
    return dict(sorted(effective.items()))


def lift_projection_to_object_masks(
    projection: np.ndarray,
    existing_object_masks: Mapping[int, BBoxMask],
) -> dict[int, BBoxMask]:
    """Back every projection label that lacks an object mask with a single BBoxMask.

    Parameters
    ----------
    projection : numpy.ndarray
        2-D integer label projection.
    existing_object_masks : mapping of int to BBoxMask
        The canonical per-object masks.

    Returns
    -------
    dict of int to BBoxMask
        One single-connected-component mask per projection-only label, the
        bbox crop of the pixels that label claims in the projection: the
        masks to merge into the dict so every instance is object-backed.

    Raises
    ------
    ValueError
        If ``projection`` is not 2-D.
    ProjectionLiftError
        If a projection-only label's pixels form more than one 8-connected
        component.

    Notes
    -----
    The per-object boolean mask dict is canonical truth; a label present in
    the integer projection but absent from it is an instance that was only
    ever represented by the lossy projection. A label already in
    ``existing_object_masks`` is left untouched and omitted from the result:
    its stored mask may carry overlap pixels the lowest-id-wins projection
    cannot show, so it is never rebuilt from the projection. A label whose
    pixels are not one connected component is a malformed projection (every
    liftable label is one blob by the one-instance-one-component and
    lowest-id-wins invariants), so it is refused rather than silently
    reduced.
    """

    proj = np.asarray(projection)
    if proj.ndim != 2:
        raise ValueError(f"projection must be 2-D, got {proj.shape}")
    canvas_shape = (int(proj.shape[0]), int(proj.shape[1]))
    backed = {int(object_id) for object_id in existing_object_masks.keys()}
    lifted: dict[int, BBoxMask] = {}
    for label, region_slice in _projection_only_label_slices(proj, backed):
        dense = _dense_region_for_label(proj, label, region_slice)
        component_count = _connected_component_count(dense)
        if component_count > 1:
            raise ProjectionLiftError(
                label=label,
                component_count=component_count,
                canvas_shape=canvas_shape,
            )
        if component_count == 0:
            continue
        row_slice, col_slice = region_slice
        lifted[label] = BBoxMask(
            origin_yx=(int(row_slice.start), int(col_slice.start)),
            dense=dense,
            canvas_shape=canvas_shape,
        )
    return lifted


def find_multicomponent_projection_only_label(
    projection: np.ndarray,
    backed_ids: Iterable[int],
) -> tuple[int, int] | None:
    """Return ``(label, component_count)`` of the first malformed lift label.

    Parameters
    ----------
    projection : numpy.ndarray
        Integer label projection.
    backed_ids : iterable of int
        Ids that have a canonical object mask.

    Returns
    -------
    tuple of int or None
        The lowest positive label not in ``backed_ids`` whose pixels form two
        or more 8-connected components, with that count; ``None`` when there
        is none or ``projection`` is not 2-D.

    Notes
    -----
    A projection-only label has no canonical object mask and must be a single
    8-connected blob. A multi-component label that *is* backed is canonical
    (its stored mask may carry overlap the lossy projection cannot show), so
    backed ids are skipped.
    """

    proj = np.asarray(projection)
    if proj.ndim != 2:
        return None
    for label, region_slice in _projection_only_label_slices(
        proj,
        {int(object_id) for object_id in backed_ids},
    ):
        component_count = _connected_component_count(
            _dense_region_for_label(proj, label, region_slice)
        )
        if component_count > 1:
            return int(label), component_count
    return None


def _projection_only_label_slices(
    projection: np.ndarray,
    backed_ids: set[int],
) -> tuple[tuple[int, tuple[slice, slice]], ...]:
    """Return bbox slices for positive labels absent from ``backed_ids``."""

    proj = np.asarray(projection)
    if proj.ndim != 2:
        return ()
    labels = tuple(label for label in label_ids(proj) if label not in backed_ids)
    if not labels:
        return ()
    max_label = labels[-1]
    if max_label > max(1_000_000, len(labels) * 64):
        return tuple(
            (label, _region_slice_for_sparse_label(proj, label))
            for label in labels
        )

    object_slices = ndimage_find_objects(proj, max_label=max_label)
    selected: list[tuple[int, tuple[slice, slice]]] = []
    for label in labels:
        index = int(label) - 1
        if index < 0 or index >= len(object_slices):
            continue
        region_slice = object_slices[index]
        if region_slice is None:
            continue
        row_slice, col_slice = region_slice
        selected.append((int(label), (row_slice, col_slice)))
    return tuple(selected)


def _region_slice_for_sparse_label(
    projection: np.ndarray,
    label: int,
) -> tuple[slice, slice]:
    rows, cols = np.nonzero(np.asarray(projection) == int(label))
    if rows.size == 0:
        raise ValueError(f"positive label {label} is absent from projection")
    return (
        slice(int(rows.min()), int(rows.max()) + 1),
        slice(int(cols.min()), int(cols.max()) + 1),
    )


def _dense_region_for_label(
    projection: np.ndarray,
    label: int,
    region_slice: tuple[slice, slice],
) -> np.ndarray:
    row_slice, col_slice = region_slice
    return np.ascontiguousarray(
        np.asarray(projection)[row_slice, col_slice] == int(label),
        dtype=np.bool_,
    )


def _connected_component_count(region: np.ndarray) -> int:
    _labelled, count = label_components(
        np.ascontiguousarray(region, dtype=bool), 8
    )
    return int(count)


def _resolve_projection_shape(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    shape: tuple[int, int] | None,
    base: np.ndarray | None,
) -> tuple[int, int]:
    """Resolve the (Y, X) canvas shape from shape, base_mask, or object masks."""

    if shape is not None:
        if len(shape) != 2:
            raise ValueError(f"shape must be (Y, X), got {shape!r}")
        return tuple(int(dim) for dim in shape)
    if base is not None:
        if base.ndim != 2:
            raise ValueError(f"base_mask must be 2-D, got {base.shape}")
        return tuple(int(dim) for dim in base.shape)
    for _object_id, raw_mask in object_masks.items():
        if isinstance(raw_mask, BBoxMask):
            return raw_mask.canvas_shape
        array = np.asarray(raw_mask)
        if array.ndim == 2:
            return tuple(int(dim) for dim in array.shape)
    raise ValueError(
        "cannot infer projection shape: pass shape= or base_mask=, "
        "or supply at least one object mask"
    )


def _normalized_object_masks(
    object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    expected_shape: tuple[int, int] | None = None,
    noun: str = "object",
) -> list[tuple[int, BBoxMask]]:
    """Return BBoxMask views of the input masks sorted by object id.

    Accepts either ``BBoxMask`` (passed through after a canvas-shape
    cross-check) or ``np.ndarray`` (converted via
    :meth:`BBoxMask.from_full_canvas`, which enforces single-connected-
    component geometry). When ``expected_shape`` is supplied, every returned
    bbox has that ``canvas_shape``.
    """

    normalized: list[tuple[int, BBoxMask]] = []
    observed_shape: tuple[int, int] | None = expected_shape
    for raw_id, raw_mask in sorted(object_masks.items(), key=lambda item: int(item[0])):
        object_id = int(raw_id)
        if object_id < 1:
            raise ValueError(f"{noun} object ids must be >= 1, got {object_id}")
        if isinstance(raw_mask, BBoxMask):
            bbox = raw_mask
        else:
            array = np.asarray(raw_mask)
            if array.dtype != np.bool_:
                raise ValueError(f"{noun} object {object_id} mask must have bool dtype")
            if array.ndim != 2:
                raise ValueError(
                    f"{noun} object {object_id} mask must be 2-D, got {array.shape}"
                )
            canvas_shape = (
                observed_shape
                if observed_shape is not None
                else tuple(int(dim) for dim in array.shape)
            )
            if tuple(array.shape) != canvas_shape:
                raise ValueError(
                    f"{noun} object {object_id} mask shape {tuple(array.shape)} "
                    f"does not match expected shape {canvas_shape}"
                )
            bbox = BBoxMask.from_full_canvas(array, canvas_shape=canvas_shape)
        if observed_shape is None:
            observed_shape = bbox.canvas_shape
        if bbox.canvas_shape != observed_shape:
            raise ValueError(
                f"{noun} object {object_id} mask shape {bbox.canvas_shape} "
                f"does not match expected shape {observed_shape}"
            )
        normalized.append((object_id, bbox))
    return normalized
