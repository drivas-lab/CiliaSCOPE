"""Nucleus instance-merge geometry.

The geometry behind merging several nucleus (or cilium) instance labels in a
label image into one: the pairwise distance check that decides whether a
selection is close enough to merge, and the relabel, fill, close and hull
operations that perform the merge. Every operation merges into the lowest
selected id and refuses with ``ValueError`` rather than producing a label
that silently changes another object.

Every function takes ``mask``, a 2-D integer label image whose values fit in
int64, and integer instance ids, and raises ``TypeError`` for a non-integer
label image or an id that is a bool or not an integer, and ``ValueError``
for a label image that is not 2-D or does not fit int64.

Notes
-----
Pairwise instance distance is the exact Euclidean centre-to-centre distance
between the two closest pixels, taken over each label's inner-boundary
pixels rather than a full-frame distance transform. Two distinct labels never
share a pixel, so the closest pair is between disjoint pixel sets; the
closest pixel of each label has a neighbour stepping toward the other label
that is not its own label, so it is an inner boundary pixel, and the minimum
over boundary pixels is the minimum over all pixels.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.geometry import min_distance
from ciliascope.numerics.mask.connected_components import label
from ciliascope.numerics.mask.shape_descriptors import convex_hull_image, foreground_bounds
from ciliascope.numerics.mask.morphology import binary_close, fill_holes
from ciliascope.numerics.nucleus._validation import int64_label_image, integer_argument
from ciliascope.numerics.nucleus.proximity import collect_label_footprints

TOUCHING_FRAGMENT_DISTANCE_PX = 2.0
"""Centre-to-centre pixel distance at or below which two fragments count as one touching set.

Adjacent pixels are 1.0 px apart and a one-pixel background split line leaves
the bracketing pixels 2.0 px apart, so 2.0 admits both while excluding any
wider gap.
"""

_CARDINAL_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL_OFFSETS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _label_image(mask) -> np.ndarray:
    """Return ``mask`` as a 2-D ``int64`` label image without changing identities."""
    return int64_label_image(mask)


def _id_list(instance_ids) -> list[int]:
    return [integer_argument(value, "instance_ids", -(2**63), 2**63 - 1)
            for value in instance_ids]


def _joined(ids) -> str:
    return ", ".join(str(value) for value in ids)


def _merge_target(ids: list[int]) -> int:
    """The lowest selected id; a merge needs at least two ids."""
    if len(ids) < 2:
        raise ValueError(f"merge needs at least two instance ids to merge, got {len(ids)}")
    return min(ids)


def _relabel_to_target(mask: np.ndarray, selected: np.ndarray, target: int) -> np.ndarray:
    """Copy of ``mask`` with every selected pixel set to ``target``."""
    return np.where(selected, np.int64(target), mask)


def _shifted(array: np.ndarray, d_row: int, d_col: int, fill) -> np.ndarray:
    """``out[r, c] = array[r + d_row, c + d_col]``, ``fill`` where that falls outside."""
    rows, cols = array.shape
    out = np.full((rows, cols), fill, dtype=array.dtype)
    src_rows = slice(max(d_row, 0), rows + min(d_row, 0))
    dst_rows = slice(max(-d_row, 0), rows + min(-d_row, 0))
    src_cols = slice(max(d_col, 0), cols + min(d_col, 0))
    dst_cols = slice(max(-d_col, 0), cols + min(-d_col, 0))
    out[dst_rows, dst_cols] = array[src_rows, src_cols]
    return out


# ----------------------------------------------------------------------------
# Merge-distance check
# ----------------------------------------------------------------------------


class _DisjointSet:
    """Union-find over ``0..n`` with path halving and union by size."""

    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._size = [1] * n

    def find(self, item: int) -> int:
        parent = self._parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def component_count(self) -> int:
        return len({self.find(item) for item in range(len(self._parent))})


def pairwise_instance_min_distances(mask, ids) -> dict[tuple[int, int], float]:
    """Minimum centre-to-centre pixel distance for every unordered pair of ``ids``.

    Parameters
    ----------
    mask
        2-D integer label image.
    ids
        Iterable of integer instance ids.

    Returns
    -------
    dict
        Distance in pixels keyed by the pair sorted ascending, in ascending
        key order. An id that is not a positive label present in ``mask``
        contributes no pairs.

    Raises
    ------
    TypeError, ValueError
        For an invalid label image or id (module docstring).
    """
    labels = _label_image(mask)
    id_list = _id_list(ids)
    footprints = collect_label_footprints(labels)
    distances: dict[tuple[int, int], float] = {}
    for left_index, left_id in enumerate(id_list):
        left = footprints.get(left_id)
        if left is None:
            continue
        for right_id in id_list[left_index + 1 :]:
            right = footprints.get(right_id)
            if right is None:
                continue
            distance = min_distance(left.boundary, right.boundary)
            if distance is None:
                raise ValueError(
                    "distinct in-frame instance labels have a non-empty inner-boundary minimum"
                )
            distances[(min(left_id, right_id), max(left_id, right_id))] = distance
    return dict(sorted(distances.items()))


def check_merge_distance(mask, instance_ids) -> dict:
    """The merge-distance geometry for a selection of instance ids.

    Pairs at or below :data:`TOUCHING_FRAGMENT_DISTANCE_PX` are joined into
    clusters. The caller validates that the ids are distinct and present and
    builds the user-facing message.

    Parameters
    ----------
    mask
        2-D integer label image.
    instance_ids
        Iterable of integer instance ids.

    Returns
    -------
    dict
        ``allowed`` (the ids form one touching cluster), ``min_distance_px``
        (nearest separation among all selected pairs, ``inf`` when there is
        no pair), ``max_distance_px`` (the touching threshold) and
        ``blocked_component_gap_px`` (the closest separation between two
        different clusters, ``None`` when allowed).

    Raises
    ------
    TypeError, ValueError
        For an invalid label image or id (module docstring).
    """
    labels = _label_image(mask)
    ids = _id_list(instance_ids)
    pair_distances = pairwise_instance_min_distances(labels, ids)
    max_distance_px = TOUCHING_FRAGMENT_DISTANCE_PX
    min_distance_px = min(pair_distances.values(), default=float("inf"))

    index_of = {value: index for index, value in enumerate(ids)}
    clusters = _DisjointSet(len(ids))
    for (left_id, right_id), distance in pair_distances.items():
        if distance <= max_distance_px:
            clusters.union(index_of[left_id], index_of[right_id])
    allowed = clusters.component_count() == 1

    blocked_component_gap_px = None
    if not allowed:
        closest = float("inf")
        for (left_id, right_id), distance in pair_distances.items():
            if not clusters.connected(index_of[left_id], index_of[right_id]):
                closest = min(closest, distance)
        blocked_component_gap_px = closest

    return {
        "allowed": allowed,
        "min_distance_px": min_distance_px,
        "max_distance_px": max_distance_px,
        "blocked_component_gap_px": blocked_component_gap_px,
    }


# ----------------------------------------------------------------------------
# Relabel merges
# ----------------------------------------------------------------------------


def merge_instances(mask, instance_ids) -> np.ndarray:
    """Merge ``instance_ids`` into their minimum after an 8-adjacency check.

    The caller validates that the ids are distinct and present.

    Parameters
    ----------
    mask
        2-D integer label image.
    instance_ids
        Iterable of integer instance ids.

    Returns
    -------
    numpy.ndarray
        A new ``int64`` label image with every selected pixel set to the
        lowest selected id.

    Raises
    ------
    TypeError
        For an invalid label image or id (module docstring).
    ValueError
        When the 8-connected union of the selected ids is not one component
        (the merged label must stay connected), for fewer than two ids, or
        for an invalid label image or id.
    """
    labels = _label_image(mask)
    ids = _id_list(instance_ids)
    target = _merge_target(ids)
    selected = np.isin(labels, ids)
    _, component_count = label(selected, 8)
    if component_count > 1:
        raise ValueError(
            f"merge_instances refused: selected ids [{_joined(sorted(ids))}] are not "
            f"8-adjacent (their union spans {component_count} components). For nuclei, "
            "use hull_merge_nucleus_instances to merge disjoint fragments into one "
            "nucleus. Cilia have no disjoint merge entry point; split fragments or "
            "re-trace to combine."
        )
    return _relabel_to_target(labels, selected, target)


def _component_touches_background(
    data: np.ndarray, components: np.ndarray, count: int, offsets
) -> np.ndarray:
    """Per gap component (index ``1..count``), whether it has a background neighbour at ``offsets``.

    A neighbour counts when it is in bounds, background (``0``) in ``data``,
    and not part of the same component.
    """
    touches = np.zeros(count + 1, dtype=bool)
    in_component = components > 0
    for d_row, d_col in offsets:
        neighbour_value = _shifted(data, d_row, d_col, np.int64(-1))
        neighbour_component = _shifted(components, d_row, d_col, np.int64(-1))
        opening = (
            in_component
            & (neighbour_value == 0)
            & (neighbour_component != components)
        )
        touches[components[opening]] = True
    return touches


def _one_pixel_split_line_gap(data: np.ndarray, selected_ids: list[int]) -> np.ndarray:
    """Background pixels bracketed along an axis by two different selected ids.

    That bracket is the signature of a one-pixel split line between two
    fragments. Bracketed components that open to other background only
    through a diagonal step are removed, because filling them would leak
    across that diagonal.
    """
    rows, cols = data.shape
    gap = np.zeros((rows, cols), dtype=bool)
    is_background = data == 0
    if rows >= 3:
        before = data[:-2, :]
        after = data[2:, :]
        gap[1:-1, :] |= (
            is_background[1:-1, :]
            & (before != after)
            & np.isin(before, selected_ids)
            & np.isin(after, selected_ids)
        )
    if cols >= 3:
        before = data[:, :-2]
        after = data[:, 2:]
        gap[:, 1:-1] |= (
            is_background[:, 1:-1]
            & (before != after)
            & np.isin(before, selected_ids)
            & np.isin(after, selected_ids)
        )
    components, count = label(gap, 8)
    if count == 0:
        return gap
    cardinal_open = _component_touches_background(data, components, count, _CARDINAL_OFFSETS)
    diagonal_open = _component_touches_background(data, components, count, _DIAGONAL_OFFSETS)
    diagonal_only = diagonal_open & ~cardinal_open
    diagonal_only[0] = False
    return gap & ~diagonal_only[components]


def merge_instances_filled(mask, instance_ids) -> np.ndarray:
    """Merge ``instance_ids`` into their minimum and fill enclosed gaps inside the union.

    Unlike :func:`merge_instances` this accepts a selection separated by a
    one-pixel split line, so it does not check adjacency.

    Parameters
    ----------
    mask
        2-D integer label image.
    instance_ids
        Iterable of integer instance ids.

    Returns
    -------
    numpy.ndarray
        A new ``int64`` label image. The selected pixels, background enclosed
        by the merged union (background treated as 8-connected, so a gap that
        reaches the exterior through a diagonal step stays open) and one-pixel
        split-line gaps between two selected fragments become the lowest
        selected id. Background connected to the
        array exterior stays background; pixels carrying other nonzero labels
        are preserved.

    Raises
    ------
    TypeError
        For an invalid label image or id (module docstring).
    ValueError
        For fewer than two ids, or an invalid label image or id.

    Notes
    -----
    A split-line gap is a background pixel bracketed along a row or a column
    by two different selected ids. A bracketed component that opens to
    other background only through a diagonal step is left unfilled, because
    filling it would leak across that diagonal.
    """
    labels = _label_image(mask)
    ids = _id_list(instance_ids)
    target = _merge_target(ids)
    result = _relabel_to_target(labels, np.isin(labels, ids), target)

    filled = fill_holes(result == target, 8)
    split_line_gap = _one_pixel_split_line_gap(labels, ids)
    enclosed_background = filled & (result == 0)
    result[enclosed_background | split_line_gap] = target
    return result


# ----------------------------------------------------------------------------
# Nucleus wrap and hull merges
# ----------------------------------------------------------------------------


def wrap_merge_nucleus_instances(mask, instance_ids, radius_px) -> np.ndarray:
    """Merge selected nucleus fragments by a bounded-radius binary closing.

    Closes the selected union with a Euclidean disk of ``radius_px``, keeping
    every selected pixel, then relabels the selected and newly closed
    background pixels to ``min(instance_ids)``. The caller validates that the
    ids are distinct and present and that ``radius_px`` is positive when
    closing a gap.

    Parameters
    ----------
    mask
        2-D integer label image.
    instance_ids
        Iterable of integer instance ids.
    radius_px
        Disk radius in pixels, an integer in ``[0, 2**32 - 1]``; zero leaves
        the selected union unchanged.

    Returns
    -------
    numpy.ndarray
        A new ``int64`` label image.

    Raises
    ------
    TypeError
        For an invalid label image, id or radius type.
    ValueError
        When the closing would cover a pixel carrying an unselected nonzero
        label, when the radius does not connect the fragments into one
        8-connected component, when no selected pixel is present, when fewer
        than two ids are supplied, or for an out-of-range radius or an
        invalid label image or id.
    """
    labels = _label_image(mask)
    ids = _id_list(instance_ids)
    radius = integer_argument(radius_px, "radius_px", 0, 2**32 - 1)
    target = _merge_target(ids)
    rows, cols = labels.shape
    selected_union = np.isin(labels, ids)
    protected = (labels != 0) & ~selected_union

    bounds = foreground_bounds(selected_union)
    if bounds is None:
        raise ValueError("merge refused: no selected pixels to wrap")
    row_start, row_end, col_start, col_end = bounds
    crop = (
        slice(max(row_start - radius, 0), min(row_end + radius, rows)),
        slice(max(col_start - radius, 0), min(col_end + radius, cols)),
    )
    crop_selected = selected_union[crop]
    crop_protected = protected[crop]

    closed = binary_close(crop_selected, radius)
    crop_candidate = closed | crop_selected
    if np.any(crop_candidate & ~crop_selected & crop_protected):
        raise ValueError(
            "wrap_merge_nucleus_instances refused: the selected radius would overwrite "
            "another label. Adjust the selection, lower the radius, or split the "
            "obstructing label first."
        )
    _, component_count = label(crop_candidate, 8)
    if component_count != 1:
        raise ValueError(
            f"wrap_merge_nucleus_instances refused: radius_px={radius} does not connect "
            "the selected nucleus fragments. Choose a larger radius or adjust the selection."
        )

    result = _relabel_to_target(labels, selected_union, target)
    crop_result = result[crop]
    crop_result[crop_candidate & (crop_result == 0)] = target
    return result


def hull_merge_nucleus_instances(mask, instance_ids) -> np.ndarray:
    """Merge selected nucleus fragments into the convex hull of their union.

    The caller validates that the ids are distinct and present.

    Parameters
    ----------
    mask
        2-D integer label image.
    instance_ids
        Iterable of integer instance ids.

    Returns
    -------
    numpy.ndarray
        A new ``int64`` label image in which every pixel of the rasterized
        convex hull
        (:func:`ciliascope.numerics.mask.shape_descriptors.convex_hull_image`)
        is ``min(instance_ids)``: one simply connected body regardless of
        fragment separation.

    Raises
    ------
    TypeError
        For an invalid label image or id (module docstring).
    ValueError
        When the hull would cover a pixel carrying an unselected nonzero
        label (naming those ids in ascending order), when no selected pixel
        is present, when fewer than two ids are supplied, or for an invalid
        label image or id.
    """
    labels = _label_image(mask)
    ids = _id_list(instance_ids)
    target = _merge_target(ids)
    selected_union = np.isin(labels, ids)
    if not selected_union.any():
        raise ValueError("merge refused: no selected pixels to wrap")

    hull = convex_hull_image(selected_union)
    covered = labels[hull]
    engulfed = np.unique(covered[(covered != 0) & ~np.isin(covered, ids)])
    if engulfed.size:
        raise ValueError(
            "hull_merge_nucleus_instances refused: the convex hull would engulf "
            f"unselected nucleus id(s) {_joined(engulfed.tolist())}. Select that nucleus "
            "too, or move it out of the merged region first."
        )

    result = _relabel_to_target(labels, selected_union, target)
    result[hull] = target
    return result
