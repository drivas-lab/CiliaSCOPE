"""Normalize instance label arrays so every id is a single 8-connected region.

The measurement layer assumes each instance occupies one 8-connected
component. Multi-component ids reach the measurement entry points by
several routes: prediction merges, sample-package round-trips,
neighbor pinching during polygon raster commits, drag-commit writes
outside any session. ``split_multicomponent_ids`` is the shared
cleanup primitive: each multi-component id keeps its largest
component under the original id and reassigns the smaller components
to fresh ids past ``mask.max()``.

Determinism. ``np.unique`` returns ids in ascending order; equal-area
components break ties on the row-major coordinate of each component's
first pixel (the smallest flat index where the component appears).
The tie-break is a property of the input array, not of the labeling
library, so two calls on identical on-disk bytes produce identical
in-memory results across NumPy/SciPy versions and machines.
Load-time auto-split is therefore idempotent without a manifest
mutation.

Precondition: instance ids are non-negative integers (the mask
schemas store ids as ``uint16``). Negative ids are treated as
background and ignored, matching the convention in the rest of
``instance_edit``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects as ndimage_find_objects

from ciliascope.data.labels import label_ids
from ciliascope.instance_edit._labels import copy_with_fresh_label_capacity
from ciliascope.numerics.mask.connected_components import (
    label as _label_components,
)


def count_connected_components(
    footprint: np.ndarray,
    *,
    connectivity: int = 8,
) -> int:
    """Return the number of connected components of a boolean ``footprint``.

    ``connectivity`` selects the structuring element: ``8`` uses the
    full 3x3 neighbourhood (diagonals connect), ``4`` uses the
    plus-shaped neighbourhood (only edge-adjacent pixels connect). The
    labelling is :func:`ciliascope.numerics.mask.connected_components.label`;
    this wrapper keeps only the count. The
    measurement layer's single-component invariant is 8-connected,
    matching :func:`split_multicomponent_ids`.
    """

    if connectivity not in (4, 8):
        raise ValueError(
            f"connectivity must be 4 or 8, got {connectivity!r}"
        )
    _, count = _label_components(
        np.ascontiguousarray(footprint, dtype=bool), connectivity
    )
    return int(count)


def _connected_components(
    footprint: np.ndarray,
    *,
    connectivity: int = 8,
) -> tuple[np.ndarray, int]:
    components, count = _label_components(
        np.ascontiguousarray(footprint, dtype=bool), connectivity
    )
    return np.asarray(components), int(count)


@dataclass(frozen=True)
class SplitRecord:
    """One auto-split event: the source id, the largest component that
    keeps the id, the fresh ids assigned to smaller components, and the
    component sizes (largest first)."""

    source_id: int
    surviving_id: int
    new_ids: tuple[int, ...]
    component_sizes: tuple[int, ...]


def split_multicomponent_ids(
    mask: np.ndarray,
) -> tuple[np.ndarray, list[SplitRecord]]:
    """Return ``(new_mask, splits)`` where every nonzero id in ``new_mask``
    occupies exactly one 8-connected component.

    For each id whose footprint covers more than one 8-connected
    component, the largest component keeps the original id and each
    smaller component receives a fresh id starting from ``mask.max() + 1``.
    The input array is not mutated. Equal-area components break ties on
    ascending row-major component index, so repeated calls on identical
    bytes return identical results.
    """

    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape!r}")

    label_regions = _positive_label_regions(arr)
    multi_component_ids = _multi_component_ids(
        arr,
        label_regions=label_regions,
    )
    splits: list[SplitRecord] = []
    if not multi_component_ids:
        return arr.copy(), splits

    fresh_label_count = sum(count - 1 for _, count in multi_component_ids)
    new_mask = copy_with_fresh_label_capacity(
        arr, fresh_label_count=fresh_label_count
    )
    next_id = int(arr.max()) + 1
    region_by_label = dict(label_regions)
    for source_id, _ in multi_component_ids:
        region_slice = region_by_label[source_id]
        footprint = arr[region_slice] == source_id
        components, count = _connected_components(footprint)
        component_descriptors = _ranked_component_descriptors(components, int(count))
        target_region = new_mask[region_slice]
        new_ids: list[int] = []
        for descriptor in component_descriptors[1:]:
            target_region[components == descriptor.component_index] = next_id
            new_ids.append(next_id)
            next_id += 1
        splits.append(
            SplitRecord(
                source_id=int(source_id),
                surviving_id=int(source_id),
                new_ids=tuple(new_ids),
                component_sizes=tuple(d.size for d in component_descriptors),
            )
        )
    return new_mask, splits


@dataclass(frozen=True)
class _ComponentDescriptor:
    """Internal sort key for components of a single source id."""

    size: int
    first_pixel_flat_index: int
    component_index: int


def _ranked_component_descriptors(
    components: np.ndarray, count: int
) -> list[_ComponentDescriptor]:
    """Return component descriptors ordered largest-first, breaking ties
    on the row-major position of the component's first pixel.

    The position-based tie-break makes the surviving id a deterministic
    property of the mask's pixel layout rather than a property of the
    labeling library's scan order, so cross-version behaviour is
    identical.
    """

    descriptors: list[_ComponentDescriptor] = []
    flat = components.ravel()
    for component_index in range(1, count + 1):
        member = flat == component_index
        first_pixel = int(np.argmax(member))
        descriptors.append(
            _ComponentDescriptor(
                size=int(member.sum()),
                first_pixel_flat_index=first_pixel,
                component_index=component_index,
            )
        )
    descriptors.sort(
        key=lambda d: (-d.size, d.first_pixel_flat_index, d.component_index)
    )
    return descriptors


def split_multicomponent_ids_except(
    mask: np.ndarray,
    *,
    protected_ids: set[int],
) -> tuple[np.ndarray, tuple[SplitRecord, ...]]:
    """Like :func:`split_multicomponent_ids` but leave ``protected_ids`` alone.

    A protected id is one whose canonical geometry lives elsewhere: a
    per-object boolean mask that may carry overlap the lossy lowest-id-wins
    projection cannot show. Such an id's projection footprint can legitimately
    read as more than one component (a lower id occludes its middle), so it must
    not be split. Every other multi-component id is split exactly as
    :func:`split_multicomponent_ids` does: the largest component keeps the id
    and each smaller component receives a fresh id past ``mask.max()``, with the
    same deterministic largest-first / row-major tie-break.
    """

    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape!r}")

    protected = {int(value) for value in protected_ids}
    split_sources: list[tuple[int, int]] = []
    label_regions = _positive_label_regions(arr)
    region_by_label = dict(label_regions)
    for source_id, region_slice in label_regions:
        if source_id in protected:
            continue
        footprint = arr[region_slice] == source_id
        _components, count = _connected_components(footprint)
        if int(count) > 1:
            split_sources.append((source_id, int(count)))

    if not split_sources:
        return arr.copy(), ()

    fresh_label_count = sum(count - 1 for _source_id, count in split_sources)
    new_mask = copy_with_fresh_label_capacity(arr, fresh_label_count=fresh_label_count)
    next_id = int(arr.max()) + 1
    splits: list[SplitRecord] = []
    for source_id, _count in split_sources:
        region_slice = region_by_label[source_id]
        footprint = arr[region_slice] == source_id
        components, count = _connected_components(footprint)
        component_descriptors = _ranked_component_descriptors(components, int(count))
        target_region = new_mask[region_slice]
        new_ids: list[int] = []
        for descriptor in component_descriptors[1:]:
            target_region[components == descriptor.component_index] = next_id
            new_ids.append(next_id)
            next_id += 1
        splits.append(
            SplitRecord(
                source_id=source_id,
                surviving_id=source_id,
                new_ids=tuple(new_ids),
                component_sizes=tuple(d.size for d in component_descriptors),
            )
        )
    return new_mask, tuple(splits)


def _positive_label_regions(
    arr: np.ndarray,
    *,
    labels: tuple[int, ...] | None = None,
) -> tuple[tuple[int, tuple[slice, slice]], ...]:
    """Return ``(label, bbox)`` pairs for positive labels in ascending order.

    ``labels`` are the positive labels of ``arr`` in ascending order when
    the caller already holds them; finding them is most of the cost on a
    large mask.
    """

    if arr.size == 0:
        return ()
    if labels is None:
        labels = label_ids(arr)
    if not labels:
        return ()

    max_label = labels[-1]
    if max_label > max(1_000_000, len(labels) * 64):
        return tuple(
            (label, _region_slice_for_sparse_label(arr, label))
            for label in labels
        )

    objects = ndimage_find_objects(arr, max_label=max_label)
    regions: list[tuple[int, tuple[slice, slice]]] = []
    for label in labels:
        region_slice = objects[label - 1]
        if region_slice is None:
            continue
        if len(region_slice) != 2:
            raise ValueError(f"mask must be 2-D, got shape {arr.shape!r}")
        regions.append((label, (region_slice[0], region_slice[1])))
    return tuple(regions)


def _region_slice_for_sparse_label(
    arr: np.ndarray,
    label: int,
) -> tuple[slice, slice]:
    rows, cols = np.nonzero(arr == label)
    if rows.size == 0:
        raise ValueError(f"positive label {label} is absent from mask")
    return (
        slice(int(rows.min()), int(rows.max()) + 1),
        slice(int(cols.min()), int(cols.max()) + 1),
    )


def multi_component_label_ids(
    mask: np.ndarray,
    *,
    protected_ids: Iterable[int] = (),
    known_label_ids: Iterable[int] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return ``(id, piece_count)`` for every id :func:`split_multicomponent_ids_except` splits.

    An id is reported when its pixels form more than one 8-connected piece,
    in ascending id order. ``protected_ids`` are left out for the reason
    given on :func:`split_multicomponent_ids_except`: their geometry is held
    by a per-object mask, and the projection may show them in several
    pieces where a lower id covers their middle. The mask is only read. A
    mask that is not 2-D holds class planes, not instance ids, and reports
    nothing.

    ``known_label_ids`` are the positive labels of ``mask`` when the caller
    already holds them. Finding them takes most of the time on a large
    mask, so a caller that checks after every edit passes its own list.
    """

    arr = np.asarray(mask)
    if arr.ndim != 2:
        return ()
    protected = {int(value) for value in protected_ids}
    labels = (
        None
        if known_label_ids is None
        else tuple(sorted(int(value) for value in known_label_ids if int(value) > 0))
    )
    regions = _positive_label_regions(arr, labels=labels)
    return tuple(
        (source_id, count)
        for source_id, count in _multi_component_ids(arr, label_regions=regions)
        if source_id not in protected
    )


def _multi_component_ids(
    arr: np.ndarray,
    *,
    label_regions: tuple[tuple[int, tuple[slice, slice]], ...] | None = None,
) -> list[tuple[int, int]]:
    """Return ``[(id, component_count), ...]`` for ids that span more than
    one 8-connected component, in ascending id order. Background (id 0)
    and any negative ids in signed-dtype masks are ignored."""

    multi: list[tuple[int, int]] = []
    regions = label_regions if label_regions is not None else _positive_label_regions(arr)
    for source_id, region_slice in regions:
        footprint = arr[region_slice] == source_id
        _, count = _connected_components(footprint)
        if int(count) > 1:
            multi.append((source_id, int(count)))
    return multi
