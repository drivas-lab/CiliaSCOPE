"""Merge multiple instance ids in a label array under the lowest id.

The geometry (adjacency validation, enclosed-background and split-line
fill, bounded-radius closing, convex-hull merge, and the pairwise
merge-distance check) lives in :mod:`ciliascope.numerics.nucleus.merge`. These
wrappers validate inputs, convert the label array to ``int64``, rebuild the
``MergeDistanceCheck`` dataclass, and compose the user-facing distance
message; they add no numerical logic. The operations are 2-D: the tool's
label images are 2-D, so a higher-rank array raises rather than silently
taking a different path.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ciliascope.contracts.validators import require_positive_float
from ciliascope.errors import InputRefusal
from ciliascope.numerics.mask.connected_components import (
    label as _label,
)
from ciliascope.numerics.nucleus.merge import check_merge_distance as _check_merge_distance
from ciliascope.numerics.nucleus.merge import hull_merge_nucleus_instances as _hull_merge
from ciliascope.numerics.nucleus.merge import merge_instances as _merge_instances
from ciliascope.numerics.nucleus.merge import (
    merge_instances_filled as _merge_instances_filled,
)
from ciliascope.numerics.nucleus.merge import wrap_merge_nucleus_instances as _wrap_merge


MergePolicy = Literal["disconnected"]
"""Policy controlling how ``merge_instances`` validates its input.

``disconnected`` (default and only policy today): the 8-connected
union of the selected ids must form one component before relabeling.
A non-adjacent selection raises ``ValueError`` with a message
pointing at ``hull_merge_nucleus_instances`` (nucleus only). The
parameter is keyword-only so callers can ignore it; future policies
land here without changing existing call sites."""


@dataclass(frozen=True)
class MergeDistanceCheck:
    allowed: bool
    min_distance_px: float
    max_distance_px: float
    message: str


def merge_instances(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
    policy: MergePolicy = "disconnected",
) -> np.ndarray:
    """Return a copy of ``mask`` with ``instance_ids`` unified under their min.

    The caller supplies two or more distinct non-zero instance ids that
    are all present in the mask. With the default ``disconnected``
    policy the 8-connected union of the selected ids must form one
    component before the relabel; a non-adjacent selection raises
    ``ValueError`` with a message pointing at
    ``hull_merge_nucleus_instances`` (the nucleus entry point for
    deliberately declaring fragments to be one object). The result
    carries every pixel that held any of those ids relabeled to
    ``min(instance_ids)``; all other pixels are unchanged. The input
    array is not mutated.

    Cilium callers must select adjacent fragments only: hull filling
    between cilium fragments can produce a 2-D blob whose
    skeleton diameter is unrelated to the cilium length, so no
    wrap-merge entry point exists for cilia.
    """

    ids = _validated_instance_ids(mask, instance_ids=instance_ids)
    if policy != "disconnected":
        raise ValueError(
            f"unknown merge policy {policy!r}; only 'disconnected' is "
            "supported today"
        )
    original = _validated_2d(mask, op="merge_instances")

    merged = _merge_instances(np.ascontiguousarray(original, dtype=np.int64), ids)
    return merged.astype(original.dtype, copy=False)


def merge_instances_filled(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
) -> np.ndarray:
    """Merge instances and fill enclosed background inside the merged union.

    Background connected to the array exterior remains background. Pixels
    carrying other nonzero labels are preserved. This entry intentionally
    accepts selections that span a one-pixel split-line gap so an
    earlier line-split can be reversed; the strict 8-adjacency policy on
    ``merge_instances`` would refuse those selections, so this function
    relabels directly rather than routing through that entry point.
    """

    ids = _validated_instance_ids(mask, instance_ids=instance_ids)
    original = _validated_2d(mask, op="merge_instances_filled")

    merged = _merge_instances_filled(np.ascontiguousarray(original, dtype=np.int64), ids)
    return merged.astype(original.dtype, copy=False)


def wrap_merge_nucleus_instances(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
    radius_px: int,
) -> np.ndarray:
    """Merge nucleus instance ids by bounded radius closing.

    Computes a binary closing of the selected nucleus fragments using
    a Euclidean disk of ``radius_px`` pixels, then returns a copy of
    ``mask`` with selected pixels and newly closed background pixels
    assigned to ``min(instance_ids)``. Pixels outside that bounded
    candidate keep their original labels. Operates on 2-D label arrays
    only.

    The function refuses by raising ``ValueError`` when ``radius_px``
    is not positive, when the bounded candidate would cover any
    nonselected nonzero label, or when the selected plus closed pixels
    still do not form one 8-connected component.

    The function is deliberately distinct from ``merge_instances_filled``:
    that call unifies labels and fills enclosed background reachable by
    interior holes only, while this call adds only pixels produced by
    the explicit-radius closing.
    """

    ids = _validated_instance_ids(mask, instance_ids=instance_ids)
    radius = _validated_wrap_radius(radius_px)
    original = _validated_2d(mask, op="wrap_merge_nucleus_instances")

    merged = _wrap_merge(
        np.ascontiguousarray(original, dtype=np.int64), ids, radius
    )
    return merged.astype(original.dtype, copy=False)


def wrap_merge_multicomponent_nucleus(
    mask: np.ndarray,
    *,
    instance_id: int,
    radius_px: int,
) -> np.ndarray:
    """Wrap-merge disconnected components of one nucleus instance id.

    Save-time nucleus editing can split one real nucleus id into
    multiple 8-connected fragments. ``wrap_merge_nucleus_instances``
    merges distinct ids, so this helper temporarily assigns each
    component a fresh placeholder id, delegates the bounded-radius
    geometry to the bounded-radius merge, then restores the original
    ``instance_id`` as the only survivor. The input array is not mutated.
    """

    original = _validated_2d(mask, op="wrap_merge_multicomponent_nucleus")
    instance_id = _validated_instance_id(original, instance_id=instance_id)
    radius = _validated_wrap_radius(radius_px)
    footprint = original == instance_id
    if not np.any(footprint):
        raise ValueError(f"instance id {instance_id} not present in the mask")

    components, n_components = _label(
        np.ascontiguousarray(footprint, dtype=bool), 8
    )
    if int(n_components) <= 1:
        return original.copy()

    placeholder_data = original.astype(np.int64, copy=True)
    placeholder_ids: list[int] = []
    next_placeholder = int(placeholder_data.max()) + 1
    for component_index in range(1, int(n_components) + 1):
        component_mask = components == component_index
        placeholder_data[component_mask] = next_placeholder
        placeholder_ids.append(next_placeholder)
        next_placeholder += 1

    merged = wrap_merge_nucleus_instances(
        placeholder_data,
        instance_ids=placeholder_ids,
        radius_px=radius,
    )
    merged[merged == min(placeholder_ids)] = instance_id
    return merged.astype(original.dtype, copy=False)


def hull_merge_nucleus_instances(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
) -> np.ndarray:
    """Merge nucleus instance ids into the convex hull of their union.

    Returns a copy of ``mask`` with every pixel of the convex hull of
    the selected nucleus labels assigned to ``min(instance_ids)``.
    Selected pixels, the background between and around them enclosed by
    the hull, are all relabeled; pixels outside the hull keep their
    original labels. Operates on 2-D label arrays only.

    Unlike ``wrap_merge_nucleus_instances`` this takes no radius: the
    hull always produces one simply-connected body (genus 0) regardless
    of how far apart the fragments are, which is the shape a single
    nucleus should have and what the topology-preserving training prior
    expects. It is the right call when the annotator declares two
    separately-labeled blobs to be one nucleus. Radius closing remains
    the right call for the save-time reconnect of a nucleus that an edit
    accidentally split, where filling the true concavity of a curved
    nucleus would be wrong.

    The function refuses by raising ``InputRefusal`` (a ``ValueError``)
    when the hull would cover any pixel carrying a nonselected nonzero
    label, rather than silently overwriting a real nucleus and orphaning
    its links. The annotator must select that nucleus too or move it out
    of the way; the refusal names the nucleus in words for the annotator.
    """

    ids = _validated_instance_ids(mask, instance_ids=instance_ids)
    original = _validated_2d(mask, op="hull_merge_nucleus_instances")

    labels = np.ascontiguousarray(original, dtype=np.int64)
    try:
        merged = _hull_merge(labels, ids)
    except ValueError as err:
        engulfed = _unselected_inside_hull(labels, ids, _hull_merge)
        if not engulfed:
            raise
        raise InputRefusal(_engulfed_nuclei_sentence(engulfed)) from err
    return merged.astype(original.dtype, copy=False)


def _unselected_inside_hull(labels: np.ndarray, ids: list[int], hull_merge) -> list[int]:
    """The unselected nucleus labels the hull of the selected ones would cover.

    The hull is the merge's own: the selection is merged again on a copy
    holding only the selected labels, which nothing can obstruct, and the
    labels of the original under the merged region are read off. Empty when
    that merge fails too, so the merge's first error is the one raised.
    """

    selected_only = np.where(np.isin(labels, ids), labels, 0)
    try:
        hull = hull_merge(np.ascontiguousarray(selected_only), ids) == min(ids)
    except ValueError:
        return []
    covered = {int(value) for value in np.unique(labels[hull])}
    return sorted(covered - set(ids) - {0})


def _engulfed_nuclei_sentence(engulfed: list[int]) -> str:
    """What the annotator is told when merging would cover other nuclei."""

    if len(engulfed) == 1:
        return (
            f"Nucleus {engulfed[0]} lies inside the merged outline; select it too, "
            "or move it out of the way first."
        )
    names = [str(value) for value in engulfed]
    listed = f"{', '.join(names[:-1])} and {names[-1]}"
    return (
        f"Nuclei {listed} lie inside the merged outline; select them too, or move "
        "them out of the way first."
    )


def check_merge_distance(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
    target_kind: str,
    pixel_size_um: float | None,
) -> MergeDistanceCheck:
    """Return whether selected instances are close enough for a safe merge."""

    ids = _validated_instance_ids(mask, instance_ids=instance_ids)
    target_kind = _validate_target_kind(target_kind)
    if pixel_size_um is not None:
        require_positive_float(pixel_size_um, "pixel_size_um")
    original = _validated_2d(mask, op="check_merge_distance")

    report = _check_merge_distance(np.ascontiguousarray(original, dtype=np.int64), ids)
    allowed = bool(report["allowed"])
    min_distance_px = float(report["min_distance_px"])
    max_distance_px = float(report["max_distance_px"])

    threshold_basis = (
        "touching fragments or a one-pixel background split line "
        f"(center distance <= {max_distance_px:.2f} px)"
    )
    if target_kind == "cilium" and pixel_size_um is not None:
        threshold_basis = (
            f"{threshold_basis}; pixel size {float(pixel_size_um):g} µm/px "
            "is known, but no calibrated cilium-gap threshold is defined, "
            "so wider separated signal-dropout fragments remain blocked"
        )
    if allowed:
        message = (
            f"Merge allowed: selected {target_kind} ids form one touching "
            f"fragment set; nearest separation is {min_distance_px:.2f} px; "
            f"allowed <= "
            f"{max_distance_px:.2f} px ({threshold_basis})."
        )
    else:
        component_gap = float(report["blocked_component_gap_px"])
        message = (
            f"Merge blocked: selected {target_kind} ids are not connected "
            f"as one touching fragment set; closest disconnected separation "
            f"is {component_gap:.2f} px; allowed <= "
            f"{max_distance_px:.2f} px ({threshold_basis})."
        )
    return MergeDistanceCheck(
        allowed=allowed,
        min_distance_px=min_distance_px,
        max_distance_px=max_distance_px,
        message=message,
    )


def _validated_wrap_radius(radius_px: int) -> int:
    if isinstance(radius_px, bool) or not isinstance(radius_px, int):
        raise ValueError("radius_px must be a positive integer pixel radius")
    if radius_px <= 0:
        raise ValueError("radius_px must be a positive integer pixel radius")
    return radius_px


def _validated_2d(mask: np.ndarray, *, op: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(
            f"{op} operates on 2-D label arrays only; got ndim={arr.ndim}"
        )
    return arr


def _validated_instance_ids(
    mask: np.ndarray,
    *,
    instance_ids: Iterable[int],
) -> list[int]:
    ids = [int(v) for v in instance_ids]
    if len(ids) < 2:
        raise ValueError(
            "merge_instances needs at least two instance ids to merge"
        )
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"merge_instances needs distinct instance ids, got {ids!r}"
        )
    if any(i == 0 for i in ids):
        raise ValueError(
            "merge_instances cannot operate on the background label 0"
        )
    present = set(int(v) for v in np.unique(mask))
    missing = [i for i in ids if i not in present]
    if missing:
        raise ValueError(
            f"instance ids {missing!r} not present in the mask; "
            f"present ids: {sorted(present - {0})}"
        )
    return ids


def _validated_instance_id(mask: np.ndarray, *, instance_id: int) -> int:
    if isinstance(instance_id, bool):
        raise ValueError("instance_id must be a nonzero integer label")
    label_id = int(instance_id)
    if label_id == 0:
        raise ValueError("instance_id cannot be the background label 0")
    if label_id not in set(int(v) for v in np.unique(mask)):
        raise ValueError(f"instance id {label_id} not present in the mask")
    return label_id


def _validate_target_kind(target_kind: str) -> str:
    kind = str(target_kind).lower()
    if kind not in {"cilium", "nucleus"}:
        raise ValueError(f"unknown merge target kind {target_kind!r}")
    return kind
