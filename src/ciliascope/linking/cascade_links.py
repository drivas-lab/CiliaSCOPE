"""The conditioned cascade's parentage, carried onto the masks that are stored.

The cascade links each cilium to one of the nuclei it was conditioned on.
Those are the model's nuclei before Find objects' nucleus size filter, and
the masks a field keeps can differ from the model's labels: the filter drops
nuclei under the smallest diameter and numbers the rest again, and a run on
an image that already holds work may leave out or renumber some predicted
objects. A folder run and a run on one image both carry the cascade's links
onto the stored masks here, so one field gets the same links either way.

A link survives when its cilium and its nucleus were each stored as one
object (:func:`labels_stored_whole`), under their stored labels. A link to a nucleus that was not stored is not kept: the
proximity rule makes that cilium's link again on the stored nuclei. The
one-cilium-per-nucleus rule is applied again to the cascade's surviving votes,
so a cilium the cascade withdrew only because a dropped speck was contested is
not left withdrawn. Every record the proximity rule writes, and every parent
the cascade withdrew, is then derived again exactly as any run of the
proximity rule derives it, with the cascade's links holding their nuclei.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ciliascope.contracts.parent_assignment_recipes import (
    CONDITIONED_CILIUM_CASCADE_RECIPE_ID,
    CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID,
)
from ciliascope.contracts.sample_package import ParentLink
from ciliascope.linking.parent_assignment import (
    assign_parents_by_proximity_with_diagnostics,
    nucleus_cardinality_losers,
    parent_links_after_proximity_rule,
)


@dataclass(frozen=True)
class CascadeParentage:
    """What a cascade run says of parentage, with the labels it says it of.

    ``parent_assignments`` maps each cilium of ``model_cilium_labels`` to a
    nucleus of ``model_nucleus_labels`` (``None`` for the cascade's claim
    that it has no parent in frame); ``centroid_distances_px`` is the
    distance the cascade ranks claimants of one nucleus by.
    """

    parent_assignments: Mapping[int, int | None]
    model_cilium_labels: np.ndarray
    model_nucleus_labels: np.ndarray
    centroid_distances_px: Mapping[int, float | None] = field(default_factory=dict)


def labels_stored_whole(before: np.ndarray, after: np.ndarray) -> dict[int, int]:
    """Map each positive label in ``before`` to the unique positive label in ``after``
    lying wholly within it, omitting dropped, merged, or split labels.

    Raises ``ValueError`` if shapes differ.
    """

    before = np.asarray(before, dtype=np.int64)
    after = np.asarray(after, dtype=np.int64)
    if before.shape != after.shape:
        raise ValueError(
            f"label images differ in shape: {before.shape} and {after.shape}"
        )
    stored = after > 0
    pairs, pair_counts = np.unique(
        np.stack([after[stored], before[stored]]), axis=1, return_counts=True
    )
    after_counts = np.bincount(after.ravel())
    within: dict[int, list[int]] = {}
    for (new, old), count in zip(pairs.T, pair_counts, strict=True):
        if old > 0 and count == after_counts[new]:
            within.setdefault(int(old), []).append(int(new))
    return {old: news[0] for old, news in within.items() if len(news) == 1}


def cascade_parent_links_for_masks(
    parent_assignments: Mapping[int, int | None],
    centroid_distances_px: Mapping[int, float | None],
    *,
    model_cilium_labels: np.ndarray,
    model_nucleus_labels: np.ndarray,
    cilium_labels: np.ndarray,
    nucleus_labels: np.ndarray,
    max_distance_px: float | None,
    allow_multiple_cilia_per_nucleus: bool,
    kept_links: Mapping[int, ParentLink] | None = None,
) -> dict[int, ParentLink]:
    """Carry cascade ``parent_assignments`` and ``centroid_distances_px`` from model
    masks onto stored ``cilium_labels`` and ``nucleus_labels``.

    Preserves ``kept_links`` and their held nuclei, applies cardinality demotion
    (``model_cascade_demoted`` vs ``model_cascade``), and fills unstored-parent or
    unvoted cilia via the proximity rule.
    """

    kept = {int(cilium_id): link for cilium_id, link in (kept_links or {}).items()}
    cilium_map = labels_stored_whole(model_cilium_labels, cilium_labels)
    nucleus_map = labels_stored_whole(model_nucleus_labels, nucleus_labels)
    held = {
        int(link.parent_nucleus_id) for link in kept.values() if link.parent_nucleus_id is not None
    }

    votes: dict[int, int | None] = {}
    distances: dict[int, float | None] = {}
    for model_cilium, model_parent in parent_assignments.items():
        cilium = cilium_map.get(int(model_cilium))
        if cilium is None or cilium in kept:
            continue
        if model_parent is None:
            votes[cilium] = None
            continue
        parent = nucleus_map.get(int(model_parent))
        if parent is None:
            # The nucleus voted for was not stored: the proximity rule
            # links this cilium again below.
            continue
        votes[cilium] = parent
        distances[cilium] = centroid_distances_px.get(int(model_cilium))

    withdrawn = nucleus_cardinality_losers(
        votes, distances, allow_multiple=allow_multiple_cilia_per_nucleus
    )
    if not allow_multiple_cilia_per_nucleus:
        withdrawn |= {cilium for cilium, parent in votes.items() if parent in held}
    recipe_id = (
        CONDITIONED_CILIUM_CASCADE_RECIPE_ID
        if allow_multiple_cilia_per_nucleus
        else CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID
    )
    records: dict[int, ParentLink] = dict(kept)
    for cilium, parent in sorted(votes.items()):
        records[cilium] = ParentLink(
            cilium_id=cilium,
            parent_nucleus_id=None if cilium in withdrawn else parent,
            scope="persistent",
            base_inference_hash=None,
            assignment_source=(
                "model_cascade_demoted" if cilium in withdrawn else "model_cascade"
            ),
            parent_assignment_recipe_id=recipe_id,
        )

    return parent_links_after_proximity_rule(
        records,
        assign_parents_by_proximity_with_diagnostics(
            cilium_labels, nucleus_labels, max_distance_px=max_distance_px
        ),
        max_distance_px=max_distance_px,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
    )


__all__ = ["CascadeParentage", "cascade_parent_links_for_masks", "labels_stored_whole"]
