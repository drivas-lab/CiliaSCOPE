"""Stable identifiers for the rules that assign a cilium its parent nucleus.

A parent-assignment recipe id names *which* automatic rule produced a
``ParentLink``. Two records that both say ``proximity_predicted`` or both
say ``model_cascade`` are not interchangeable if different rules made
them, so the id is stored on the record and is part of what makes the
assignment reproducible.

The vocabulary lives in the contract layer rather than in the napari
plugin because a headless caller (a CLI verb, a notebook, a batch run)
has to name the recipe it used when it writes a package, and importing
the plugin to do that would put a Qt dependency in front of a value.

Each id is versioned in its own name. A change to the rule a recipe
describes is a new id, not a redefinition of an existing one: packages on
disk carry the old id and must keep meaning what they meant.
"""

from __future__ import annotations

PARENT_MASK_PROXIMITY_RECIPE_ID = "parent-mask-proximity-v1"
"""Nearest nucleus by mask support, with a distance cap.

Each cilium instance takes the nucleus whose labelled support is nearest
to any pixel of the cilium's own support; a cilium with no nucleus inside
the cap gets no parent. Distance is measured to nearest mask support
rather than to the cilium centroid, so a long cilium that visibly reaches
a nucleus is not rejected for having a distant centroid. Implemented by
``ciliascope.linking.parent_assignment``; the confidence verdict on records
this rule produces comes from the best-versus-second-best margin. Records of
a multiciliated object type carry this id, as does any record of solitary
material that was produced without the one-cilium-per-nucleus step.
"""

PARENT_MASK_PROXIMITY_SOLITARY_RECIPE_ID = "parent-mask-proximity-solitary-v1"
"""The proximity rule above, then the one-cilium-per-nucleus constraint.

A separate id because a record produced by nearest-support proximity alone
and a record produced by proximity followed by cardinality arbitration were
made by different rules. Records of a solitary-cilium object type carry
this id.

The proximity rule above runs first, with its confidence verdict. Then: a
primary cilium is solitary, so where more than one cilium
was assigned the same nucleus, the claimant whose support lies nearest
that nucleus keeps it and the rest have their parent withdrawn, becoming
``proximity_predicted_demoted`` records. Implemented by
``ciliascope.linking.parent_assignment.proximity_parent_link_records``,
which a folder run and the napari link tool both write their records
through.
"""

CONDITIONED_CILIUM_CASCADE_RECIPE_ID = "conditioned-cilium-orphan-gated-boundary-v1"
"""Orphan-head-gated nearest nucleus by boundary, from the cascade.

Not proximity. The nucleus-then-cilium cascade decides parentage in two
steps, both from trained heads rather than from geometry alone:

1. The orphan-confidence head votes over the cilium's pixels. When the
   mean probability exceeds the operating threshold, the cilium has no
   in-frame parent and the assignment stops there. This is the only way
   the rule produces a no-parent answer, and it is a positive claim, not
   a failed search.
2. Otherwise the assignment-offset head votes a point (the mean of pixel
   plus predicted offset over the cilium), and that point snaps to the
   nearest predicted nucleus by boundary: the containing nucleus, or
   failing containment the nearest one. A voted point that lands outside
   every nucleus is centroid drift, not an orphan.

A cilium in a field where the nucleus model found no nucleus at all is
left unparented; that is a missing nucleus rather than an orphan claim,
and it is the one case where this rule yields no answer.

Implemented by ``ciliascope.inference.legacy_runners.conditioned_cilium_runner``.
"""

CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID = (
    "conditioned-cilium-orphan-gated-boundary-solitary-v1"
)
"""The cascade rule above, then the one-cilium-per-nucleus constraint.

A separate id because it is a different rule, not a fixed version of the
previous one: a record carrying ``CONDITIONED_CILIUM_CASCADE_RECIPE_ID``
was produced without this step, as a multiciliated object type's records
are. Records of a solitary-cilium object type carry this id.

Steps 1 and 2 are exactly the cascade rule above. Then:

3. A primary cilium is solitary, so a nucleus parents at most one. Where
   more than one cilium was assigned the same nucleus, the claimant whose
   voted point lies nearest that nucleus's **centroid** keeps it and the
   rest have their parent withdrawn, becoming
   ``model_cascade_demoted`` records.

Ranking is by voted-point-to-centroid distance because that is the
quantity the assignment-offset head was trained to minimise: its
regression target is the vector from each cilium pixel to the parent
nucleus centroid. Ranking by base-to-nucleus distance instead would decide
many contests arbitrarily, because two claimants on one nucleus routinely
tie at exactly 0.0 µm by that measure and the tie-break would fall through
to whichever cilium carries the lower label.

Step 3 changes no cilium's geometry and creates no orphan claim; it only
withdraws parents. Implemented by
``ciliascope.inference.conditioned_cascade_result`` over
``ciliascope.linking.parent_assignment.nucleus_cardinality_losers``.
"""

PARENT_ASSIGNMENT_RECIPE_IDS: frozenset[str] = frozenset(
    {
        PARENT_MASK_PROXIMITY_RECIPE_ID,
        PARENT_MASK_PROXIMITY_SOLITARY_RECIPE_ID,
        CONDITIONED_CILIUM_CASCADE_RECIPE_ID,
        CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID,
    }
)
"""Every recipe id this engine knows how to have produced."""


def proximity_recipe_id(*, allow_multiple_cilia_per_nucleus: bool) -> str:
    """Name the proximity rule applied under the object type's cardinality.

    A solitary-cilium object type runs the one-cilium-per-nucleus
    arbitration after proximity, so its records carry
    ``PARENT_MASK_PROXIMITY_SOLITARY_RECIPE_ID``; a multiciliated object type
    skips that step and its records carry ``PARENT_MASK_PROXIMITY_RECIPE_ID``.
    """

    if allow_multiple_cilia_per_nucleus:
        return PARENT_MASK_PROXIMITY_RECIPE_ID
    return PARENT_MASK_PROXIMITY_SOLITARY_RECIPE_ID


__all__ = [
    "CONDITIONED_CILIUM_CASCADE_RECIPE_ID",
    "CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID",
    "PARENT_ASSIGNMENT_RECIPE_IDS",
    "PARENT_MASK_PROXIMITY_RECIPE_ID",
    "PARENT_MASK_PROXIMITY_SOLITARY_RECIPE_ID",
    "proximity_recipe_id",
]
