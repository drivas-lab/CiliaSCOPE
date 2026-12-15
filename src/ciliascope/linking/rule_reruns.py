"""A run of the proximity rule that leaves some cilia exactly as they are.

Splitting a label in pieces applies to the records of the cilia it touched
the same rule a stored copy read back applies: a link made on a piece that
was split off is cleared for a person to look at again, a link to a nucleus
whose two pieces are equally near is cleared, and a new piece starts with
no link.
A link the split cleared or moved can be the one that made another
cilium's parent a withdrawn one, so the rule is run again over the other
records. The split cilia take no part in that run as voters: each keeps
the record the split left it, or none.

Every route that splits (the Split fragments action outside an edit, the
same action inside one, a stored copy read back) calls
:func:`parent_links_after_rule_keeping`, so each leaves the same records.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ciliascope.contracts.sample_package import (
    REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES,
    ParentLink,
)
from ciliascope.linking.parent_assignment import (
    ProximityAssignmentDiagnostic,
    parent_links_after_proximity_rule,
)


def parent_links_after_rule_keeping(
    links: Mapping[int, ParentLink],
    diagnostics: Mapping[int, ProximityAssignmentDiagnostic],
    *,
    kept_as_they_are: Iterable[int],
    max_distance_px: float | None,
    allow_multiple_cilia_per_nucleus: bool = False,
) -> dict[int, ParentLink]:
    """Rerun ``parent_links_after_proximity_rule`` on all cilia except
    ``kept_as_they_are``.

    Kept cilia end with their exact original record (or none) while their existing
    parent nuclei remain held during the rerun.
    """

    kept = {int(cilium_id) for cilium_id in kept_as_they_are}
    stored = {int(cilium_id): link for cilium_id, link in links.items()}
    during = dict(stored)
    for cilium_id in kept:
        record = stored.get(cilium_id)
        if record is not None and record.assignment_source not in (
            REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
        ):
            continue
        # A record the rule would replace, or no record, stands in for the
        # run as a person's record naming the same nucleus or none: kept,
        # and holding what it names.
        during[cilium_id] = ParentLink(
            cilium_id=cilium_id,
            parent_nucleus_id=None if record is None else record.parent_nucleus_id,
            scope="persistent",
            base_inference_hash=None,
            assignment_source=(
                "orphan" if record is None or record.parent_nucleus_id is None else "annotator"
            ),
        )
    after = parent_links_after_proximity_rule(
        during,
        {
            int(cilium_id): diagnostic
            for cilium_id, diagnostic in diagnostics.items()
            if int(cilium_id) not in kept
        },
        max_distance_px=max_distance_px,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
    )
    for cilium_id in kept:
        if cilium_id in stored:
            after[cilium_id] = stored[cilium_id]
        else:
            after.pop(cilium_id, None)
    return after


__all__ = ("parent_links_after_rule_keeping",)
