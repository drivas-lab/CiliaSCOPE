"""Apply the same parent-source and length rules to field and per-nucleus ciliation.
Unmeasured lengths fail an active minimum. Nuclei excluded by size or edge remain
marked in the table and fall outside the denominator.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ciliascope.contracts.measurement_profile import (
    CiliationEligibilityPolicy,
    cilium_row_is_counted,
)
from ciliascope.contracts.sample_package import (
    CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES,
    PREDICTED_CONFIDENCE_VALUES,
)

ParentageOutcome = Literal["linked", "orphan", "withdrawn", "unresolved"]

NUCLEUS_CILIATION_STATES: tuple[str, ...] = (
    "ciliated",
    "unciliated",
    "unknown_parent_links_incomplete",
)


def source_counts_toward_ciliation(
    source: object,
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> bool:
    """Whether the profile counts a parent link carrying this assignment source."""

    return (
        isinstance(source, str)
        and source in ciliation_eligibility.accepted_parent_assignment_sources
    )


@dataclass(frozen=True)
class CiliumParentage:
    """One cilium's parentage classification under the profile policy.

    ``outcome`` is ``linked`` (with integer ``parent_nucleus_id``), ``orphan``,
    ``withdrawn`` (cardinality-demoted, no nucleus), or ``unresolved``. ``flagged``
    is True for an accepted low-confidence ``proximity_predicted`` link.
    """

    outcome: ParentageOutcome
    parent_nucleus_id: int | None = None
    flagged: bool = False


def cilium_parentage(
    record: Mapping[str, object],
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> CiliumParentage:
    """Classify one per-cilium row as ``linked``, ``orphan``, ``withdrawn``, or
    ``unresolved``. Unaccepted sources and ``proximity_predicted`` rows lacking an
    explicit ``PREDICTED_CONFIDENCE_VALUES`` entry are ``unresolved``.
    Cardinality-demoted sources resolve as ``withdrawn``. ``orphan`` or
    model-claimed-absence sources require ``is_orphan is True``. Other accepted
    sources require ``is_orphan is False`` and a valid positive integer
    ``parent_nucleus_id``.
    """

    source = record.get("parent_assignment_source")
    is_orphan = record.get("is_orphan")
    confidence = record.get("parent_link_predicted_confidence")
    if not source_counts_toward_ciliation(source, ciliation_eligibility):
        return CiliumParentage("unresolved")
    if source == "proximity_predicted" and confidence not in PREDICTED_CONFIDENCE_VALUES:
        return CiliumParentage("unresolved")
    # A flagged detection is still a real object, so an accepted prediction
    # counts at either explicit confidence; the flag only feeds the field's
    # flagged_cilium_fraction.
    flagged = source == "proximity_predicted" and confidence == "flagged"
    if source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
        # A withdrawn parent resolves the cilium's parentage without naming a
        # nucleus. It is kept apart from an orphan: merging them would report
        # the resolver's own arbitration as a biological claim that the
        # cilium has no parent in frame.
        return CiliumParentage("withdrawn", flagged=flagged)
    if source == "orphan" or (
        is_orphan is True and source in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
    ):
        # An accepted no-parent claim resolves the parentage whether a person
        # or a model made it; the source column says which.
        if is_orphan is not True:
            return CiliumParentage("unresolved", flagged=flagged)
        return CiliumParentage("orphan", flagged=flagged)
    if is_orphan is not False:
        return CiliumParentage("unresolved", flagged=flagged)
    parent_id = record.get("parent_nucleus_id")
    if not is_valid_parent_id(parent_id):
        return CiliumParentage("unresolved", flagged=flagged)
    return CiliumParentage("linked", parent_nucleus_id=int(parent_id), flagged=flagged)


@dataclass(frozen=True)
class NucleusCiliation:
    """Per-nucleus ciliation reduction for one field.

    ``linked_cilium_counts`` maps parent nucleus ID to counted linked cilia.
    ``parent_links_complete`` is True iff every counted cilium resolved as
    ``linked``, ``orphan``, or ``withdrawn``, distinguishing ``unciliated`` from
    ``unknown_parent_links_incomplete``.
    """

    linked_cilium_counts: Mapping[int, int]
    parent_links_complete: bool

    def linked_cilium_count(self, nucleus_id: int) -> int:
        """Number of counted cilia linked to ``nucleus_id`` (0 when none)."""
        return int(self.linked_cilium_counts.get(int(nucleus_id), 0))

    def ciliated_nucleus_ids(self) -> frozenset[int]:
        """Ids of the nuclei with at least one linked counted cilium."""
        return frozenset(
            nucleus_id
            for nucleus_id, count in self.linked_cilium_counts.items()
            if count > 0
        )

    def state(self, nucleus_id: int) -> str:
        """``ciliated``, ``unciliated``, or ``unknown_parent_links_incomplete``."""

        if self.linked_cilium_count(nucleus_id) > 0:
            return "ciliated"
        if self.parent_links_complete:
            return "unciliated"
        return "unknown_parent_links_incomplete"


def nucleus_ciliation(
    records: Iterable[Mapping[str, object]],
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> NucleusCiliation:
    """Reduce per-cilium rows to per-nucleus linked counts and completeness.

    Includes counted cilia touching excluded edges, because edge clipping affects
    length rather than presence. Skips cilia failing ``cilium_row_is_counted`` (below
    ``minimum_cilium_length_um`` or unmeasured under a minimum).
    """

    counts: dict[int, int] = {}
    complete = True
    for record in records:
        if not cilium_row_is_counted(record):
            continue
        parentage = cilium_parentage(record, ciliation_eligibility)
        if parentage.outcome == "unresolved":
            complete = False
        elif parentage.outcome == "linked":
            assert parentage.parent_nucleus_id is not None
            counts[parentage.parent_nucleus_id] = (
                counts.get(parentage.parent_nucleus_id, 0) + 1
            )
    return NucleusCiliation(linked_cilium_counts=counts, parent_links_complete=complete)


def is_valid_parent_id(value: object) -> bool:
    """Whether ``value`` is an integer nucleus label of at least 1 (booleans excluded)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, np.integer))
        and int(value) >= 1
    )


__all__ = [
    "CiliumParentage",
    "NUCLEUS_CILIATION_STATES",
    "NucleusCiliation",
    "cilium_parentage",
    "is_valid_parent_id",
    "nucleus_ciliation",
    "source_counts_toward_ciliation",
]
