"""Count linked cilia excluded from ``percent_ciliated`` by profile policy and format a
notice.

Linked cilia whose ``parent_assignment_source`` is not in
``ciliation_eligibility.accepted_parent_assignment_sources`` remain in
``per_cilium.csv`` and count toward ``unresolved_parent_cilium_fraction``, not the
ciliation numerator.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from ciliascope.contracts.measurement_profile import MeasurementProfile

# Each parent-link source in the words a person at the microscope would use.
# The notice puts the source's identifier in parentheses after these words, so
# a reader of the profile YAML or of per_cilium.csv can match the two.
_LINK_KIND_IN_WORDS: dict[str, str] = {
    "annotator": "links set by hand",
    "orphan": "cilia marked by hand as having no parent nucleus in the field",
    "proximity_assigned": "links assigned in bulk to the nearest nucleus",
    "proximity_predicted": "links suggested automatically from the nearest nucleus",
    "proximity_predicted_demoted": (
        "nearest-nucleus suggestions withdrawn because the nucleus already had a cilium"
    ),
    "model": "links carried over from a model prediction without editing",
    "model_cascade": "links assigned by the cilium model",
    "model_cascade_demoted": (
        "cilium-model assignments withdrawn because the nucleus already had a cilium"
    ),
}


def _link_kind(source: str, *, cilium_count: int | None = None) -> str:
    """One link source in words with its identifier, and its cilium count when given."""

    words = _LINK_KIND_IN_WORDS.get(source, "links recorded with this source")
    if cilium_count is None:
        return f"{words} ({source})"
    cilia = "cilium" if cilium_count == 1 else "cilia"
    return f"{words} ({source}, {cilium_count} {cilia})"


def count_linked_cilia_outside_policy(
    per_cilium_csvs: Iterable[Path],
    accepted_sources: Iterable[str],
) -> tuple[Counter[str], int]:
    """Count linked cilia by the unaccepted source that links them.

    Returns the per-source counts of linked cilia whose ``parent_assignment_source``
    is not in ``accepted_sources``, and the number of linked cilia overall. A
    cilium is linked when its row names a parent nucleus; orphans and cilia
    with no parent link name none and are not counted either way.
    """

    accepted = set(accepted_sources)
    excluded: Counter[str] = Counter()
    linked_total = 0
    for path in per_cilium_csvs:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                parent = (row.get("parent_nucleus_id") or "").strip()
                source = (row.get("parent_assignment_source") or "").strip()
                if not parent or not source:
                    continue
                linked_total += 1
                if source not in accepted:
                    excluded[source] += 1
    return excluded, linked_total


def ciliation_exclusion_notice(
    per_cilium_csvs: Iterable[Path],
    profile: MeasurementProfile,
) -> str | None:
    """Format a plain notice naming linked cilia excluded by ``profile``, or ``None`` if
    none.

    Reports the excluded count, link source(s), and remedy (hand confirmation only
    when ``profile`` accepts ``annotator``, or selecting a profile accepting the
    source).
    """

    accepted = profile.ciliation_eligibility.accepted_parent_assignment_sources
    excluded, linked_total = count_linked_cilia_outside_policy(per_cilium_csvs, accepted)
    if not excluded:
        return None
    left_out = sum(excluded.values())
    if len(excluded) == 1:
        (source,) = excluded
        kinds = _link_kind(source)
        this_kind = "this kind"
    else:
        kinds = "; ".join(
            _link_kind(source, cilium_count=count)
            for source, count in sorted(excluded.items())
        )
        this_kind = "these kinds"
    # "1 of 5 linked cilia was left out": the noun follows the total, the
    # verb the number left out.
    cilia = "cilium" if linked_total == 1 else "cilia"
    were = "was" if left_out == 1 else "were"
    them = "it" if left_out == 1 else "them"
    other_profile = f"measure with a profile that accepts {this_kind} of link"
    remedy = (
        f"To include {them}, either confirm the links in Parent links on the Masks tab and "
        f"measure again, or {other_profile}."
        if "annotator" in accepted
        else f"To include {them}, {other_profile}."
    )
    return (
        f"{left_out} of {linked_total} linked {cilia} {were} left out of "
        f"percent ciliated (percent_ciliated) because measurement profile "
        f"'{profile.profile_id}' does not count {this_kind} of link: {kinds}. "
        "This is why percent_ciliated can be 0 while cilia are linked. "
        "The cilia are still measured. "
        f"{remedy} "
        f"This profile accepts: {'; '.join(_link_kind(source) for source in accepted)}."
    )


__all__ = ["ciliation_exclusion_notice", "count_linked_cilia_outside_policy"]
