"""Qt-free parent-linking controller helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ciliascope.contracts.sample_package import (
    MACHINE_PARENT_ASSIGNMENT_SOURCES,
    ParentLink,
    is_human_reviewed_parent_link,
    is_suggested_parent_absence,
)


@dataclass(frozen=True)
class ParentLinkSuggestionAcceptance:
    """Result of accepting parent-link suggestions."""

    parent_links: dict[int, ParentLink]
    accepted: int
    skipped: int


def _is_acceptable_positive_suggestion(
    link: ParentLink, current_nucleus_ids: set[int]
) -> bool:
    """Return ``True`` if ``link`` is an unreviewed machine link (in
    ``MACHINE_PARENT_ASSIGNMENT_SOURCES``) to a nucleus in ``current_nucleus_ids``,
    excluding ``auto_confirmed`` ``proximity_predicted`` records.
    """

    if is_human_reviewed_parent_link(link):
        return False
    if link.parent_nucleus_id is None:
        return False
    if int(link.parent_nucleus_id) not in current_nucleus_ids:
        return False
    if link.assignment_source not in MACHINE_PARENT_ASSIGNMENT_SOURCES:
        return False
    return not (
        link.assignment_source == "proximity_predicted"
        and link.predicted_confidence == "auto_confirmed"
    )


def acceptable_parent_link_suggestion_ids(
    *,
    parent_links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
    nucleus_ids: Iterable[int],
) -> list[int]:
    """Return sorted live ``cilium_ids`` with a suggested parent absence or an
    acceptable flagged positive suggestion (excluding demoted records).
    """

    current_cilium_ids = {int(cilium_id) for cilium_id in cilium_ids}
    current_nucleus_ids = {int(nucleus_id) for nucleus_id in nucleus_ids}
    return sorted(
        int(cilium_id)
        for cilium_id, link in parent_links.items()
        if int(cilium_id) in current_cilium_ids
        and (
            is_suggested_parent_absence(link)
            or _is_acceptable_positive_suggestion(link, current_nucleus_ids)
        )
    )


def accept_parent_link_suggestions(
    *,
    parent_links: Mapping[int, ParentLink],
    candidate_cilium_ids: Iterable[int],
    cilium_ids: Iterable[int],
    nucleus_ids: Iterable[int],
    scope: str,
    base_coordinate_for_cilium: Callable[[int], Mapping[str, float | None]]
    | None = None,
) -> ParentLinkSuggestionAcceptance:
    """Accept eligible parent links as annotator assignments, preserving base
    coordinates. Mark accepted absences as orphans using the supplied base-coordinate
    lookup. Skip missing and demoted candidates.
    """

    updated_parent_links = {
        int(cilium_id): link for cilium_id, link in parent_links.items()
    }
    current_cilium_ids = {int(cilium_id) for cilium_id in cilium_ids}
    current_nucleus_ids = {int(nucleus_id) for nucleus_id in nucleus_ids}
    base_coordinate_for_cilium = base_coordinate_for_cilium or (lambda _id: {})
    accepted = 0
    skipped = 0

    for cilium_id in sorted({int(cilium_id) for cilium_id in candidate_cilium_ids}):
        if cilium_id not in current_cilium_ids:
            skipped += 1
            continue
        link = updated_parent_links.get(cilium_id)
        if link is None:
            skipped += 1
            continue
        if is_suggested_parent_absence(link):
            updated_parent_links[cilium_id] = ParentLink(
                cilium_id=cilium_id,
                parent_nucleus_id=None,
                scope=scope,
                base_inference_hash=None,
                assignment_source="orphan",
                **base_coordinate_for_cilium(cilium_id),
            )
            accepted += 1
            continue
        if not _is_acceptable_positive_suggestion(link, current_nucleus_ids):
            skipped += 1
            continue
        updated_parent_links[cilium_id] = ParentLink(
            cilium_id=cilium_id,
            parent_nucleus_id=int(link.parent_nucleus_id),
            scope=scope,
            base_inference_hash=link.base_inference_hash,
            assignment_source="annotator",
            base_row_px=link.base_row_px,
            base_col_px=link.base_col_px,
        )
        accepted += 1

    return ParentLinkSuggestionAcceptance(
        parent_links=updated_parent_links,
        accepted=accepted,
        skipped=skipped,
    )
