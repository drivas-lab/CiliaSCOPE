"""Qt-free basal-body suggestion acceptance controller."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from ciliascope.contracts.sample_package import (
    REVIEWED_ASSIGNMENT_SOURCES,
    BasalBodyAnnotation,
    ParentLink,
)


@dataclass(frozen=True)
class BasalSuggestionAcceptance:
    """Result of converting predicted basal-body records to human records."""

    basal_body_annotations: dict[int, BasalBodyAnnotation]
    parent_links: dict[int, ParentLink]
    accepted: int
    skipped: int


def accept_basal_body_suggestions(
    *,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    parent_links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
) -> BasalSuggestionAcceptance:
    """Convert predicted basal-body records for the requested cilia."""

    updated_annotations = {
        int(cilium_id): record for cilium_id, record in basal_body_annotations.items()
    }
    updated_parent_links = {
        int(cilium_id): link for cilium_id, link in parent_links.items()
    }
    accepted = 0
    skipped = 0
    for cilium_id in [int(value) for value in cilium_ids]:
        record = updated_annotations.get(cilium_id)
        if record is None or record.status != "predicted":
            skipped += 1
            continue
        if record.row_px is None or record.col_px is None:
            skipped += 1
            continue
        updated_annotations[cilium_id] = BasalBodyAnnotation(
            cilium_id=cilium_id,
            status="annotated",
            row_px=record.row_px,
            col_px=record.col_px,
            scope="persistent",
        )
        link = updated_parent_links.get(cilium_id)
        if link is not None:
            updated_parent_links[cilium_id] = reviewed_parent_link_with_base(
                link,
                row=float(record.row_px),
                col=float(record.col_px),
            )
        accepted += 1
    return BasalSuggestionAcceptance(
        basal_body_annotations=updated_annotations,
        parent_links=updated_parent_links,
        accepted=accepted,
        skipped=skipped,
    )


def reviewed_parent_link_with_base(
    link: ParentLink,
    *,
    row: float,
    col: float,
) -> ParentLink:
    """Return ``link`` with reviewed base coordinates when its source allows it."""

    if link.assignment_source not in REVIEWED_ASSIGNMENT_SOURCES:
        return link
    return replace(
        link,
        base_row_px=float(row),
        base_col_px=float(col),
        base_inference_hash=None,
    )
