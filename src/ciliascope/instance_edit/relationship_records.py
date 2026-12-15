"""Which relationship records a merge, split or delete clears or keeps.

Cilium instances carry two kinds of relationship record keyed by cilium id:
a parent link (the nucleus the cilium belongs to, or an explicit orphan
mark) and a basal-body annotation. Nucleus instances carry none of their
own; they are referenced by the parent links of the cilia assigned to them.

An edit to a nucleus therefore touches the parent links that point at it,
and an edit to a cilium touches the records keyed by that cilium and by any
new ids a split creates. Merging cilia keeps one parent link and one
basal-body annotation for the surviving id, and refuses when the merged
cilia disagree, because silently picking one annotator decision over
another would lose reviewed work.

The functions read plain mappings from cilium id to record, so they run
without the annotation state or the plugin. Applying the result is the
caller's job.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CiliumMergeRecordUnion:
    parent_link: object | None
    basal_body_annotation: object | None


def parent_keys_for_nucleus_ids(
    parent_links: Mapping[int, object],
    nucleus_ids: tuple[int, ...],
) -> tuple[int, ...]:
    """Return the cilium ids whose parent link points at any of ``nucleus_ids``."""

    ids = set(int(v) for v in nucleus_ids)
    return tuple(
        int(cilium_id)
        for cilium_id, link in parent_links.items()
        if link.parent_nucleus_id in ids
    )


def record_keys_cleared_by_edit(
    *,
    nucleus_target: bool,
    parent_links: Mapping[int, object],
    instance_ids: tuple[int, ...],
    fresh_ids: tuple[int, ...] = (),
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(parent_keys, basal_keys)`` an edit of ``instance_ids`` clears.

    For a nucleus edit the parent keys are the cilia linked to the edited
    nuclei and no basal-body key is touched. For a cilium edit both key sets
    are the edited cilium ids followed by ``fresh_ids``, the ids a split
    creates, so records never survive under an id whose mask changed.
    """

    if nucleus_target:
        return parent_keys_for_nucleus_ids(parent_links, instance_ids), ()
    keys = tuple(int(v) for v in (*instance_ids, *fresh_ids))
    return keys, keys


def cilium_merge_record_union(
    *,
    parent_links: Mapping[int, object],
    basal_body_annotations: Mapping[int, object],
    ids: tuple[int, ...],
    survivor_id: int,
) -> tuple[CiliumMergeRecordUnion, str | None]:
    """Return the records the surviving cilium keeps, or a refusal message.

    Each record kind resolves independently: none recorded on any merged
    cilium keeps none; otherwise the survivor's own record is kept (or the
    lowest-id record, re-keyed to the survivor) provided every merged
    cilium's record agrees with it. A disagreement returns an empty union
    and a message naming the two conflicting records.
    """

    parent_link, parent_conflict = _resolve_record_union_or_refuse(
        records_by_id=parent_links,
        ids=ids,
        survivor_id=survivor_id,
        describe=_describe_parent_link_record,
        equivalence_key=_parent_link_union_key,
    )
    if parent_conflict is not None:
        return (
            CiliumMergeRecordUnion(
                parent_link=None,
                basal_body_annotation=None,
            ),
            parent_conflict,
        )
    basal_body, basal_conflict = _resolve_record_union_or_refuse(
        records_by_id=basal_body_annotations,
        ids=ids,
        survivor_id=survivor_id,
        describe=_describe_basal_body_record,
        equivalence_key=_basal_body_union_key,
    )
    if basal_conflict is not None:
        return (
            CiliumMergeRecordUnion(
                parent_link=None,
                basal_body_annotation=None,
            ),
            basal_conflict,
        )
    return (
        CiliumMergeRecordUnion(
            parent_link=parent_link,
            basal_body_annotation=basal_body,
        ),
        None,
    )


def _resolve_record_union_or_refuse(
    *,
    records_by_id: Mapping[int, object],
    ids: tuple[int, ...],
    survivor_id: int,
    describe: Callable[[int, object], str],
    equivalence_key: Callable[[object], tuple[object, ...]],
) -> tuple[object | None, str | None]:
    records = [
        (int(instance_id), records_by_id[int(instance_id)])
        for instance_id in sorted(int(value) for value in ids)
        if int(instance_id) in records_by_id
    ]
    if not records:
        return None, None

    survivor_record = records_by_id.get(int(survivor_id))
    if survivor_record is None:
        baseline_id, baseline_record = records[0]
        resolved = replace(baseline_record, cilium_id=int(survivor_id))
    else:
        baseline_id = int(survivor_id)
        baseline_record = survivor_record
        resolved = survivor_record
    normalized = equivalence_key(resolved)

    for instance_id, record in records:
        candidate = equivalence_key(record)
        if candidate != normalized:
            message = (
                f"{describe(baseline_id, baseline_record)}, "
                f"{describe(instance_id, record)}. Clear one before merging."
            )
            return None, message
    return resolved, None


def _describe_parent_link_record(cilium_id: int, record: object) -> str:
    parent_nucleus_id = getattr(record, "parent_nucleus_id", None)
    if parent_nucleus_id is None:
        return f"Cilium {int(cilium_id)} is marked orphan"
    return f"Cilium {int(cilium_id)} links to nucleus {int(parent_nucleus_id)}"


def _parent_link_union_key(record: object) -> tuple[object, ...]:
    return (getattr(record, "parent_nucleus_id", None),)


# How each basal-body status reads in a sentence about the record.
_BASAL_BODY_STATUS_WORDS = {
    "annotated": "marked",
    "not_visible": "marked not visible",
    "predicted": "predicted",
}


def _describe_basal_body_record(cilium_id: int, record: object) -> str:
    status = getattr(record, "status", None)
    words = _BASAL_BODY_STATUS_WORDS.get(str(status), "recorded")
    row_px = getattr(record, "row_px", None)
    col_px = getattr(record, "col_px", None)
    if status != "not_visible" and row_px is not None and col_px is not None:
        return (
            f"Cilium {int(cilium_id)} basal body {words} at "
            f"row {float(row_px):.1f}, col {float(col_px):.1f}"
        )
    return f"Cilium {int(cilium_id)} basal body {words}"


def _basal_body_union_key(record: object) -> tuple[object, ...]:
    row_px = getattr(record, "row_px", None)
    col_px = getattr(record, "col_px", None)
    return (
        getattr(record, "status", None),
        None if row_px is None else float(row_px),
        None if col_px is None else float(col_px),
    )
