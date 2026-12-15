"""Qt-free parent-link review presentation state."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ciliascope.contracts.sample_package import (
    MACHINE_PARENT_ASSIGNMENT_SOURCES,
    ParentLink,
    is_decided_parent_assignment,
    is_human_reviewed_parent_link,
    is_proximity_parent_absence,
    is_suggested_parent_absence,
    is_withdrawn_parent_link,
)
from ciliascope_napari.shared.copy.parent_words import (
    ORPHAN,
    PARENT_MISSING,
    SUGGESTED_SUFFIX,
)
from ciliascope_napari.surfaces.annotate.link.review_id_state import handle_in_words

# link_parent_display's value for a parent nucleus that left the nucleus mask.
_MISSING_PARENT = "(missing)"

LINK_REVIEW_STATE_DISPLAY: dict[str, str] = {
    "unreviewed": "Not decided",
    "suggested": "Suggested",
    "reviewed": "Linked",
    "auto_linked": "Auto-linked",
    # A person's link whose nucleus is no longer the nearest one.
    "reviewed_drifted": "Linked, not nearest",
    "orphan": "Orphan",
    "stale": "Parent missing",
    "missing_cilium": "Missing cilium",
}


@dataclass(frozen=True)
class LinkReviewRow:
    """Renderable state for one parent-link review row."""

    cilium_id: int
    item: str
    link_state: str
    parent: str
    live_cilium: bool
    # Why a rule's record names no parent; empty for every other row.
    absence: str = ""


@dataclass(frozen=True)
class LinkReviewRowProvider:
    """Qt-free adapter for parent-link review row state."""

    parent_links: Mapping[int, ParentLink]
    cilium_ids: Iterable[int]
    nucleus_ids: Iterable[int]
    display: Mapping[tuple[str, int], tuple[str, str]]
    review_filter: str
    drifted_reviewed_ids: Iterable[int] | None = None
    # Cilia whose machine suggestion names a nucleus beyond the distance
    # limit in force; shown as needing review, not as auto-linked.
    beyond_limit_ids: Iterable[int] = ()
    # Cilia whose withdrawn parent the rule would no longer withdraw.
    freed_withdrawn_ids: Iterable[int] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "beyond_limit_ids",
            frozenset(int(cilium_id) for cilium_id in self.beyond_limit_ids),
        )
        object.__setattr__(
            self,
            "freed_withdrawn_ids",
            frozenset(int(cilium_id) for cilium_id in self.freed_withdrawn_ids),
        )
        object.__setattr__(
            self,
            "parent_links",
            {int(cilium_id): link for cilium_id, link in self.parent_links.items()},
        )
        object.__setattr__(
            self,
            "cilium_ids",
            tuple(sorted({int(cilium_id) for cilium_id in self.cilium_ids})),
        )
        object.__setattr__(
            self,
            "nucleus_ids",
            tuple(sorted({int(nucleus_id) for nucleus_id in self.nucleus_ids})),
        )
        if self.drifted_reviewed_ids is not None:
            object.__setattr__(
                self,
                "drifted_reviewed_ids",
                tuple(
                    sorted(
                        {int(cilium_id) for cilium_id in self.drifted_reviewed_ids}
                    )
                ),
            )

    def filtered_rows(self, *, sort_id: str | None) -> list[LinkReviewRow]:
        return present_link_review_rows(
            parent_links=self.parent_links,
            cilium_ids=self.cilium_ids,
            nucleus_ids=self.nucleus_ids,
            display=self.display,
            review_filter=self.review_filter,
            sort_id=sort_id,
            drifted_reviewed_ids=self.drifted_reviewed_ids,
            beyond_limit_ids=self.beyond_limit_ids,
            freed_withdrawn_ids=self.freed_withdrawn_ids,
        )

    def open_review_summary(self, *, sort_id: str | None) -> str:
        return present_open_review_summary(self.filtered_rows(sort_id=sort_id))

    def stale_rows(self) -> list[LinkReviewRow]:
        return stale_parent_link_rows(
            parent_links=self.parent_links,
            cilium_ids=self.cilium_ids,
            nucleus_ids=self.nucleus_ids,
            drifted_reviewed_ids=self.drifted_reviewed_ids,
        )

    def review_row_state_for_record(self, cilium_id: int) -> str:
        normalized_id = int(cilium_id)
        if normalized_id in set(self.cilium_ids):
            return self.link_review_state(normalized_id)
        if normalized_id in self.parent_links:
            return "missing_cilium"
        return "unreviewed"

    def link_review_state(self, cilium_id: int) -> str:
        normalized_id = int(cilium_id)
        return link_review_state(
            cilium_id=normalized_id,
            link=self.parent_links.get(normalized_id),
            nucleus_ids=self.nucleus_ids,
            drifted_reviewed_ids=self.drifted_reviewed_ids,
            beyond_limit_ids=self.beyond_limit_ids,
        )

    def link_parent_display(self, link: ParentLink | None) -> str:
        return link_parent_display(link, display=self.display)

    def review_filter_accepts(self, state: str) -> bool:
        return review_filter_accepts(self.review_filter, state)

    @staticmethod
    def display_review_state(state: str) -> str:
        return display_link_review_state(state)

    @staticmethod
    def review_state_sort_rank(state: str) -> int:
        return review_state_sort_rank(state)


@dataclass(frozen=True)
class LinkReviewQueueItem:
    """Renderable item for the narrow parent-link review queue."""

    item_id: int
    title: str
    state: str
    secondary: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class LinkCurrentSelectionRow:
    """Renderable current-selection row for manual parent-link review."""

    selection_text: str
    state_text: str
    parent_text: str
    visible: bool


@dataclass(frozen=True)
class LinkReviewStatusLabels:
    """Renderable review-status label text for parent-link review.

    ``suggested_text`` is its own bucket between Open and Selected because
    a proximity suggestion is a provisional resolution, not open work and
    not a finished decision: it neither counts toward the Open tally nor
    toward the Done tally. Surfacing it as a distinct label lets the
    annotator see how many cilia are waiting on a single "Accept all
    suggested" endorsement without reading it as either resolved or
    unresolved.
    """

    reviewed_text: str
    needs_review_text: str
    suggested_text: str


def present_link_review_queue_items(
    rows: Iterable[LinkReviewRow],
) -> list[LinkReviewQueueItem]:
    """Return narrow-queue items for parent-link review rows."""

    items: list[LinkReviewQueueItem] = []
    for row in rows:
        state_text = display_link_review_state(row.link_state)
        parent_text = parent_line_text(row.parent, row.link_state, row.absence)
        items.append(
            LinkReviewQueueItem(
                item_id=row.cilium_id,
                title=row.item,
                state=state_text,
                secondary=parent_text,
                values=(row.parent,),
            )
        )
    return items


@dataclass(frozen=True)
class LinkReviewTally:
    """One count per review state over the live cilia and their records.

    Every review row falls in exactly one bucket, so Done, Open and
    Suggested add up to the rows the queue lists. Done holds the decisions: a
    linked parent (accepted by a person or auto-confirmed by the rule) and
    an orphan. Open splits into cilia whose parent is not decided, cilia
    whose parent left the nucleus mask, and records whose cilium left the
    cilium mask. Suggested holds the machine proposals still waiting on a
    person.
    """

    done: int = 0
    not_decided: int = 0
    parent_missing: int = 0
    missing_cilium: int = 0
    suggested: int = 0

    @property
    def open(self) -> int:
        return self.not_decided + self.parent_missing + self.missing_cilium


_DONE_STATES = frozenset({"reviewed", "reviewed_drifted", "auto_linked", "orphan"})


def tally_link_review_rows(rows: Iterable[LinkReviewRow]) -> LinkReviewTally:
    """Count review rows by state; see :class:`LinkReviewTally`."""

    done = not_decided = parent_missing = missing_cilium = suggested = 0
    for row in rows:
        if row.link_state in _DONE_STATES:
            done += 1
        elif row.link_state == "suggested":
            suggested += 1
        elif row.link_state == "stale":
            parent_missing += 1
        elif row.link_state == "missing_cilium":
            missing_cilium += 1
        else:
            not_decided += 1
    return LinkReviewTally(
        done=done,
        not_decided=not_decided,
        parent_missing=parent_missing,
        missing_cilium=missing_cilium,
        suggested=suggested,
    )


def parent_line_text(parent: str, link_state: str, absence: str = "") -> str:
    """The parent line under a review row's state, in the Measure Parent words.

    ``parent`` is :func:`link_parent_display`'s value: a nucleus in words,
    ``"(missing)"`` for a nucleus that left the mask, or ``"-"`` for none.
    The line reads "nucleus N", "nucleus N (suggested)", "orphan",
    "parent missing", or ``absence`` (which begins "withdrawn" or
    "orphan (suggested)") for a rule's record that names no parent. A line
    that would only repeat the state above it is left empty.
    """

    if parent == _MISSING_PARENT:
        text = PARENT_MISSING
    elif parent != "-":
        text = f"{parent}{SUGGESTED_SUFFIX}" if link_state == "suggested" else parent
    elif link_state == "orphan":
        text = ORPHAN
    else:
        text = absence
    if text.casefold() == display_link_review_state(link_state).casefold():
        return ""
    return text


def present_rule_difference_notice(differing_count: int) -> str:
    """The repredict action's tooltip addition, empty when no suggestion differs.

    ``differing_count`` is the number of stored records the repredict
    action replaces whose outcome is not the one the proximity rule
    gives on the present masks. Those records are suggested links and
    withdrawn parents alike, so the line calls them proximity links
    rather than suggestions.
    """

    if differing_count <= 0:
        return ""
    if differing_count == 1:
        return "1 proximity link differs from the current proximity rule."
    return f"{differing_count} proximity links differ from the current proximity rule."


def _count_phrase(count: int, singular: str, plural: str) -> str:
    return f"1 {singular}" if count == 1 else f"{count} {plural}"


def _open_parts(tally: LinkReviewTally) -> list[str]:
    parts: list[str] = []
    if tally.parent_missing:
        parts.append(_count_phrase(tally.parent_missing, "parent missing", "parents missing"))
    if tally.missing_cilium:
        parts.append(_count_phrase(tally.missing_cilium, "missing cilium", "missing cilia"))
    return parts


def present_link_review_status_labels(
    *,
    tally: LinkReviewTally,
    has_cilium_mask: bool,
) -> LinkReviewStatusLabels:
    """Return review-summary labels for parent-link review.

    The counts need only the cilium mask: without a nucleus mask a cilium is
    still answered by an orphan mark, so its decision is counted.
    """

    if not has_cilium_mask:
        tally = LinkReviewTally()
    return LinkReviewStatusLabels(
        reviewed_text=f"Done: {tally.done}",
        needs_review_text=present_open_review_text(tally),
        suggested_text=f"Suggested: {tally.suggested}",
    )


def link_review_title_note(tally: LinkReviewTally, *, has_cilium_mask: bool) -> str:
    """The count the folded Parent links title carries: "40 to review".

    Every cilium a person still has to look at: the open ones and the
    suggestions waiting to be accepted. "done" once every cilium is decided;
    empty while there is nothing to review, so the title is the bare section
    name. One number keeps the title within the dock's narrowest width, which
    a group box cannot shrink below.
    """

    if not has_cilium_mask or tally.done + tally.open + tally.suggested == 0:
        return ""
    to_review = tally.open + tally.suggested
    return f"{to_review} to review" if to_review else "done"


def present_open_review_text(tally: LinkReviewTally) -> str:
    """The Open label: what is still open.

    A suggestion is a provisional resolution, not an open decision, so it
    is counted under Suggested and never here.
    """

    return "Open: " + ", ".join([f"{tally.not_decided} not decided", *_open_parts(tally)])


def present_open_review_summary(
    rows: Iterable[LinkReviewRow],
) -> str:
    """Return the Open label text for parent-review rows."""

    return present_open_review_text(tally_link_review_rows(rows))


def present_link_current_selection_row(
    *,
    selected_row_ids: Iterable[int],
    selected_id: int | None,
    selected_cilium_handle: str | None,
    review_state: str | None,
    parent: str | None,
    pending_nucleus_handle: str | None,
    absence: str = "",
    link_state: str | None = None,
) -> LinkCurrentSelectionRow:
    """Return the current manual-review selection row.

    ``link_state`` is the review state id behind ``review_state``, its
    display text; the parent is worded by :func:`parent_line_text`, with
    ``absence`` saying why a rule's record names no parent.
    """

    row_ids = [int(row_id) for row_id in selected_row_ids]
    if len(row_ids) > 1:
        return LinkCurrentSelectionRow(
            selection_text=f"{len(row_ids)} cilia selected",
            state_text="selected rows",
            parent_text="",
            visible=True,
        )
    if selected_id is not None:
        cilium_handle = selected_cilium_handle or f"cilium {int(selected_id)}"
        cilium_handle = cilium_handle[:1].upper() + cilium_handle[1:]
        state_text = review_state or ""
        parent_text = parent_line_text(parent or "-", link_state or "", absence)
        selection_text = ", ".join(
            text for text in (state_text.lower(), parent_text) if text
        )
        selection_text = f"{cilium_handle}: {selection_text}"
        return LinkCurrentSelectionRow(
            selection_text=selection_text,
            state_text=state_text,
            parent_text=parent_text,
            visible=True,
        )
    if pending_nucleus_handle is not None:
        return LinkCurrentSelectionRow(
            selection_text=(
                f"{pending_nucleus_handle[:1].upper()}{pending_nucleus_handle[1:]}"
                ": click its cilium"
            ),
            state_text="selected nucleus",
            parent_text="Parent target",
            visible=True,
        )
    return LinkCurrentSelectionRow(
        selection_text="",
        state_text="",
        parent_text="",
        visible=False,
    )


def present_link_review_rows(
    *,
    parent_links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
    nucleus_ids: Iterable[int],
    display: Mapping[tuple[str, int], tuple[str, str]],
    review_filter: str,
    sort_id: str | None,
    drifted_reviewed_ids: Iterable[int] | None = None,
    beyond_limit_ids: Iterable[int] = (),
    freed_withdrawn_ids: Iterable[int] = (),
) -> list[LinkReviewRow]:
    """Return filtered parent-link review rows, optionally sorted.

    ``beyond_limit_ids`` are the cilia whose machine suggestion names a
    nucleus beyond the distance limit in force; see
    :func:`link_review_state`. ``freed_withdrawn_ids`` are the cilia whose
    withdrawn parent the rule would no longer withdraw; see
    :func:`link_parent_absence_text`.
    """

    freed = {int(cilium_id) for cilium_id in freed_withdrawn_ids}

    live_cilium_ids = {int(cilium_id) for cilium_id in cilium_ids}
    live_nucleus_ids = {int(nucleus_id) for nucleus_id in nucleus_ids}
    drifted = (
        {int(cilium_id) for cilium_id in drifted_reviewed_ids}
        if drifted_reviewed_ids is not None
        else set()
    )
    normalized_parent_links = {
        int(cilium_id): link for cilium_id, link in parent_links.items()
    }
    rows: list[LinkReviewRow] = []
    for cilium_id in sorted(live_cilium_ids):
        state = link_review_state(
            cilium_id=cilium_id,
            link=normalized_parent_links.get(cilium_id),
            nucleus_ids=live_nucleus_ids,
            drifted_reviewed_ids=drifted,
            beyond_limit_ids=beyond_limit_ids,
        )
        if not review_filter_accepts(review_filter, state):
            continue
        link = normalized_parent_links.get(cilium_id)
        item_label = handle_in_words(
            display.get(("cilium", cilium_id), (f"C{cilium_id}", ""))[0]
        ).capitalize()
        rows.append(
            LinkReviewRow(
                cilium_id=cilium_id,
                item=item_label,
                link_state=state,
                parent=link_parent_display(link, display=display),
                live_cilium=True,
                absence=link_parent_absence_text(
                    link, nucleus_freed=cilium_id in freed
                ),
            )
        )
    for cilium_id, link in sorted(normalized_parent_links.items()):
        if cilium_id in live_cilium_ids:
            continue
        state = "missing_cilium"
        if not review_filter_accepts(review_filter, state):
            continue
        rows.append(
            LinkReviewRow(
                cilium_id=cilium_id,
                item=f"Cilium {cilium_id}",
                link_state=state,
                # The cilium has dropped out of the mask, but its recorded
                # parent nucleus may still be live: route the display map so
                # a present parent shows its real handle and only a truly
                # absent parent reads "(missing)".
                parent=link_parent_display(link, display=display),
                live_cilium=False,
            )
        )
    if sort_id is None:
        return rows
    return sort_link_review_rows(rows, sort_id=sort_id)


def stale_parent_link_rows(
    *,
    parent_links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
    nucleus_ids: Iterable[int],
    drifted_reviewed_ids: Iterable[int] | None = None,
) -> list[LinkReviewRow]:
    """Return parent-link rows whose cilium no longer exists in the mask."""

    return [
        row
        for row in present_link_review_rows(
            parent_links=parent_links,
            cilium_ids=cilium_ids,
            nucleus_ids=nucleus_ids,
            display={},
            review_filter="all",
            sort_id="id",
            drifted_reviewed_ids=drifted_reviewed_ids,
        )
        if not row.live_cilium
    ]


def sort_link_review_rows(
    rows: Iterable[LinkReviewRow],
    *,
    sort_id: str,
) -> list[LinkReviewRow]:
    """Sort parent-link review rows by the requested widget sort id."""

    if sort_id == "id":
        return sorted(rows, key=lambda row: row.cilium_id)
    return sorted(
        rows,
        key=lambda row: (review_state_sort_rank(row.link_state), row.cilium_id),
    )


def review_state_sort_rank(state: str) -> int:
    """Return the stable default review-row state rank."""

    order = {
        "unreviewed": 0,
        "suggested": 1,
        "reviewed_drifted": 2,
        "stale": 3,
        "missing_cilium": 4,
        "reviewed": 5,
        "auto_linked": 6,
        "orphan": 7,
    }
    return order.get(state, 99)


def review_filter_accepts(review_filter: str, state: str) -> bool:
    """Return whether a review row state is visible under the filter."""

    if review_filter == "all":
        return True
    if review_filter == "suggested":
        return state == "suggested"
    # The Open filter surfaces only cilia that still need a decision. A
    # proximity suggestion is a provisional resolution (promoted to accepted
    # truth by the single "Accept suggested" endorsement at finalize), so
    # it is reachable under the dedicated "suggested" filter, never under Open.
    return state in {
        "unreviewed",
        "reviewed_drifted",
        "stale",
        "missing_cilium",
    }


def display_link_review_state(state: str) -> str:
    """Return the user-facing review state label."""

    return LINK_REVIEW_STATE_DISPLAY.get(state, state)


def link_review_state(
    *,
    cilium_id: int,
    link: ParentLink | None,
    nucleus_ids: Iterable[int],
    drifted_reviewed_ids: Iterable[int] | None = None,
    beyond_limit_ids: Iterable[int] = (),
) -> str:
    """Return the review state id for one live cilium.

    A cilium with no record is not decided. The proximity rule's "no
    nucleus in range" record and a cascade model's no-parent claim are
    suggestions like a flagged link: the cilium is a candidate orphan
    until a person marks it an orphan or links it by hand. A withdrawn
    parent suggests nothing, so the cilium is not decided and stays in
    the open list.

    An auto-confirmed suggestion is shown as auto-linked only while its
    nucleus lies within the distance limit in force. One in
    ``beyond_limit_ids`` (read from storage, made under another limit)
    is a suggestion that needs review until the rule runs again and
    replaces it.
    """

    if link is None:
        return "unreviewed"
    live_nucleus_ids = {int(nucleus_id) for nucleus_id in nucleus_ids}
    if _link_points_to_missing_nucleus(link, live_nucleus_ids):
        return "stale"
    if is_human_reviewed_parent_link(link):
        if link.parent_nucleus_id is None:
            return "orphan"
        drifted = (
            {int(cid) for cid in drifted_reviewed_ids}
            if drifted_reviewed_ids is not None
            else set()
        )
        if int(cilium_id) in drifted:
            return "reviewed_drifted"
        return "reviewed"
    if (
        link.parent_nucleus_id is not None
        and link.assignment_source in MACHINE_PARENT_ASSIGNMENT_SOURCES
    ):
        # Auto-confirmed proximity_predicted records render their own
        # "Auto-linked" pill, distinct from annotator-reviewed "Linked".
        # The word alone carries the provenance distinction so the
        # reviewer cannot mistake a margin-rule guess for human-
        # confirmed truth. Flagged predicted records keep the Suggested
        # pill and the accept/reject affordance.
        if is_decided_parent_assignment(
            link.assignment_source, link.predicted_confidence
        ) and int(cilium_id) not in {int(value) for value in beyond_limit_ids}:
            return "auto_linked"
        return "suggested"
    if is_suggested_parent_absence(link):
        return "suggested"
    return "unreviewed"


def link_parent_absence_text(
    link: ParentLink | None, *, nucleus_freed: bool = False
) -> str:
    """Say why a rule's record names no parent; empty for any other record.

    A withdrawn parent says the nucleus already has a cilium. With
    ``nucleus_freed`` (the rule would not withdraw it now, because the
    cilium that held the nucleus let it go) that is no longer true, and the
    record says the nucleus is free; the next run of the rule gives it its
    parent.
    """

    if link is None:
        return ""
    if is_proximity_parent_absence(link):
        return f"{ORPHAN}{SUGGESTED_SUFFIX}: no nucleus in range"
    if is_suggested_parent_absence(link):
        return f"{ORPHAN}{SUGGESTED_SUFFIX}: model found no parent"
    if is_withdrawn_parent_link(link):
        if nucleus_freed:
            return "its nucleus is free now"
        return "nucleus already has a cilium"
    return ""


def open_parent_decision_cilium_ids(
    parent_links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
) -> list[int]:
    """Return the cilia whose parentage nobody and nothing has proposed.

    A cilium with no record, or with a withdrawn parent. These are the
    cilia the status line calls not decided and the ones "Mark remaining
    orphan" acts on.
    """

    return [
        int(cilium_id)
        for cilium_id in cilium_ids
        if int(cilium_id) not in parent_links
        or is_withdrawn_parent_link(parent_links[int(cilium_id)])
    ]


def link_parent_display(
    link: ParentLink | None,
    *,
    display: Mapping[tuple[str, int], tuple[str, str]] | None,
) -> str:
    if link is None or link.parent_nucleus_id is None:
        return "-"
    if display is not None:
        label = display.get(("nucleus", int(link.parent_nucleus_id)))
        if label is not None:
            return handle_in_words(label[0])
    # The nucleus is absent from the mask, so it has no canvas badge
    # handle. Print only the missing state, never the raw mask id, so the
    # column cannot be read as a live "N{n}" review handle.
    return _MISSING_PARENT


def _link_points_to_missing_nucleus(
    link: ParentLink,
    nucleus_ids: set[int],
) -> bool:
    if link.parent_nucleus_id is None:
        return False
    return int(link.parent_nucleus_id) not in nucleus_ids
