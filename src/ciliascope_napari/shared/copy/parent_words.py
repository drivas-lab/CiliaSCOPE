"""How a measured cilium's parent reads in the Measure table and its summary.

The per-cilium CSV records parentage in four columns: ``parent_nucleus_id``,
``parent_assignment_source``, ``parent_link_predicted_confidence`` and
``is_orphan``. The table's Parent cell is built from all four, because
``is_orphan`` alone cannot tell a settled link from a machine suggestion, nor
a withdrawn parent (``is_orphan`` false, no nucleus) from a linked one. The
words are the ones Parent links uses for the same states.

Parent links also says "parent missing" for a link whose nucleus has left
the nucleus mask. No row here can be in that state: measurement refuses a
parent link that names a nucleus absent from the measured nucleus mask.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from ciliascope.contracts.sample_package import (
    CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    is_decided_parent_assignment,
)

NOT_DECIDED = "not decided"
PARENT_MISSING = "parent missing"
ORPHAN = "orphan"
WITHDRAWN = "withdrawn"
SUGGESTED_SUFFIX = " (suggested)"

# The order the summary line lists the parent states in, with the word each
# is counted under.
_TALLY_ORDER = (
    ("nucleus", "nucleus"),
    ("suggested_nucleus", "suggested nucleus"),
    ("orphan", ORPHAN),
    ("suggested_orphan", "suggested orphan"),
    ("withdrawn", WITHDRAWN),
    ("not_decided", NOT_DECIDED),
)


def _field(row: Mapping[str, str], column: str) -> str:
    return (row.get(column, "") or "").strip()


def parent_state(row: Mapping[str, str]) -> str:
    """The parent state of one per-cilium row.

    ``nucleus`` and ``orphan`` are settled decisions (a person's link or
    orphan mark, or a link the proximity rule auto-confirmed; see
    ``is_decided_parent_assignment``), the same ones Parent links counts as
    done; ``suggested_nucleus`` and ``suggested_orphan`` are the machine's
    proposals still waiting on a person; ``withdrawn`` is a parent the
    solitary-cilium rule took away; ``not_decided`` is a cilium nobody and
    nothing has given a parent or an orphan decision.
    """

    decided = is_decided_parent_assignment(
        _field(row, "parent_assignment_source"),
        _field(row, "parent_link_predicted_confidence"),
    )
    source = _field(row, "parent_assignment_source")
    if _field(row, "parent_nucleus_id"):
        return "nucleus" if decided else "suggested_nucleus"
    if source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
        return "withdrawn"
    if source == "proximity_predicted":
        # The proximity rule found no nucleus in range: a suggestion that the
        # cilium is an orphan, which Parent links lists under Suggested.
        return "suggested_orphan"
    if _field(row, "is_orphan").lower() == "true":
        return "orphan" if decided else "suggested_orphan"
    return "not_decided"


def parent_cell_text(row: Mapping[str, str]) -> str:
    """The Parent cell: "nucleus N", "nucleus N (suggested)", "orphan",
    "orphan (suggested)", "withdrawn" or "not decided"."""

    state = parent_state(row)
    if state in ("nucleus", "suggested_nucleus"):
        text = f"nucleus {_field(row, 'parent_nucleus_id')}"
    elif state in ("orphan", "suggested_orphan"):
        text = ORPHAN
    elif state == "withdrawn":
        text = WITHDRAWN
    else:
        text = NOT_DECIDED
    return text + SUGGESTED_SUFFIX if state.startswith("suggested_") else text


def parent_tally(rows: Iterable[Mapping[str, str]]) -> Counter[str]:
    """How many rows are in each parent state of :func:`parent_state`."""

    return Counter(parent_state(row) for row in rows)


def parent_tally_text(tally: Counter[str]) -> str:
    """The tally as one line in the Parent cell's words, e.g.
    "nucleus 3, suggested nucleus 1, not decided 1"."""

    return ", ".join(
        f"{word} {tally[state]}" for state, word in _TALLY_ORDER if tally.get(state)
    )
