"""Structured notices attached to a cohort comparison result.

Each notice records why a result should be read with care: a group has only
two replicates so its p-value is exploratory, no p-value was computed, or a
group's only replicate is the assumed one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .project import ASSUMED_REPLICATE_LABEL

NoticeSeverity = Literal["info", "warning", "error"]

LOW_UNIT_COUNT = "low_unit_count"
SUMMARY_ONLY = "summary_only"

LOW_UNIT_COUNT_MESSAGE = (
    "At least one group has only two replicates. Treat the p-value as exploratory."
)
SUMMARY_ONLY_MESSAGE = "Summary only. No p-value was calculated."


@dataclass(frozen=True)
class ComparisonNotice:
    """A reason to read a comparison result with care.

    Attributes
    ----------
    code : str
        A stable identifier: :data:`LOW_UNIT_COUNT`, :data:`SUMMARY_ONLY` or
        :data:`ASSUMED_REPLICATE`.
    severity : NoticeSeverity
        ``"info"``, ``"warning"`` or ``"error"``.
    message : str
        The sentence shown with the result.
    """

    code: str
    severity: NoticeSeverity
    message: str


def low_unit_count_notice() -> ComparisonNotice:
    """Flag exploratory inference for a group of two replicates.

    Returns
    -------
    ComparisonNotice
        Warning about low replicate count.
    """
    return ComparisonNotice(
        code=LOW_UNIT_COUNT,
        severity="warning",
        message=LOW_UNIT_COUNT_MESSAGE,
    )


def summary_only_notice() -> ComparisonNotice:
    """Indicate that a summary has no p-value.

    Returns
    -------
    ComparisonNotice
        Informational notice for a descriptive result.
    """
    return ComparisonNotice(
        code=SUMMARY_ONLY,
        severity="info",
        message=SUMMARY_ONLY_MESSAGE,
    )


ASSUMED_REPLICATE = "assumed_replicate"


def assumed_replicate_reason(groups: Sequence[str]) -> str:
    """Why no test ran when a group's only replicate is assumed.

    Parameters
    ----------
    groups : Sequence[str]
        The groups whose only replicate is assumed; at least one.

    Returns
    -------
    str
        A sentence naming the groups and the assumed replicate label.
    """

    one = len(groups) == 1
    names = groups[0] if one else f"{', '.join(groups[:-1])} and {groups[-1]}"
    return (
        f"{names} {'has' if one else 'have'} no declared Replicate, so "
        f"{'its' if one else 'their'} images are summarized as Replicate "
        f"{ASSUMED_REPLICATE_LABEL}, which is never counted as a declared replicate."
    )


def assumed_replicate_notice(groups: Sequence[str]) -> ComparisonNotice:
    """Explain why assumed replicates support summaries alone.

    Parameters
    ----------
    groups : Sequence[str]
        Groups whose only replicate is assumed.

    Returns
    -------
    ComparisonNotice
        Informational notice naming the affected groups.
    """
    return ComparisonNotice(
        code=ASSUMED_REPLICATE,
        severity="info",
        message=f"{SUMMARY_ONLY_MESSAGE} {assumed_replicate_reason(groups)}",
    )
