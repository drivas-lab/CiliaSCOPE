"""Which declared replicates a comparison pairs when its replicates are matched.

With replicates matched across groups, one Replicate label names one
experiment in every group, so the label is what pairs a group's replicate
with another's. Only declared replicates take part: an image with a Group and
no Replicate is summarized under its group's assumed replicate, which is
derived, never declared, and so never names an experiment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from .project import AnalysisProject


def replicate_label_key(label: str) -> tuple:
    """Sort replicate labels by numeric and case-insensitive text components.

    Parameters
    ----------
    label : str
        Replicate name.

    Returns
    -------
    tuple
        Sort key with digit sequences compared as integers, so 2 precedes 10.
    """

    return tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part.casefold())
        for part in re.split(r"(\d+)", label)
        if part
    )


@dataclass(frozen=True)
class ReplicatePairing:
    """The declared Replicate labels of each group, and how they meet across groups.

    Attributes
    ----------
    groups : tuple of str
        The analyzed groups, in display order.
    labels_by_group : Mapping[str, tuple of str]
        Each group's declared Replicate labels, ordered by
        :func:`replicate_label_key`; empty for a group with none.
    """

    groups: tuple[str, ...]
    labels_by_group: Mapping[str, tuple[str, ...]]

    def groups_holding(self, label: str) -> tuple[str, ...]:
        """Find the groups declaring a replicate.

        Parameters
        ----------
        label : str
            Replicate label to look up.

        Returns
        -------
        tuple[str, ...]
            Matching groups in declared order.
        """
        return tuple(group for group in self.groups if label in self.labels_by_group[group])

    @property
    def labels(self) -> tuple[str, ...]:
        """Every declared label, ordered by :func:`replicate_label_key`."""
        found = {label for labels in self.labels_by_group.values() for label in labels}
        return tuple(sorted(found, key=replicate_label_key))

    @property
    def in_every_group(self) -> tuple[str, ...]:
        """Labels every group declares."""
        return tuple(
            label for label in self.labels if len(self.groups_holding(label)) == len(self.groups)
        )

    @property
    def in_some_groups(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Labels held by two or more groups but not all, with the groups holding them."""

        return tuple(
            (label, held)
            for label in self.labels
            if 2 <= len(held := self.groups_holding(label)) < len(self.groups)
        )

    @property
    def in_one_group(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Each group with the labels no other group holds, in group order."""

        return tuple(
            (group, lone)
            for group in self.groups
            if (
                lone := tuple(
                    label
                    for label in self.labels_by_group[group]
                    if self.groups_holding(label) == (group,)
                )
            )
        )

    @property
    def unpaired_groups(self) -> tuple[str, ...]:
        """Groups with declared replicates none of which another group holds."""

        return tuple(
            group
            for group in self.groups
            if self.labels_by_group[group]
            and all(self.groups_holding(label) == (group,) for label in self.labels_by_group[group])
        )


def replicate_pairing(project: AnalysisProject) -> ReplicatePairing:
    """The declared replicates of every analyzed group, as the matched design pairs them.

    Parameters
    ----------
    project : AnalysisProject
        The comparison; only :meth:`AnalysisProject.declared` images count.

    Returns
    -------
    ReplicatePairing
        Every group of :meth:`AnalysisProject.groups`, with its labels.
    """

    groups = project.groups()
    labels: dict[str, set[str]] = {group: set() for group in groups}
    for image in project.declared():
        if image.group in labels and image.replicate is not None:
            labels[image.group].add(image.replicate)
    return ReplicatePairing(
        groups,
        {group: tuple(sorted(found, key=replicate_label_key)) for group, found in labels.items()},
    )


def _listed(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def pairing_summary(pairing: ReplicatePairing) -> str:
    """Describe the replicate labels shared across groups.

    Parameters
    ----------
    pairing : ReplicatePairing
        Replicate membership by group.

    Returns
    -------
    str
        Shared labels by group set and unpaired labels by group. Full
        matches are listed only for two or more groups. An empty label
        set gives a notice that nothing can be paired.
    """

    if not pairing.labels:
        return "No Replicate is declared yet, so nothing can be paired."
    parts = []
    if pairing.in_every_group and len(pairing.groups) >= 2:
        parts.append(f"Matched across all groups: {', '.join(pairing.in_every_group)}.")
    by_holders: dict[tuple[str, ...], list[str]] = {}
    for label, held in pairing.in_some_groups:
        by_holders.setdefault(held, []).append(label)
    for held, labels in by_holders.items():
        parts.append(f"Matched in {_listed(held)} only: {', '.join(labels)}.")
    for group, lone in pairing.in_one_group:
        parts.append(f"Only in {group}: {', '.join(lone)} (not paired).")
    return " ".join(parts)


__all__ = ["ReplicatePairing", "pairing_summary", "replicate_label_key", "replicate_pairing"]
