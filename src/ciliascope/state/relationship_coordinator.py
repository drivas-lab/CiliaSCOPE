"""Invalidate relationships after instance removal.

A change of shape under the same label needs a separate check against
the current mask before predicted relationships are removed.
"""

from __future__ import annotations

from ciliascope.state.registries.basal_body_registry import BasalBodyRegistry
from ciliascope.state.registries.link_registry import LinkRegistry


class RelationshipCoordinator:
    """Coordinate parent links and basal body records across mask changes."""

    def __init__(
        self,
        *,
        link: LinkRegistry,
        basal_body: BasalBodyRegistry,
    ) -> None:
        self._link = link
        self._basal_body = basal_body

    def notify_cilium_ids_disappeared(
        self,
        cilium_ids: set[int] | None = None,
        *,
        link_ids: set[int] | None = None,
        basal_body_ids: set[int] | None = None,
    ) -> None:
        """Purge invalid link and basal-body records using either shared ``cilium_ids``
        for both registries or per-axis ``link_ids``/``basal_body_ids``. Raises
        ``ValueError`` if shared and per-axis arguments are combined. Empty or
        omitted arguments leave both registries unchanged.
        """

        symmetric = cilium_ids is not None
        per_axis = link_ids is not None or basal_body_ids is not None
        if symmetric and per_axis:
            raise ValueError(
                "use either the symmetric cilium_ids form or the per-axis "
                "link_ids / basal_body_ids form, not both"
            )
        if symmetric:
            if not cilium_ids:
                return
            self._link.purge_for_instances(cilium_ids)
            self._basal_body.purge_for_instances(cilium_ids)
            return
        if link_ids:
            self._link.purge_for_instances(link_ids)
        if basal_body_ids:
            self._basal_body.purge_for_instances(basal_body_ids)

    def notify_nucleus_ids_disappeared(self, nucleus_ids: set[int]) -> None:
        """Purge parent links pointing to removed ``nucleus_ids``, preserving explicit
        orphan records (``parent_nucleus_id is None``, ``assignment_source ==
        "orphan"``).
        """

        if not nucleus_ids:
            return
        self._link.purge_for_parent_nuclei(nucleus_ids)
