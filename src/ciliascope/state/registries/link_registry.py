"""Parent nucleus assignments indexed by cilium ID.

A missing key means unannotated. A record with ``parent_nucleus_id is None``
and ``assignment_source == "orphan"`` explicitly declares no parent in the
field of view. Removing nuclei preserves this decision.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ciliascope.contracts.sample_package import (
    REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES,
    ParentLink,
    is_explicit_parent_absence,
    is_human_reviewed_parent_link,
)
from ciliascope.state.registry_arguments import instance_of, label_id


@dataclass(frozen=True)
class LinkSessionSnapshotToken:
    """Snapshot of parent links by cilium ID captured for edit undo."""

    parent_links: Mapping[int, ParentLink]


@dataclass(frozen=True)
class LinkFullSnapshotToken:
    """Complete snapshot of parent links by cilium ID for full restoration."""

    parent_links: Mapping[int, ParentLink]


@dataclass(frozen=True)
class HydrationResult:
    """Counts from hydrating saved parent links: kept (``hydrated_count``) and
    stale-instance drops (``dropped_count``).
    """

    hydrated_count: int
    dropped_count: int


@dataclass
class LinkRegistry:
    """Owns the per-cilium parent-nucleus links."""

    _parent_links: dict[int, ParentLink] = field(default_factory=dict)
    _links_view: MappingProxyType | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def links(self) -> MappingProxyType:
        """Read-only view of parent links by cilium ID."""
        if self._links_view is None:
            self._links_view = MappingProxyType(self._parent_links)
        return self._links_view

    @property
    def link_for(self):
        """Lookup callable returning the link or ``None`` for a positive ID."""
        return self._link_for

    def _link_for(self, cilium_id: int) -> ParentLink | None:
        return self._parent_links.get(label_id(cilium_id, "cilium_id"))

    def __contains__(self, cilium_id: object) -> bool:
        try:
            key = label_id(cilium_id, "cilium_id")
        except (TypeError, ValueError):
            return False
        return key in self._parent_links

    def __len__(self) -> int:
        return len(self._parent_links)

    def set_link(self, cilium_id: int, link: ParentLink) -> None:
        """Assign or replace a ``ParentLink`` for positive ``cilium_id``. Raises
        ``TypeError`` on invalid types and ``ValueError`` if ``cilium_id`` is
        nonpositive or differs from ``link.cilium_id``.
        """
        key = label_id(cilium_id, "cilium_id")
        coerced = instance_of(link, ParentLink, "link")
        if int(coerced.cilium_id) != key:
            raise ValueError(
                "link.cilium_id must match the mapping key, "
                f"got key={key}, link.cilium_id={coerced.cilium_id}"
            )
        updated = dict(self._parent_links)
        updated[key] = coerced
        self._replace_links(updated)

    def remove_link(self, cilium_id: int) -> None:
        """Remove the parent link for positive ``cilium_id`` if present."""
        key = label_id(cilium_id, "cilium_id")
        if key not in self._parent_links:
            return
        updated = dict(self._parent_links)
        updated.pop(key, None)
        self._replace_links(updated)

    def purge_for_instances(self, cilium_ids: set[int]) -> None:
        """Remove all parent links for deleted ``cilium_ids``."""
        keys = {label_id(cid, "cilium_ids") for cid in cilium_ids}
        if not keys:
            return
        self._replace_links({
            cid: link for cid, link in self._parent_links.items() if cid not in keys
        })

    def purge_predictions_for_instances(self, cilium_ids: set[int]) -> None:
        """Remove only suggestion-tier links
        (``REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES``) for shape-edited
        ``cilium_ids``, preserving human-reviewed ``annotator`` and ``orphan``
        decisions.
        """

        keys = {label_id(cid, "cilium_ids") for cid in cilium_ids}
        if not keys:
            return
        self._replace_links({
            cid: link
            for cid, link in self._parent_links.items()
            if cid not in keys or not _is_suggestion_tier_link(link)
        })

    def purge_for_parent_nuclei(self, nucleus_ids: set[int]) -> None:
        """Remove parent links referencing deleted ``nucleus_ids``, preserving
        parentless records (including explicit orphans).
        """
        keys = {label_id(nid, "nucleus_ids") for nid in nucleus_ids}
        if not keys:
            return
        self._replace_links({
            cid: link
            for cid, link in self._parent_links.items()
            if link.parent_nucleus_id is None
            or int(link.parent_nucleus_id) not in keys
        })

    def purge_predictions_for_parent_nuclei(self, nucleus_ids: set[int]) -> None:
        """Remove only suggestion-tier links referencing ``nucleus_ids``, preserving
        human-reviewed links and explicit orphans.
        """
        keys = {label_id(nid, "nucleus_ids") for nid in nucleus_ids}
        if not keys:
            return
        self._replace_links({
            cid: link
            for cid, link in self._parent_links.items()
            if link.parent_nucleus_id is None
            or int(link.parent_nucleus_id) not in keys
            or not _is_suggestion_tier_link(link)
        })

    def replace_all(self, parent_links: Iterable[ParentLink]) -> bool:
        """Replace all parent links by ``link.cilium_id`` (last record per ID wins) and
        return whether the mapping changed.
        """

        replacement = _coerce_link_mapping(parent_links, "parent_links")
        if replacement == self._parent_links:
            return False
        self._replace_links(replacement)
        return True

    def apply_package_reopen(self, parent_links: Iterable[ParentLink]) -> None:
        """Replace all parent links with records loaded from a package."""
        self._replace_links(_coerce_link_mapping(parent_links, "parent_links"))

    def discard_machine_suggestions(self) -> int:
        """Remove machine-generated parent assignments while retaining human-reviewed
        links and explicit absences, returning the count removed (no-op when zero).
        """

        # is_human_reviewed_parent_link already covers the orphan claim
        # (orphan is a reviewed source), so the explicit-absence term is
        # redundant today; it is kept to state the full "preserve human
        # decisions and explicit absences" intent and to stay robust if the
        # reviewed-source set is ever narrowed.
        kept = {
            cilium_id: link
            for cilium_id, link in self._parent_links.items()
            if is_human_reviewed_parent_link(link)
            or is_explicit_parent_absence(link)
        }
        removed = len(self._parent_links) - len(kept)
        if removed:
            self._replace_links(kept)
        return removed

    def clear(self) -> None:
        """Remove every parent assignment."""
        self._replace_links({})

    def record_session_snapshot(self) -> LinkSessionSnapshotToken:
        """Capture a shallow copy of current parent links for edit undo."""
        return LinkSessionSnapshotToken(parent_links=dict(self._parent_links))

    def restore_session_snapshot(self, token: LinkSessionSnapshotToken) -> None:
        """Replace all parent links from a ``LinkSessionSnapshotToken``. Raises
        ``TypeError`` otherwise.
        """
        snapshot = instance_of(token, LinkSessionSnapshotToken, "token")
        self._replace_links(dict(snapshot.parent_links))

    def restore_session_snapshot_for_cilium_ids(
        self, token: LinkSessionSnapshotToken, affected_ids: set[int]
    ) -> None:
        """Selectively restore parent links for ``affected_ids`` from ``token``,
        removing any affected ID absent at capture.
        """
        snapshot = instance_of(token, LinkSessionSnapshotToken, "token")
        keys = {label_id(cid, "affected_ids") for cid in affected_ids}
        updated = dict(self._parent_links)
        for cilium_id in keys:
            if cilium_id in snapshot.parent_links:
                updated[cilium_id] = snapshot.parent_links[cilium_id]
            else:
                updated.pop(cilium_id, None)
        self._replace_links(updated)

    def restore_session_snapshot_for_parent_nuclei(
        self,
        token: LinkSessionSnapshotToken,
        affected_nucleus_ids: set[int],
    ) -> None:
        """Restore parent links for every cilium referencing ``affected_nucleus_ids`` in
        either the current state or ``token``, removing any absent at capture.
        """
        snapshot = instance_of(token, LinkSessionSnapshotToken, "token")
        nucleus_ids = {
            label_id(nid, "affected_nucleus_ids")
            for nid in affected_nucleus_ids
        }
        updated = dict(self._parent_links)
        current_keys = {
            cilium_id
            for cilium_id, link in updated.items()
            if link.parent_nucleus_id is not None
            and int(link.parent_nucleus_id) in nucleus_ids
        }
        snapshot_keys = {
            cilium_id
            for cilium_id, link in snapshot.parent_links.items()
            if link.parent_nucleus_id is not None
            and int(link.parent_nucleus_id) in nucleus_ids
        }
        for cilium_id in current_keys | snapshot_keys:
            if cilium_id in snapshot.parent_links:
                updated[cilium_id] = snapshot.parent_links[cilium_id]
            else:
                updated.pop(cilium_id, None)
        self._replace_links(updated)

    def record_full_snapshot(self) -> LinkFullSnapshotToken:
        """Capture a shallow copy of all parent links for full restoration."""
        return LinkFullSnapshotToken(parent_links=dict(self._parent_links))

    def restore_full_snapshot(self, token: LinkFullSnapshotToken) -> None:
        """Replace all parent links from a ``LinkFullSnapshotToken``. Raises
        ``TypeError`` otherwise.
        """
        snapshot = instance_of(token, LinkFullSnapshotToken, "token")
        self._replace_links(dict(snapshot.parent_links))

    def serialize_for_save(self) -> dict[str, Any]:
        """Return ``{"parent_links": ...}`` as a tuple ordered by ascending cilium ID."""
        return {
            "parent_links": tuple(
                self._parent_links[cilium_id]
                for cilium_id in sorted(self._parent_links)
            )
        }

    def hydrate_from_save(
        self,
        *,
        parent_links: Iterable[ParentLink],
        cilium_label_ids: set[int],
        nucleus_label_ids: set[int],
    ) -> HydrationResult:
        """Replace parent links from saved records, dropping any whose cilium is absent
        from ``cilium_label_ids`` or whose non-``None`` parent nucleus is absent from
        ``nucleus_label_ids`` (parentless links require only a live cilium), and
        return kept and dropped counts.
        """
        saved = _coerce_link_mapping(parent_links, "parent_links")
        cilium_ids = {
            label_id(cid, "cilium_label_ids") for cid in cilium_label_ids
        }
        nucleus_ids = {
            label_id(nid, "nucleus_label_ids")
            for nid in nucleus_label_ids
        }
        hydrated: dict[int, ParentLink] = {}
        dropped_count = 0
        for cilium_id, link in saved.items():
            stale_cilium = cilium_id not in cilium_ids
            stale_parent = (
                link.parent_nucleus_id is not None
                and int(link.parent_nucleus_id) not in nucleus_ids
            )
            if stale_cilium or stale_parent:
                dropped_count += 1
                continue
            hydrated[cilium_id] = link
        self._replace_links(hydrated)
        return HydrationResult(
            hydrated_count=len(hydrated), dropped_count=dropped_count
        )

    def _replace_links(self, parent_links: dict[int, ParentLink]) -> None:
        self._parent_links = parent_links
        self._links_view = None


def _coerce_link_mapping(
    parent_links: Iterable[ParentLink], name: str
) -> dict[int, ParentLink]:
    if isinstance(parent_links, Mapping):
        iterable = parent_links.values()
    else:
        iterable = parent_links
    links: dict[int, ParentLink] = {}
    for link in iterable:
        coerced = instance_of(link, ParentLink, name)
        cilium_id = label_id(coerced.cilium_id, f"{name}.cilium_id")
        links[cilium_id] = coerced
    return links


def _is_suggestion_tier_link(link: ParentLink) -> bool:
    return link.assignment_source in REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
