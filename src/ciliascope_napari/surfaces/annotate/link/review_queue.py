"""Parent-link review-queue routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ciliascope_napari.shared.review.review_queue_controller_base import ReviewQueueControllerBase
from ciliascope_napari.surfaces.annotate.link.review_state import (
    LinkReviewRow,
    LinkReviewRowProvider,
)
from ciliascope_napari.surfaces.annotate.link.widgets import LinkReviewQueueAdapter


class LinkReviewQueueController(ReviewQueueControllerBase[LinkReviewRow]):
    """Route Link review filter, table, selection, and next-cilium actions."""

    def __init__(
        self,
        *,
        state: Any,
        review_queue_adapter_getter: Callable[[], LinkReviewQueueAdapter | None],
        review_filter_getter: Callable[[], str],
        review_filter_setter: Callable[[str], None],
        cilium_ids: Callable[[], list[int]],
        nucleus_ids: Callable[[], set[int]],
        drifted_reviewed_ids_getter: Callable[[], set[int]],
        parent_review_display_map: Callable[[], dict[tuple[str, int], tuple[str, str]]],
        refresh_status: Callable[[], None],
        center_and_anchor_cilium: Callable[[int], None],
        pending_cilium_id_getter: Callable[[], int | None],
        beyond_limit_ids_getter: Callable[[], frozenset[int]] = frozenset,
        freed_withdrawn_ids_getter: Callable[[], frozenset[int]] = frozenset,
    ) -> None:
        super().__init__(
            review_queue_adapter_getter=review_queue_adapter_getter,
            review_filter_getter=review_filter_getter,
            review_filter_setter=review_filter_setter,
            refresh_status=refresh_status,
        )
        self._state = state
        self._cilium_ids = cilium_ids
        self._nucleus_ids = nucleus_ids
        self._drifted_reviewed_ids_getter = drifted_reviewed_ids_getter
        self._parent_review_display_map = parent_review_display_map
        self._center_and_anchor_cilium = center_and_anchor_cilium
        self._pending_cilium_id_getter = pending_cilium_id_getter
        self._beyond_limit_ids_getter = beyond_limit_ids_getter
        self._freed_withdrawn_ids_getter = freed_withdrawn_ids_getter

    def _live_cilium_ids(self) -> list[int]:
        return self._cilium_ids()

    def _activate_cilium(self, cilium_id: int) -> None:
        self._center_and_anchor_cilium(cilium_id)

    def _current_review_cilium_id(self) -> int | None:
        return self._pending_cilium_id_getter()

    def review_row_provider(
        self,
        *,
        display: dict[tuple[str, int], tuple[str, str]] | None = None,
        review_filter: str | None = None,
    ) -> LinkReviewRowProvider:
        return LinkReviewRowProvider(
            parent_links=self._state.link.links,
            cilium_ids=self._cilium_ids(),
            nucleus_ids=self._nucleus_ids(),
            display={} if display is None else display,
            review_filter=(
                self._review_filter_getter()
                if review_filter is None
                else review_filter
            ),
            drifted_reviewed_ids=self._drifted_reviewed_ids_getter(),
            beyond_limit_ids=self._beyond_limit_ids_getter(),
            freed_withdrawn_ids=self._freed_withdrawn_ids_getter(),
        )

    def filtered_review_rows(self) -> list[LinkReviewRow]:
        return self.review_row_provider(
            display=self._parent_review_display_map(),
        ).filtered_rows(sort_id=None)

    def review_row_state_for_record(self, cilium_id: int) -> str:
        return self.review_row_provider(display={}).review_row_state_for_record(
            int(cilium_id)
        )

    def link_review_state(self, cilium_id: int) -> str:
        return self.review_row_provider(display={}).link_review_state(int(cilium_id))

    def selected_review_row_cilium_id(self) -> int | None:
        adapter = self._review_queue_adapter_getter()
        if adapter is None:
            return None
        return adapter.selected_cilium_id()

    def selected_review_row_cilium_ids(self) -> list[int]:
        adapter = self._review_queue_adapter_getter()
        if adapter is None:
            return []
        return adapter.selected_cilium_ids()

    def needs_parent_review_cilium_ids(self) -> list[int]:
        provider = self.review_row_provider(display={})
        needs_review: list[int] = []
        for cilium_id in self._cilium_ids():
            state = provider.link_review_state(int(cilium_id))
            if provider.review_filter_accepts(state):
                needs_review.append(cilium_id)
        return needs_review

    def center_on_next_parent_review(self) -> None:
        needs_review = self.needs_parent_review_cilium_ids()
        if not needs_review:
            return
        cilium_id = self.next_review_cilium_id(needs_review)
        self._center_and_anchor_cilium(cilium_id)
