"""Basal-body review-queue routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope_napari.shared.review.review_queue_controller_base import ReviewQueueControllerBase
from ciliascope_napari.surfaces.annotate.basal import presentation_state as basal_body_state
from ciliascope_napari.surfaces.annotate.basal.widgets import BasalReviewQueueAdapter


class BasalReviewQueueController(
    ReviewQueueControllerBase[basal_body_state.BasalReviewRow]
):
    """Route Basal review filter, table, and next-cilium actions."""

    def __init__(
        self,
        *,
        state: Any,
        review_queue_adapter_getter: Callable[[], BasalReviewQueueAdapter | None],
        review_filter_getter: Callable[[], str],
        review_filter_setter: Callable[[str], None],
        refresh_status: Callable[[], None],
        selected_cilium_id: Callable[[], int | None],
        center_and_select_cilium: Callable[[int], None],
    ) -> None:
        super().__init__(
            review_queue_adapter_getter=review_queue_adapter_getter,
            review_filter_getter=review_filter_getter,
            review_filter_setter=review_filter_setter,
            refresh_status=refresh_status,
        )
        self._state = state
        self._selected_cilium_id = selected_cilium_id
        self._center_and_select_cilium = center_and_select_cilium

    def _live_cilium_ids(self) -> list[int]:
        return cilium_ids_for_state(self._state)

    def _activate_cilium(self, cilium_id: int) -> None:
        self._center_and_select_cilium(cilium_id)

    def _current_review_cilium_id(self) -> int | None:
        return self._selected_cilium_id()

    def review_row_provider(self) -> basal_body_state.BasalReviewRowProvider:
        return basal_body_state.BasalReviewRowProvider(
            basal_body_annotations=self._state.basal_body.annotations,
            cilium_ids=cilium_ids_for_state(self._state),
            review_filter=self._review_filter_getter(),
        )

    def filtered_review_rows(self) -> list[basal_body_state.BasalReviewRow]:
        return self.review_row_provider().filtered_rows(sort_id=None)

    def basal_review_state(self, cilium_id: int) -> str:
        return self.review_row_provider().basal_review_state(int(cilium_id))

    def next_unreviewed(self) -> None:
        needs_review = self.needs_basal_review_cilium_ids()
        if not needs_review:
            self._refresh_status()
            return
        cilium_id = self.next_review_cilium_id(needs_review)
        self._center_and_select_cilium(cilium_id)

    def needs_basal_review_cilium_ids(self) -> list[int]:
        return self.review_row_provider().needs_review_cilium_ids()
